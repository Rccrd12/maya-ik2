"""serve/telemetry.py - hardware readings for the web app's Monitor tab (idea from PR #22 by code-martin).

A background thread samples once a second and keeps the last 60 readings of each series for the sparklines:
- GPU: NVIDIA's own NVML library (nvml.dll / libnvidia-ml.so.1, installed with every driver) through ctypes, so no
  pip package is needed: load, VRAM, temperature, power, PCIe link and throughput.  NVML is called in a child process
  of its own (this file run with --nvml-child), never in the server's: a call that crashes there - issue #136, a
  SIGSEGV inside nvmlDeviceGetCurrPcieLinkGeneration that took the whole server down - ends only that reader.  The
  server starts it again without that call (its reading stays empty), and gives the GPU readings up after
  _Reader.MAX_CRASHES crashes; a call that hangs is ended the same way after _Reader.TIMEOUT seconds in it.
- CPU, RAM, disk: `psutil` when it is installed (setup installs it); without it the CPU and RAM readings fall back to
  the OS (Windows GlobalMemoryStatusEx / GetSystemTimes, Linux /proc) and the disk rate is absent.
Anything that cannot be read is None; nothing here can stop the server.
"""
from __future__ import annotations

import collections
import ctypes
import json
import os
import platform
import queue
import re
import subprocess
import sys
import threading
import time

HISTORY = 60
IDLE_S = 3.0      # the sampler's pause while no request runs and nothing has read the numbers lately (else 1 s)
WATCH_S = 15.0    # "lately": how long after a GET /metrics (or a request) the sampler keeps its once-a-second pace


# ------------------------------------------------------------------------------------------------ NVML (the server)
def gpu_pids():
    """Every process with a compute context on any NVIDIA GPU (NVML), or None when that can't be read (no NVIDIA driver,
    an old driver, a reader that crashed too often)."""
    r = _reader().call({"op": "pids"})
    return None if r is None or r.get("pids") is None else set(r["pids"])


class _Reader:
    """The NVML reader process, one per server (the sampler and gpu_pids() share it, one request at a time).  It
    names each NVML call on its stdout before making it ("@name") and once it returned ("~"), then answers with one
    line of JSON; a reader that ends while a call is open - or is silent for TIMEOUT seconds in one (INIT_TIMEOUT in
    nvmlInit, which can take a while on a box of many GPUs) - had that call crash (or hang): the next reader leaves it
    out (--skip), and the request is asked again once."""
    TIMEOUT = 20.0
    INIT_TIMEOUT = 120.0
    MAX_CRASHES = 5
    MAX_ERRORS = 64

    def __init__(self, argv=None, quiet=False):
        self.argv = list(argv) if argv else [sys.executable, "-I", "-u", os.path.abspath(__file__), "--nvml-child"]
        self.lock = threading.Lock()
        self.skip: set = set()        # the calls that crashed or hung a reader
        self.crashes = 0
        self.off = False              # no NVML here (no NVIDIA driver), or the reader crashed too often
        self.proc = None
        self.lines = None
        self.pump = None
        self.err_pump = None
        self.tail: collections.deque = collections.deque(maxlen=40)   # the reader's stderr: its last words
        self.errors: list = []        # the readings that raised in the reader ({gpu, name, reading, error}), said once
        self._said: set = set()
        self.quiet = quiet            # (--report's own reader: its lines kept in self.notes, not printed)
        self.notes: list = []

    def _say(self, msg):
        if self.quiet:
            self.notes.append(msg)
        else:
            print(msg, flush=True)

    def call(self, req: dict):
        """The reader's answer (a dict) to `req`, or None: no NVML, or the reader crashed on it."""
        with self.lock:
            for _ in range(2):
                if self.off:
                    return None
                try:
                    if self.proc is None:
                        self._start()
                    self.proc.stdin.write(json.dumps(req) + "\n")
                    self.proc.stdin.flush()
                except (OSError, ValueError) as e:
                    if self.proc is None:             # (it could not be started at all)
                        self.off = True
                        self._say(f"[mantissa] the GPU readings are off: their NVML reader did not start ({e})")
                        return None
                    # (it ended between two requests - with no call open: how it ended says why)
                    rep, culprit, why = None, None, f"its pipe broke ({e}): it had ended, {_ended(self._exit_code())}"
                else:
                    rep, culprit, why = self._answer()
                if rep is not None:
                    if not rep.get("ok"):             # no NVML: no NVIDIA driver - nothing to read
                        self.off = True
                        self._stop()
                        return None
                    self._failed(rep.pop("errors", None))
                    return rep
                self._crashed(culprit, why)
            return None

    def _failed(self, errors):
        """The readings the reader left out because they raised: each said once ("a GPU reading failed on GPU 1
        (Tesla P4): power - TypeError: ... - left out") and kept for --report."""
        for e in errors or []:
            if not isinstance(e, dict):
                continue
            key = (e.get("gpu"), e.get("reading"), e.get("error"))
            if key in self._said:
                continue
            self._said.add(key)
            if len(self.errors) < self.MAX_ERRORS:
                self.errors.append(e)
            where = "" if e.get("gpu") is None else f" on GPU {e['gpu']}" + (f" ({e['name']})" if e.get("name") else "")
            self._say(f"[mantissa] a GPU reading failed{where}: {e.get('reading')} - {e.get('error')} - left out, the "
                      "other readings go on")

    def _exit_code(self):
        try:
            code = self.proc.poll()
            return code if code is not None else self.proc.wait(timeout=2)
        except (OSError, subprocess.TimeoutExpired):
            return None

    def _start(self):
        args = self.argv + (["--skip", ",".join(sorted(self.skip))] if self.skip else [])
        kw = {"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0)} if os.name == "nt" else {}
        self.proc = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                     text=True, encoding="utf-8", errors="replace", bufsize=1, **kw)
        q: queue.Queue = queue.Queue()
        self.tail.clear()

        def pump(f=self.proc.stdout):
            try:
                for line in f:
                    q.put(line.rstrip("\r\n"))
            except (OSError, ValueError):
                pass
            q.put(None)

        def pump_err(f=self.proc.stderr, tail=self.tail):    # (always drained: a full pipe would stall the reader)
            try:
                for line in f:
                    tail.append(line.rstrip("\r\n"))
            except (OSError, ValueError):
                pass
        self.pump = threading.Thread(target=pump, name="nvml-reader", daemon=True)
        self.pump.start()
        self.err_pump = threading.Thread(target=pump_err, name="nvml-reader-err", daemon=True)
        self.err_pump.start()
        self.lines = q

    def _answer(self):
        """(reply, None, None), or (None, the NVML call open at the end or None, what happened)."""
        cur, wait = None, self.TIMEOUT
        deadline = time.monotonic() + wait
        while True:
            try:
                line = self.lines.get(timeout=max(0.0, deadline - time.monotonic()))
            except queue.Empty:
                return None, cur, f"no answer in {wait:.0f} s"
            if line is None:
                try:
                    code = self.proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    code = None
                return None, cur, f"it ended, exit code {code}"
            if line.startswith("@"):                   # (each call has its own time)
                cur = line[1:]
                wait = self.INIT_TIMEOUT if cur.startswith("nvmlInit") else self.TIMEOUT
                deadline = time.monotonic() + wait
            elif line == "~":
                cur, wait = None, self.TIMEOUT
                deadline = time.monotonic() + wait
            else:
                try:
                    rep = json.loads(line)
                except ValueError:
                    continue
                if isinstance(rep, dict):            # (anything else on its stdout - a library's own print - is not it)
                    return rep, None, None

    def _stop(self):
        p, self.proc = self.proc, None
        if p is None:
            return
        try:
            p.kill()
            p.wait(timeout=5)
        except (OSError, subprocess.TimeoutExpired):
            pass
        for t in (self.pump, self.err_pump):         # (their pipes' ends once the process is gone)
            if t is not None:
                t.join(timeout=2)
        for f in (p.stdin, p.stdout, p.stderr):
            try:
                if f is not None:
                    f.close()
            except (OSError, ValueError):
                pass

    def _crashed(self, culprit, why):
        self._stop()
        words = _last_words(list(self.tail))
        if words:
            why = f"{why}; its last words: {words}"
        self.crashes += 1
        if culprit:
            self.skip.add(culprit)
        if self.crashes >= self.MAX_CRASHES:
            self.off = True
            self._say(f"[mantissa] the GPU readings are off: their NVML reader crashed {self.crashes} times ({why}) - the "
                      "server goes on without them")
        elif culprit:
            self._say(f"[mantissa] the GPU readings' NVML call {culprit} crashed their reader ({why}): that reading is "
                      "left out from now on - the server goes on")
        else:
            self._say(f"[mantissa] the GPU readings' NVML reader stopped ({why}); starting it again")


def _ended(code) -> str:
    """How a reader process ended, in words: its exit code, the signal that ended it (Linux), a crash (Windows)."""
    if code is None:
        return "its exit code not known"
    if code < 0 and os.name != "nt":
        try:
            import signal
            return f"killed by {signal.Signals(-code).name}" + (" (the system's out-of-memory killer, or another "
                                                                 "program)" if -code == 9 else "")
        except ValueError:
            return f"killed by signal {-code}"
    if os.name == "nt" and code & 0xFFFFFFFF >= 0xC0000000:
        return f"a crash (0x{code & 0xFFFFFFFF:08X})"
    return f"exit code {code}"


def _last_words(lines) -> str:
    """What a reader printed on stderr as it ended, in one line: a Python error (its last line, and where - the
    innermost frame), a native crash's fatal error (faulthandler: the frame it was in), else its last line."""
    lines = [s for s in lines if s.strip()]
    if not lines:
        return ""
    frame = re.compile(r'File "([^"]+)", line (\d+),? in (\S+)')    # (a traceback's frame; faulthandler's: no comma)

    def where(found):
        return f" (in {found.group(3)}, {os.path.basename(found.group(1))} line {found.group(2)})" if found else ""
    fatal = next((i for i, s in enumerate(lines) if s.startswith(("Fatal Python error", "Windows fatal exception"))),
                 None)
    if fatal is not None:                            # (faulthandler: the current thread's frames, innermost first)
        found = next((m for m in (frame.search(s) for s in lines[fatal + 1:]) if m), None)
        return lines[fatal].strip() + where(found)
    if any(s.startswith("Traceback") for s in lines):
        found = None
        for s in lines:
            found = frame.search(s) or found
        return lines[-1].strip()[:300] + where(found)
    return lines[-1].strip()[:300]


_READER = None
_READER_LOCK = threading.Lock()


def _reader() -> _Reader:
    global _READER
    with _READER_LOCK:
        if _READER is None:
            _READER = _Reader()
        return _READER


# ------------------------------------------------------------------------------------------------ NVML (the reader)
class _Nvml:
    """One GPU's readings through NVML (`lib`: the library, initialised - in the reader process only)."""

    class Util(ctypes.Structure):
        _fields_ = [("gpu", ctypes.c_uint), ("memory", ctypes.c_uint)]

    class Mem(ctypes.Structure):
        _fields_ = [("total", ctypes.c_ulonglong), ("free", ctypes.c_ulonglong), ("used", ctypes.c_ulonglong)]

    class Proc1(ctypes.Structure):                       # nvmlProcessInfo_v1_t
        _fields_ = [("pid", ctypes.c_uint), ("used", ctypes.c_ulonglong)]

    class Proc2(ctypes.Structure):                       # nvmlProcessInfo_v2_t (the _v2 and _v3 calls: 24 bytes)
        _fields_ = [("pid", ctypes.c_uint), ("used", ctypes.c_ulonglong), ("gi", ctypes.c_uint), ("ci", ctypes.c_uint)]

    class Pci(ctypes.Structure):                         # nvmlPciInfo_t
        _fields_ = [("bus_legacy", ctypes.c_char * 16), ("domain", ctypes.c_uint), ("bus", ctypes.c_uint),
                    ("device", ctypes.c_uint), ("pci_device_id", ctypes.c_uint), ("pci_subsystem_id", ctypes.c_uint),
                    ("bus_id", ctypes.c_char * 32)]

    def __init__(self, lib, index=0):
        self.lib, self.dev = lib, None
        self.errors: list = []        # [(reading, "Type: message")]: the readings that raised, for the server (safe())
        if lib is None:
            return
        h = ctypes.c_void_p()
        try:
            get = getattr(lib, "nvmlDeviceGetHandleByIndex_v2", None) or lib.nvmlDeviceGetHandleByIndex
            if get(ctypes.c_uint(index), ctypes.byref(h)) == 0:
                self.dev = h
        except (AttributeError, OSError):
            pass
        except Exception as e:  # noqa: BLE001 - no handle: this GPU is not read (the error goes to the server)
            self._failed("the card's handle", e)

    def ok(self):
        return self.lib is not None and self.dev is not None

    def _failed(self, reading, e):
        self.errors.append((reading, f"{type(e).__name__}: {e}"[:300]))

    def safe(self, reading, fn, *args, default=None):
        """fn(*args) - one reading - or `default` when it raises (a TypeError from ctypes, a value it cannot convert,
        ...): that value is left out, the error kept in self.errors for the server, and the reader goes on.  Without
        this a Python error after an NVML call had returned ended the reader with no call open: the server could not
        tell what to leave out, started it again, and the same reading ended it again (a report's Tesla P4 + V100)."""
        try:
            return fn(*args)
        except Exception as e:  # noqa: BLE001 - one reading's failure must not end the others
            self._failed(reading, e)
            return default

    def _uint(self, fn, *args):
        v = ctypes.c_uint()
        try:
            return v.value if getattr(self.lib, fn)(self.dev, *args, ctypes.byref(v)) == 0 else None
        except (AttributeError, OSError):
            return None

    def _scaled(self, fn, scale, *args):
        v = self._uint(fn, *args)
        return v / scale if v is not None else None

    def procs(self):
        """{pid: bytes it holds on this GPU (None: NVML can't say, as on Windows)} of the processes with a compute
        context on it, or None when NVML can't list them."""
        for fn, st in (("nvmlDeviceGetComputeRunningProcesses_v3", self.Proc2),
                       ("nvmlDeviceGetComputeRunningProcesses_v2", self.Proc2),
                       ("nvmlDeviceGetComputeRunningProcesses", self.Proc1)):
            f = getattr(self.lib, fn, None)
            if f is None:
                continue
            # (room for 256 records of up to twice this size: a driver whose record is larger stays inside it)
            n, buf = ctypes.c_uint(256), (st * 512)()
            try:
                if f(self.dev, ctypes.byref(n), buf) == 0:      # (NVML_VALUE_NOT_AVAILABLE: all ones)
                    return {int(buf[i].pid): None if buf[i].used >= 2**63 else int(buf[i].used)
                            for i in range(min(int(n.value), 256))}
            except OSError:
                pass
        return None

    def pids(self):
        """The processes with a compute context on this GPU, or None when NVML can't say."""
        p = self.procs()
        return None if p is None else set(p)

    def pci(self):
        """The card's PCI address as "0000:01:00" (domain:bus:device; the engine's VRAM lines carry CUDA's), or None."""
        info = self.Pci()
        for fn in ("nvmlDeviceGetPciInfo_v3", "nvmlDeviceGetPciInfo_v2", "nvmlDeviceGetPciInfo"):
            f = getattr(self.lib, fn, None)
            try:
                if f is not None and f(self.dev, ctypes.byref(info)) == 0:
                    return f"{info.domain:04x}:{info.bus:02x}:{info.device:02x}"
            except OSError:
                pass
        return None

    def name(self):
        buf = ctypes.create_string_buffer(96)
        try:
            if self.lib.nvmlDeviceGetName(self.dev, buf, ctypes.c_uint(96)) == 0:
                return buf.value.decode(errors="replace")
        except (AttributeError, OSError):
            pass
        return None

    def _util(self):
        u = self.Util()
        try:
            return int(u.gpu) if self.lib.nvmlDeviceGetUtilizationRates(self.dev, ctypes.byref(u)) == 0 else None
        except (AttributeError, OSError):
            return None

    def _mem(self):
        m = self.Mem()
        try:
            if self.lib.nvmlDeviceGetMemoryInfo(self.dev, ctypes.byref(m)) == 0:
                return int(m.used), int(m.total)
        except (AttributeError, OSError):
            pass
        return None

    # the readings: (key, how) - each read on its own (safe): one that raises is None, the rest are read
    # (a passively cooled Tesla has no fan to read - not asked here; its power, PCIe link and throughput calls can be
    #  missing or answer NOT_SUPPORTED on an old board: None, as any call that does not answer 0)
    def _readings(self):
        return (("temp", lambda: self._uint("nvmlDeviceGetTemperature", ctypes.c_uint(0))),        # NVML_TEMPERATURE_GPU
                ("temp_slow", self._temp_slow),
                ("power", lambda: self._scaled("nvmlDeviceGetPowerUsage", 1000.0)),
                ("power_limit", lambda: self._scaled("nvmlDeviceGetEnforcedPowerLimit", 1000.0)),
                ("pcie_gen", lambda: self._uint("nvmlDeviceGetCurrPcieLinkGeneration")),        # drops at idle
                ("pcie_gen_max", lambda: self._uint("nvmlDeviceGetMaxPcieLinkGeneration")),
                ("pcie_width", lambda: self._uint("nvmlDeviceGetCurrPcieLinkWidth")),
                ("pcie_rx_mb", lambda: self._scaled("nvmlDeviceGetPcieThroughput", 1024.0, ctypes.c_uint(1))),  # KB/s
                ("pcie_tx_mb", lambda: self._scaled("nvmlDeviceGetPcieThroughput", 1024.0, ctypes.c_uint(0))))

    # the card's own heat limit, read once: where its driver starts to slow it down (NVML_TEMPERATURE_THRESHOLD_SLOWDOWN),
    # else its highest operating temperature (..._GPU_MAX: a laptop card can give that one only) - None: neither given,
    # and the Monitor keeps its usual 87 °C
    _hot, _hot_read = None, False

    def _temp_slow(self):
        if not self._hot_read:
            self._hot_read = True
            for kind in (1, 3):
                v = self._uint("nvmlDeviceGetTemperatureThreshold", ctypes.c_uint(kind))
                if v and 40 <= v <= 130:        # (a value no card has is no reading)
                    self._hot = v
                    break
        return self._hot

    def read(self):
        out = {}
        util = self.safe("util", self._util)
        if util is not None:
            out["util"] = util
        mem = self.safe("mem", self._mem)
        if mem is not None:
            out["mem_used"], out["mem_total"] = mem
        for key, how in self._readings():
            out[key] = self.safe(key, how)
        return out


# every NVML call's arguments and result (nvml.h), declared once on the library: none is default-typed
_U, _PU, _D = ctypes.c_uint, ctypes.POINTER(ctypes.c_uint), ctypes.c_void_p
_SIGS = {
    "nvmlInit_v2": [], "nvmlInit": [],
    "nvmlDeviceGetCount_v2": [_PU], "nvmlDeviceGetCount": [_PU],
    "nvmlDeviceGetHandleByIndex_v2": [_U, ctypes.POINTER(_D)], "nvmlDeviceGetHandleByIndex": [_U, ctypes.POINTER(_D)],
    "nvmlDeviceGetUtilizationRates": [_D, ctypes.POINTER(_Nvml.Util)],
    "nvmlDeviceGetMemoryInfo": [_D, ctypes.POINTER(_Nvml.Mem)],
    "nvmlDeviceGetTemperature": [_D, _U, _PU], "nvmlDeviceGetTemperatureThreshold": [_D, _U, _PU],
    "nvmlDeviceGetPowerUsage": [_D, _PU], "nvmlDeviceGetEnforcedPowerLimit": [_D, _PU],
    "nvmlDeviceGetCurrPcieLinkGeneration": [_D, _PU], "nvmlDeviceGetMaxPcieLinkGeneration": [_D, _PU],
    "nvmlDeviceGetCurrPcieLinkWidth": [_D, _PU], "nvmlDeviceGetPcieThroughput": [_D, _U, _PU],
    "nvmlDeviceGetComputeRunningProcesses_v3": [_D, _PU, _D],
    "nvmlDeviceGetComputeRunningProcesses_v2": [_D, _PU, _D],
    "nvmlDeviceGetComputeRunningProcesses": [_D, _PU, _D],
    "nvmlDeviceGetPciInfo_v3": [_D, ctypes.POINTER(_Nvml.Pci)], "nvmlDeviceGetPciInfo_v2": [_D, ctypes.POINTER(_Nvml.Pci)],
    "nvmlDeviceGetPciInfo": [_D, ctypes.POINTER(_Nvml.Pci)],
    "nvmlDeviceGetName": [_D, ctypes.c_char_p, _U],
}


def _open_nvml():
    """NVIDIA's NVML library with every call above declared, or None (no NVIDIA driver)."""
    names = ["nvml.dll", os.path.join(os.environ.get("ProgramFiles", r"C:\Program Files"),
                                      "NVIDIA Corporation", "NVSMI", "nvml.dll")] if os.name == "nt" \
        else ["libnvidia-ml.so.1", "libnvidia-ml.so"]
    for n in names:
        try:
            lib = ctypes.CDLL(n)
        except OSError:
            continue
        for fn, args in _SIGS.items():
            try:
                f = getattr(lib, fn)
            except AttributeError:
                continue
            f.restype, f.argtypes = ctypes.c_int, args
        return lib
    return None


class _Marked:
    """The library as the reader calls it: each call named on stdout before it runs ("@name") and once it returned
    ("~"), so the server knows the call a crash came in; the calls in `skip` are missing (AttributeError, as a call an
    older driver lacks)."""

    def __init__(self, lib, skip, out):
        self._lib, self._skip, self._out, self._fns = lib, set(skip), out, {}

    def __getattr__(self, name):
        if name.startswith("_") or name in self._skip:
            raise AttributeError(name)
        f = self._fns.get(name)
        if f is None:
            real, out = getattr(self._lib, name), self._out

            def f(*args, _real=real, _name=name):
                out.write(f"@{_name}\n")
                out.flush()
                try:
                    return _real(*args)
                finally:
                    out.write("~\n")
                    out.flush()
            self._fns[name] = f
        return f


def _child_main(args, lib=None):
    """The reader process: one JSON request a line on stdin ({"op": "info" | "read", "idx": [GPU, ...]} or
    {"op": "pids"}), one JSON answer a line on stdout; {"ok": false} when there is no NVML.  `lib`: a stand-in for
    the library (tests)."""
    skip = set()
    if "--skip" in args and args.index("--skip") + 1 < len(args):
        skip = {s for s in args[args.index("--skip") + 1].split(",") if s}
    if os.name == "nt":       # a crash ends the process at once (no error dialog that would hold it)
        try:
            ctypes.windll.kernel32.SetErrorMode(0x0001 | 0x0002 | 0x8000)
        except (AttributeError, OSError):
            pass
    try:                      # a native crash here prints where it was (the server keeps the reader's last words)
        import faulthandler
        faulthandler.enable(file=sys.stderr)
    except (ImportError, OSError, ValueError, AttributeError, RuntimeError):
        pass
    out = sys.stdout
    real = lib if lib is not None else _open_nvml()
    nv = _Marked(real, skip, out) if real is not None else None
    ok = False
    if nv is not None:
        try:
            init = getattr(nv, "nvmlInit_v2", None) or nv.nvmlInit
            ok = init() == 0
        except (AttributeError, OSError):
            ok = False
    devs: dict = {}
    names: dict = {}
    sent: set = set()          # (each reading's error once per reader; the server says it once per server)
    errors: list = []

    def dev(i):
        if i not in devs:
            devs[i] = _Nvml(nv, i)
        return devs[i]

    def name(i):
        if i not in names:
            names[i] = dev(i).safe("name", dev(i).name) if dev(i).ok() else None
        return names[i]

    def take(i):
        """GPU i's new reading errors into `errors` (with the card's name)."""
        d = devs.get(i)
        if d is None or not d.errors:
            return
        nm = name(i)                           # (read first: its own error, if any, joins the list)
        got, d.errors = d.errors, []
        for reading, err in got:
            if (i, reading, err) not in sent:
                sent.add((i, reading, err))
                errors.append({"gpu": i, "name": nm, "reading": reading, "error": err})

    def reading(i):
        d = dev(i)
        if not d.ok():
            return None
        r = d.read()
        p = d.safe("procs", d.procs)
        r["procs"] = None if p is None else [[pid, used] for pid, used in p.items()]
        return r

    def info(i):
        d = dev(i)
        return {"index": i, "ok": d.ok(), "pci": d.safe("pci", d.pci) if d.ok() else None, "name": name(i)}

    def count():
        n = ctypes.c_uint()
        try:
            fn = getattr(nv, "nvmlDeviceGetCount_v2", None) or nv.nvmlDeviceGetCount
            return int(n.value) if fn(ctypes.byref(n)) == 0 else None
        except (AttributeError, OSError):
            return None

    def all_pids():
        n = count()
        if n is None:
            return None
        pids = set()
        for i in range(n):
            p = dev(i).safe("procs", dev(i).pids) if dev(i).ok() else None
            if p is None:
                return None
            pids |= p
        return sorted(pids)

    def probe():
        """--report: every GPU's readings, each one's value (None: not given) - the errors come with the answer."""
        return [dict(info(i), values=reading(i)) for i in range(count() or 0)]

    def answer(op, idx):
        if not ok:
            return {"ok": False}
        if op == "info":
            return {"ok": True, "gpus": [per_gpu(i, info) for i in idx]}
        if op == "read":
            return {"ok": True, "gpus": [per_gpu(i, reading) for i in idx]}
        if op == "pids":
            return {"ok": True, "pids": all_pids()}
        if op == "probe":
            return {"ok": True, "gpus": probe()}
        return {"ok": True}

    def per_gpu(i, how):
        try:
            return how(i)
        except Exception as e:  # noqa: BLE001 - this GPU's answer empty, the others go on
            dev(i)._failed(f"its {how.__name__}", e)
            return None

    while True:
        line = sys.stdin.readline()
        if not line:
            return
        try:
            req = json.loads(line)
            op, idx = req.get("op"), [int(i) for i in req.get("idx") or []]
        except (ValueError, TypeError, AttributeError):
            continue
        try:
            rep = answer(op, idx)
        except Exception as e:  # noqa: BLE001 - the request's own failure: an empty answer, never the reader's end
            rep = {"ok": True}
            errors.append({"gpu": None, "name": None, "reading": f"the {op} request", "error": f"{type(e).__name__}: {e}"[:300]})
        for i in list(devs):
            take(i)
        if errors:
            rep["errors"], errors = errors, []
        try:
            text = json.dumps(rep)
        except (TypeError, ValueError) as e:     # (a value JSON can't write: the answer without its readings)
            text = json.dumps({"ok": rep.get("ok", True), "errors": (rep.get("errors") or []) + [
                {"gpu": None, "name": None, "reading": f"the {op} answer", "error": f"{type(e).__name__}: {e}"[:300]}]})
        out.write(text + "\n")
        out.flush()


class _NvmlCard:
    """One NVIDIA card through the NVML reader process (_Reader) (gpu_reader)."""

    def __init__(self, index=0, reader=None):
        self.index, self.nv = index, reader or _reader()
        g = ((self.nv.call({"op": "info", "idx": [index]}) or {}).get("gpus") or [None])[0] or {}
        self._ok, self._pci, self._name = bool(g.get("ok")), g.get("pci"), g.get("name")

    def ok(self):
        return self._ok

    def pci(self):
        return self._pci

    def name(self):
        return self._name

    def _reading(self):
        r = ((self.nv.call({"op": "read", "idx": [self.index]}) or {}).get("gpus") or [None])[0]
        return r if isinstance(r, dict) else {}

    def read(self):
        return {k: v for k, v in self._reading().items() if k != "procs"}

    def procs(self):
        p = self._reading().get("procs")
        return None if p is None else {int(pid): b for pid, b in p}


def gpu_reader(index=0):
    """The card's readings: NVML through the reader process."""
    return _NvmlCard(index)


def free_vram_mib(index=0):
    """Free VRAM of a card in MiB, or None when it cannot be read."""
    g = gpu_reader(index)
    if not g.ok():
        return None
    r = g.read()
    if r.get("mem_total") is None or r.get("mem_used") is None:
        return None
    return int((r["mem_total"] - r["mem_used"]) >> 20)


# the Monitor's readings of a card, as the reader gives them (mem: mem_used and mem_total; procs: the processes on it)
READINGS = ("util", "mem_used", "temp", "temp_slow", "power", "power_limit", "pcie_gen", "pcie_gen_max", "pcie_width",
            "pcie_rx_mb", "pcie_tx_mb", "procs")


def readings_report(reader: _Reader | None = None) -> str:
    """--report: what the Monitor's NVML reader gives on every NVIDIA GPU here - a reader of its own (the server's
    may be running), each GPU's readings given or not, and any reading that failed or crashed the reader, with the
    error - so a report names the reading behind a reader that kept stopping."""
    r = reader or _Reader()
    r.quiet = True
    try:
        rep = r.call({"op": "probe"})
    finally:
        r._stop()
    lines = []
    if rep is None and not r.notes:
        return "no NVML here (no NVIDIA driver): nothing to read"
    for g in (rep or {}).get("gpus") or []:
        vals = g.get("values") or {}
        i = g.get("index")
        head = f"GPU {i} {g.get('name') or '?'}" + (f" ({g['pci']})" if g.get("pci") else "")
        if not g.get("ok"):
            lines.append(f"{head}: no NVML handle - not read")
            continue
        missing = [k for k in READINGS if vals.get(k) is None]
        failed = [f"{e.get('reading')} ({e.get('error')})" for e in r.errors if e.get("gpu") == i]
        lines.append(f"{head}: {len(READINGS) - len(missing)} of {len(READINGS)} readings given" +
                     (f"; not given: {', '.join(missing)}" if missing else "") +
                     (f"; FAILED: {'; '.join(failed)}" if failed else ""))
    lines += [f"{e.get('reading')}: {e.get('error')}" for e in r.errors if e.get("gpu") is None]
    lines += [n.replace("[mantissa] ", "") for n in r.notes if "a GPU reading failed" not in n]
    if r.skip:
        lines.append("left out by the reader (crashed or hung it): " + ", ".join(sorted(r.skip)))
    return "\n".join(lines) or "the reader gave no GPU"


# ------------------------------------------------------------------------------------------------ CPU / RAM
def _cpu_name():
    if os.name == "nt":
        try:
            import winreg
            k = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            return winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
        except OSError:
            pass
    elif sys.platform == "darwin":
        try:
            return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True,
                                  timeout=5).stdout.strip() or None
        except (OSError, subprocess.SubprocessError):
            pass
    elif os.path.exists("/proc/cpuinfo"):
        for line in open("/proc/cpuinfo", encoding="utf-8", errors="replace"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or None


class _CpuRamFallback:
    """CPU load and RAM without psutil."""

    def __init__(self):
        self.prev = self._times()

    def _times(self):
        if os.name == "nt":
            idle, kern, user = (ctypes.c_ulonglong() for _ in range(3))
            if ctypes.windll.kernel32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kern), ctypes.byref(user)):
                return idle.value, kern.value + user.value           # kernel time includes idle
            return None
        try:
            f = [int(x) for x in open("/proc/stat").readline().split()[1:]]
            return f[3] + f[4], sum(f)
        except (OSError, ValueError):
            return None

    def cpu(self):
        cur = self._times()
        prev, self.prev = self.prev, cur
        if not cur or not prev or cur[1] == prev[1]:
            return None
        return max(0.0, min(100.0, 100.0 * (1 - (cur[0] - prev[0]) / (cur[1] - prev[1]))))

    @staticmethod
    def ram():
        if os.name == "nt":
            class MS(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
            m = MS()
            m.dwLength = ctypes.sizeof(MS)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
                return m.ullTotalPhys - m.ullAvailPhys, m.ullTotalPhys
            return None, None
        try:
            info = dict(line.split(":", 1) for line in open("/proc/meminfo"))
            total = int(info["MemTotal"].split()[0]) * 1024
            avail = int(info["MemAvailable"].split()[0]) * 1024
            return total - avail, total
        except (OSError, KeyError, ValueError):
            return None, None


# ------------------------------------------------------------------------------------------------ the sampler
class Telemetry:
    def __init__(self, extra=None, gpu_index=0, gpu_indices=None, reader: _Reader | None = None,
                 start=True, busy=None):
        """`extra()` -> dict of more series to record each second (the server's tok/s).  `gpu_index`: the card the
        engine runs on, numbered as nvidia-smi and NVML number them (by PCI bus); `gpu_indices`: all of them when
        the model is split across several (issue #112) - the gpu_* readings are then their total (memory, power,
        PCIe traffic), mean (load) or hottest (temperature), and "gpus" has each card's own.  `reader`: the NVML reader process (the server's own by default); `start`: sample in a thread of its own
        (else sample() only); `busy()` -> whether a request is running: while none is and nobody has read the numbers
        for WATCH_S, the sampler pauses IDLE_S between readings instead of 1 s (issue #685: every reading wakes the
        server and the NVML process - for numbers nobody looks at); a reader of the numbers (snapshot) or touch()
        returns it to once a second at once."""
        self.extra = extra
        self.busy = busy
        self.watched_at = time.monotonic()           # (starts watched: the first readings come at the usual pace)
        self._wake = threading.Event()
        self._slow = False
        self.lock = threading.Lock()
        self.now: dict = {}
        self.hist = collections.defaultdict(lambda: collections.deque(maxlen=HISTORY))
        idx = list(gpu_indices) if gpu_indices and len(gpu_indices) > 1 else [gpu_index]
        self.nv = reader or _reader()
        info = self.nv.call({"op": "info", "idx": idx}) or {}
        cards = [g for g in info.get("gpus") or [] if g and g.get("ok")]
        self.idx = [int(g["index"]) for g in cards]
        self.cards = [(int(g["index"]), g.get("pci"), g.get("name")) for g in cards]   # (the GPU map's)
        try:
            import psutil  # noqa: F401
            self.ps = sys.modules["psutil"]
        except ImportError:
            self.ps = None
        self.fallback = _CpuRamFallback()
        self.static = {
            "gpu_name": " + ".join(g.get("name") or "?" for g in cards) if cards else None,
            "gpu_count": len(cards) or 1,
            "cpu_name": _cpu_name(),
            "cores": (self.ps.cpu_count(logical=False) if self.ps else None) or None,
            "threads": os.cpu_count(),
            "psutil": self.ps is not None,
        }
        self._disk_prev = None
        if start:
            threading.Thread(target=self._loop, daemon=True).start()

    def _disk(self):
        if not self.ps:
            return None, None
        try:
            c = self.ps.disk_io_counters()
        except (OSError, RuntimeError):
            return None, None
        t = time.time()
        prev, self._disk_prev = self._disk_prev, (t, c.read_bytes, c.write_bytes)
        if prev is None or t <= prev[0]:
            return None, None
        dt = t - prev[0]
        return (c.read_bytes - prev[1]) / dt / 2**20, (c.write_bytes - prev[2]) / dt / 2**20

    def _gpu_reads(self):
        """[(index, readings)] of the cards that answered (the reader's; [] when nothing)."""
        if not self.idx:
            return []
        rep = self.nv.call({"op": "read", "idx": self.idx}) or {}
        return [(i, r) for i, r in zip(self.idx, rep.get("gpus") or []) if isinstance(r, dict)]

    def sample(self):
        s = {}
        reads = self._gpu_reads()
        if reads:
            g = {k: v for k, v in reads[0][1].items() if k != "procs"}
            if len(reads) > 1:
                def vals(k):
                    return [r[k] for _, r in reads if r.get(k) is not None]
                for k in ("mem_used", "mem_total", "power", "power_limit", "pcie_rx_mb", "pcie_tx_mb"):
                    v = vals(k)
                    g[k] = sum(v) if v else None
                u = vals("util")
                g["util"] = sum(u) / len(u) if u else None
                t = vals("temp")
                g["temp"] = max(t) if t else None
                t = vals("temp_slow")
                g["temp_slow"] = min(t) if t else None
                s["gpus"] = [{"index": i, "util": r.get("util"), "mem_used": r.get("mem_used"),
                              "mem_total": r.get("mem_total"), "temp": r.get("temp"),
                              "temp_slow": r.get("temp_slow"), "power": r.get("power"),
                              "power_limit": r.get("power_limit"), "pcie_gen": r.get("pcie_gen"),
                              "pcie_gen_max": r.get("pcie_gen_max"), "pcie_width": r.get("pcie_width"),
                              "pcie_rx_mb": r.get("pcie_rx_mb")}
                             for i, r in reads]
            s.update({f"gpu_{k}": v for k, v in g.items()})
            # each card's memory and the processes holding it, for the Monitor's map of a GPU (serve/gpu_map.py)
            by = dict(reads)
            s["vram"] = [{"index": i, "pci": pci, "name": name, "used": by[i].get("mem_used"),
                          "total": by[i].get("mem_total"),
                          "procs": None if by[i].get("procs") is None else {int(p): b for p, b in by[i]["procs"]}}
                         for i, pci, name in self.cards if i in by]
        if self.ps:
            try:
                s["cpu"] = self.ps.cpu_percent(interval=None)
                vm = self.ps.virtual_memory()
                s["ram_used"], s["ram_total"] = vm.total - vm.available, vm.total
            except (OSError, RuntimeError):
                pass
        else:
            s["cpu"] = self.fallback.cpu()
            s["ram_used"], s["ram_total"] = self.fallback.ram()
        s["disk_read_mb"], s["disk_write_mb"] = self._disk()
        if self.extra:
            try:
                s.update(self.extra())
            except Exception:  # noqa: BLE001 - telemetry must never take the server down
                pass
        return s

    def touch(self) -> None:
        """Someone looks at the numbers, or a request starts: back to once a second, now."""
        self.watched_at = time.monotonic()
        if self._slow:
            self._wake.set()

    def pause(self) -> float:
        """The seconds to the next reading."""
        quiet = self.busy is not None and time.monotonic() - self.watched_at > WATCH_S
        try:
            return IDLE_S if quiet and not self.busy() else 1.0
        except Exception:  # noqa: BLE001 - not known: the usual pace
            return 1.0

    def _loop(self):
        last = time.monotonic()
        while True:
            try:
                s = self.sample()
            except Exception:  # noqa: BLE001 - a reading that fails is empty this second; the sampler goes on
                s = {}
            now = time.monotonic()
            # (a reading after a long pause stands for each of its seconds: the series stay a second apart)
            held = max(1, min(int(IDLE_S) + 1, int(round(now - last))))
            last = now
            with self.lock:
                self.now = s
                for k in ("gpu_util", "gpu_mem_used", "gpu_temp", "gpu_power", "gpu_pcie_rx_mb", "cpu", "ram_used",
                          "disk_read_mb", "tok_s", "prefill_tok_s_mean"):
                    v = s.get(k)
                    for _ in range(held):
                        self.hist[k].append(round(v, 2) if isinstance(v, float) else v)
            wait = self.pause()
            self._slow = wait > 1.0
            if self._slow:
                self._wake.wait(wait)
                self._wake.clear()
                self._slow = False
            else:
                time.sleep(wait)

    def snapshot(self):
        self.touch()                                 # (somebody reads the numbers)
        with self.lock:
            return {"now": dict(self.now), "history": {k: list(v) for k, v in self.hist.items()},
                    "static": dict(self.static)}


if __name__ == "__main__" and sys.argv[1:2] == ["--nvml-child"]:
    _child_main(sys.argv[2:])
