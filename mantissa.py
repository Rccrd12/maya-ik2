#!/usr/bin/env python3
"""Set up and start Qwen4-35B-A3B on your own NVIDIA GPU(s): CUDA from V100 on, Linux and Windows, pictures too.

    ./mantissa.sh                 the first run sets everything up and starts the dashboard; later runs just start it
    ./mantissa.sh --setup         set up again (other GPUs, another context length, another model folder)
    ./mantissa.sh --check         only check this PC

On Windows START-MANTISSA.bat takes the same options.  Both make the private Python environment (.venv) and run this
file.  Its helpers (setup.py) do the PC checks, pip, llama.cpp's source and resumable downloads.

In a terminal the setup runs on a screen of its own (tools/setup_tui.py): the steps, what runs now with a progress
bar, and the questions as menus - then the server runs on the same screen, and every later start too: its dashboard
(the Monitor's numbers from the engine's GET /metrics), its server's output, Ctrl+C stops it.  Its library, Textual,
comes with the project (third_party/wheels) and goes into .venv from there - nothing is downloaded.  --plain or a pipe:
plain text, and the server in the terminal as before; --yes: the setup in plain text.

What the first run does (each step is skipped when it is already done):

  1. checks the PC: NVIDIA GPU(s) of compute capability 7.0+, driver, CUDA toolkit (nvcc), the C++ compiler (g++; on
     Windows Visual Studio's Build Tools - 2019/2022 always, 2026 with CUDA 13.2+), CMake, RAM, CPU
  2. asks: which GPUs (one, or several that split the layers) and how much context
  3. Python packages into .venv, llama.cpp's source at the pinned commit (it lists them and asks first)
  4. compiles the engine (`build/mantissa`) for your GPU(s): 10-30 minutes, once
  5. the model: unsloth's UD-Q4_K_S GGUF of Qwen4-35B-A3B, a download it shows you first - the exact commands and the
     size - and starts only after you answer y (or pass --download-model)
  6. builds the pack (the engine's index of the model files) and the MTP drafter inside the model folder
  7. images: compiles the vision encoder (`build-vision/bin/mantissa-vision`) and fetches the model's vision files
     (shown and asked first like the model; --no-vision skips it)
  8. writes mantissa-qwen4-35b.json and run-mantissa-qwen4-35b.sh (.bat on Windows), measures whether the MTP drafter is
     faster on this PC (or takes your choice), and starts the dashboard on http://127.0.0.1:8080

Nothing is installed system-wide: a missing tool is reported with the command that installs it.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "tools"))
import setup as S  # noqa: E402  Strata's installer: PC checks, pip, llama.cpp, downloads (nothing runs on import)
from setup import ask, fail, ok, run, say, step, warn  # noqa: E402
import mantissa_import as MI  # noqa: E402  --import-model: model files downloaded some other way, found by size + sha256
import mantissa_names as N  # noqa: E402  the settings' names users see (MANTISSA_*) and the older ones the code reads
import mantissa_quants as Q  # noqa: E402  the models' names users see and each config's family

WIN = S.WIN
ME = "START-MANTISSA.bat" if WIN else "./mantissa.sh"      # how this is started, for the messages
UPDATE_EXIT = 75                                   # the server's exit after the dashboard updated Mantissa (serve/update.py)
RESTART_EXIT = 76                                  # ... after it saved a new port: start again on the saved one
SWITCH_FILE = ".mantissa-switch.json"                  # ... or the Models page's note: the config to start (serve/models.py)
ROOT = S.ROOT
BUILD = ROOT / "build"
EXE = BUILD / ("mantissa.exe" if WIN else "mantissa")
STAMP = BUILD / "MANTISSA-BUILD.json"                  # what the engine in build/ was compiled from and for
VBUILD = ROOT / "build-vision"
VEXE = VBUILD / "bin" / ("mantissa-vision.exe" if WIN else "mantissa-vision")  # the image encoder (llama.cpp's mtmd)
VSTAMP = VBUILD / "MANTISSA-BUILD.json"
MIN_CC = 70                                        # Volta (V100) and newer: the kernels are validated from there
SMALL_GPU_SHARE = 0.25                             # choose_gpus: a card under this share of the biggest one's VRAM is left out
MAX_GPUS = 16                                     # the layer split's parts at most
PY_PACKAGES = list(S.PY_PACKAGES)                  # (pillow: pictures in formats other than JPEG/PNG/BMP/GIF)
HF = "https://huggingface.co/{repo}/resolve/{revision}/{path}"


QWEN_PACK_TOOLS = ("tools/iq_pack.py", "tools/strata_tokenizer.py", "tools/mtp_from_gguf.py")
# KV format: INT8 with an FP16 scale a 64 values (--kv int8: the model card's own llama.cpp line runs q8_0 K / V; the
# attention's time the same as FP16's, half its VRAM left to experts)
QWEN_KV = "int8"
# Qwen4-35B-A3B (Qwen/Qwen4-35B-A3B: qwen4exp at 35B, 3B active - 40 layers, 256 experts with 8 a token, GatedDeltaNet
# layers with sparse attention every 4th, hyper-connections, a per-layer n-gram table, an MTP block) in unsloth's
# UD-Q4_K_S GGUF: the same Qwen path, two shards (1 the weights with the MTP block, 2 the n-gram table alone; pinned,
# sha256-checked: tools/qwen/download_qwen4_35b.json).  Made for one 8 GB GPU: its 18 GiB of experts fit a 32 GB PC's
# RAM (the engine's resident arena: --experts-from-gguf auto), the most-routed in VRAM.  Measured on a laptop (RTX 5070
# Laptop 8 GB, Core Ultra 9 285H, 32 GB): 53-60 tok/s decoded with its MTP drafts in windows of 2 (--spec 2), prompts
# read at ~1000 tok/s; its n-gram table read unbuffered (--ple-io direct, 256 rows in flight).  Past QWEN4_KV_VRAM of
# the VRAM the KV cache goes 4-bit and stays all in VRAM (--kv q4_0 --kv-streaming off) while that fits
# QWEN4_KV_Q4_VRAM of it, else it streams from pinned RAM (--kv-resident) - qwen4_kv.
QWEN4 = "qwen4-35b"                                # (its key: --qwen-quant, the installer record's qwen_quant)
QWEN4_DIR = "Qwen4-35B-A3B-UD-Q4_K_S"              # (its folder in the models folder, the installer's "quant")
QWEN4_MANIFEST = ROOT / "tools" / "qwen" / "download_qwen4_35b.json"
QWEN4_MODEL_NAME = "qwen4-35b-a3b"
QWEN4_CONTEXTS = [16384, 32768, 65536, 131072, 262144]
QWEN4_DEFAULT_CONTEXT = 65536
# KV bytes a context token: 10 sparse-attention layers (every 4th of 40) x K and V (2 heads x 256) in INT8 with an FP16
# scale a 64 values, and the indexer's pooled keys
QWEN4_KV_BYTES = 10 * (2 * 2 * 256 + 2 * 2 * 256 // 64 * 2 + 128)
QWEN4_KV_VRAM = 0.03                               # (the share of the VRAM the resident KV cells may take)
# KV bytes a context token in 4 bits (--kv q4_0: K and V rotated, a Q4_0 block of 18 bytes a 32 values; the indexer's
# keys as before)
QWEN4_KV_Q4_BYTES = 10 * (2 * 2 * 256 // 32 * 18 + 128)
# (the share of the VRAM a 4-bit KV cache all in VRAM may take: 128K on 8 GB.  Measured there at 120K against INT8
# streamed: decode the same (52.5/49.4 vs 52.0/49.4 tok/s), prompts 9-13% slower (fewer expert slots), the RAM left
# free >= 1 GB instead of 18-75 MB, needle-in-a-haystack 12/12 both with needles at 5-95% of the context)
QWEN4_KV_Q4_VRAM = 0.12
# the engine's settings measured best for it (on top of write_config_qwen's own, with --spec 2 and --prefill 2048)
# (--vram-reserve-mib 1200: on the 8 GB laptop 1200 decodes like 700 - the adaptive tier makes up the ~280 slots -
# and a 128K prompt there once ran the card out of memory with 700's ~360 MB left free)
# (--adapt-every 1 --adapt-swaps 24: the adaptive tier's copies a round at a time instead of 96 every 4 rounds -
# ~2.4 ms/round faster there over 7 interleaved rounds, and it held 51+ tok/s while other programs loaded the CPU)
# (--cuda-loading lazy: the engine's default EAGER module loading also loads all of cuBLAS at the first prompt - +1.9 GB
# of RAM and ~240 MB of VRAM there; lazy kept >= 1.2 GB of RAM available at 128K, where EAGER left 0.3-0.5 GB and the
# expert pool faulting, and decoded 46.7 against 42.7 tok/s (medians of 3 interleaved pairs); images unchanged)
QWEN4_ARGS = ["--ple-io", "direct", "--ple-inflight", "256", "--experts-from-gguf", "auto", "--vram-reserve-mib", "1200",
              "--adapt-every", "1", "--adapt-swaps", "24", "--cuda-loading", "lazy"]
# unsloth's GGUFs listed (each with its own manifest, folder and served name), by --qwen-quant key, smallest first:
# UD-Q4_K_S (QWEN4, the setup's own before the others) and the other Q3 and Q4 quants of the same model
# (mantissa_quants.QWEN4_QUANTS), each in tools/qwen/download_qwen4_35b_<quant>.json.  All are served under the same
# name; their second shard, the n-gram table, is the same file in all of them (one sha256: linked, not downloaded again).
QWEN_UNSLOTH = {key: (f"Qwen4-35B-A3B-{quant}",
                      QWEN4_MANIFEST if key == QWEN4 else
                      ROOT / "tools" / "qwen" / f"download_qwen4_35b_{quant[3:].lower()}.json", QWEN4_MODEL_NAME)
                for key, quant in Q.QWEN4_QUANTS.items()}
QWEN_QUANTS = tuple(QWEN_UNSLOTH)
# Inkling 2 Mini as unsloth publishes it (the Windows release downloads it; Lumo starts it): where --import-model puts it
INKLING_DIR, INKLING_FILE, INKLING_MMPROJ = "Inkling-2-Mini", "Inkling-2-Mini-UD-Q4_K_XL.gguf", "mmproj-BF16.gguf"
# the RAM the PC keeps besides the experts (the system, the engine's dense weights and buffers, the KV cache it streams,
# the programs open): the setup recommends the largest quant whose experts fit the RAM less this - on 32 GB (31.6 GiB)
# UD-Q4_K_S, the one measured there (18 GiB of experts; the RAM left at 120K of context was ~0.1 GB)
QWEN4_RAM_HEADROOM_GIB = 13.0
# the experts a GPU caches in VRAM are not kept in RAM: the VRAM less the engine's own ~3.3 GiB (dense weights, KV,
# buffers) and a reserve for the desktop (0.9 GiB up to 7 GiB of VRAM, 1.2 above). The headroom above was measured
# on an 8 GB GPU, so the recommendation credits only the cache beyond that GPU's (QWEN4_REF_VRAM_GIB)
QWEN4_ENGINE_VRAM_GIB = 3.3
QWEN4_REF_VRAM_GIB = 8.0
QWEN_SHOWN = Q.SHOWN["qwen"]
SHARD_RE = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$")


def exe_for_target(target: str) -> Path:
    """The engine binary for a build target name ("mantissa")."""
    return EXE


PACK_FILES = ("index.txt", "native_experts.txt", "dense.bin", "tokenizer/vocab.json", "tokenizer/merges.txt",
              "tokenizer/token_type.json", "tokenizer/chat_template.jinja")


# ------------------------------------------------------------------------------------------------ small helpers
def hf_url(repo: str, revision: str, folder: str, file: str) -> str:
    """A file's download URL on Hugging Face (folder "" = the repo's top)."""
    return HF.format(repo=repo, revision=revision, path=f"{folder}/{file}" if folder else file)


def read_json(path: Path) -> dict:
    try:
        return N.env_in(json.loads(path.read_text(encoding="utf-8-sig")))   # (a config's settings: see mantissa_names)
    except (OSError, ValueError):
        return {}


def configs() -> list:
    """The installed models' configs, the most recently used first - not the dashboard's settings the server keeps
    beside each (<config>.shared-settings.json), which a restart took for a config of the CUDA backend."""
    return sorted(N.config_files(ROOT), key=lambda p: p.stat().st_mtime, reverse=True)


def zfs_arc_gb(path: str = "/proc/spl/kstat/zfs/arcstats") -> float:
    """What ZFS's ARC holds above its floor (c_min), in GiB: it gives that back under pressure, as the page cache does,
    but MemAvailable leaves it out (#89); 0 without ZFS."""
    vals = {}
    try:
        with open(path) as f:
            for line in f:
                p = line.split()
                if len(p) == 3 and p[0] in ("size", "c_min") and p[2].isdigit():
                    vals[p[0]] = int(p[2])
    except OSError:
        return 0.0
    if "size" not in vals or "c_min" not in vals:
        return 0.0
    return max(0, vals["size"] - vals["c_min"]) / 2**30


def mem_gb() -> tuple:
    """(total, available) RAM in GiB - the engine sizes its RAM tier from MemAvailable and ZFS's reclaimable ARC (on
    Windows ullAvailPhys)."""
    if WIN:
        m = S._memory_status()
        return m.ullTotalPhys / 2**30, m.ullAvailPhys / 2**30
    if sys.platform == "darwin":             # free + inactive + speculative pages: what a new program can take
        vm, total = S.out(["vm_stat"]), S.out(["sysctl", "-n", "hw.memsize"]).strip()
        page = re.search(r"page size of (\d+) bytes", vm)
        pages = sum(int(n) for n in re.findall(r"^Pages (?:free|inactive|speculative):\s+(\d+)", vm, re.M))
        return int(total or 0) / 2**30, pages * int(page.group(1) if page else 0) / 2**30
    info = {}
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                k, v = line.split(":", 1)
                info[k] = int(v.split()[0]) * 1024 / 2**30
    except (OSError, ValueError):
        pass
    avail = info.get("MemAvailable", 0.0)
    return info.get("MemTotal", 0.0), avail + zfs_arc_gb() if avail > 0 else avail


def existing(path: Path) -> Path:
    """`path`, or its nearest folder that exists (where it would be created)."""
    while not path.exists() and path.parent != path:
        path = path.parent
    return path


def rotational(path: Path) -> bool:
    """True when `path` is on a spinning disk (best effort: findmnt + lsblk; on Windows the drive's MediaType)."""
    if WIN:
        drive = existing(path).drive[:1]
        return drive.isalpha() and S.out(
            ["powershell", "-NoProfile", "-Command", "Get-PhysicalDisk | Where-Object DeviceId -eq "
             f"(Get-Partition -DriveLetter {drive}).DiskNumber | Select-Object -ExpandProperty MediaType"]).strip() == "HDD"
    src = S.out(["findmnt", "-no", "SOURCE", "--target", str(existing(path))]).strip().split("[")[0]
    rota = S.out(["lsblk", "-ndo", "ROTA", src]).split() if src.startswith("/dev/") else []
    return bool(rota) and rota[0] == "1"


def tool_version(exe: str) -> tuple:
    m = re.search(r"(\d+)\.(\d+)", S.out([exe, "--version"]))
    return (int(m.group(1)), int(m.group(2))) if m else (0, 0)


def venv_tool(name: str):
    p = Path(sys.executable).parent / (name + (".exe" if WIN else ""))
    return str(p) if p.exists() else None


def pick_cmake():
    """CMake 3.24 or newer: the one pip put into .venv first, then the system's."""
    for c in (venv_tool("cmake"), shutil.which("cmake")):
        if c and tool_version(c) >= (3, 24):
            return c
    return None


def choose(question: str, intro: list, options: list, default: int, yes: bool, outro: list = ()) -> int:
    """The answer's index among `options`, each (label, note or None, about or None): a menu on the setup's screen
    (tools/setup_tui.py; `about` shows under the highlighted one), else the numbered list and the number typed."""
    if S.UI is not None and not yes:
        pick = S.UI.choose(question, intro, options, default, outro)
        if pick is not None:
            return pick
    say()
    for line in intro:
        say("  " + line)
    for i, (label, note, _) in enumerate(options, 1):
        say(f"  {i}) {label}" + (f"   ({note})" if note else ""))
    for line in outro:
        say("     " + line)
    return int(ask(question, [str(i) for i in range(1, len(options) + 1)], str(default + 1), yes)) - 1


def gpu_label(g) -> str:
    if g.get("unified_memory"):
        return f"GPU {g['index']} ({g['name']}, {g['vram_gb']:.0f} GB shared with the system)"
    return f"GPU {g['index']} ({g['name']}, {g['vram_gb']:.0f} GB)"


def nvcc_range(archs) -> tuple:
    """The CUDA toolkit versions that can build for these GPUs: (lowest, first too new or None)."""
    lo = (12, 8) if max(archs) >= 100 else (12, 0)  # Blackwell needs 12.8
    hi = (13, 0) if min(archs) < 75 else None       # CUDA 13 no longer compiles for Volta (sm_70) or Pascal (sm_6x)
    return lo, hi


def find_nvcc(archs, given=None) -> tuple:
    """(nvcc, version) for these GPUs: --nvcc, else the newest toolkit that can build for them (Strata's find_nvcc
    takes the newest of all, but CUDA 13 cannot build for Volta), else the newest found (reported as unfit), else
    (None, None)."""
    if given:
        return given, S.nvcc_version(given)
    return pick_nvcc([(c, S.nvcc_version(c)) for c in dict.fromkeys(c for c in nvcc_candidates() if c and Path(c).exists())],
                     archs)


def nvcc_candidates() -> list:
    """Every place a CUDA toolkit's nvcc may be (some do not exist): PATH, CUDA_PATH, the default install folders."""
    exe = "nvcc.exe" if WIN else "nvcc"
    cands = [shutil.which("nvcc"), os.environ.get("CUDA_PATH") and str(Path(os.environ["CUDA_PATH"]) / "bin" / exe)]
    if WIN:
        base = Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "NVIDIA GPU Computing Toolkit" / "CUDA"
        return cands + [str(p / "bin" / exe) for p in sorted(base.glob("v*"))]
    cands += [str(p / "bin" / exe) for p in sorted(Path("/usr/local").glob("cuda*"))]
    return cands + [str(p / "bin" / exe) for p in sorted(Path("/opt").glob("cuda*"))] + ["/usr/bin/nvcc"]


def pick_nvcc(found, archs) -> tuple:
    """Of [(nvcc, version)], the newest that can build for `archs`, else the newest, else (None, None)."""
    found = sorted([f for f in found if f[1]], key=lambda f: f[1], reverse=True)
    lo, hi = nvcc_range(archs)
    fit = [f for f in found if f[1] >= lo and (hi is None or f[1] < hi)]
    return (fit or found or [(None, None)])[0]


def toolkit_hint(archs) -> str:
    if WIN:
        return ("NVIDIA's CUDA Toolkit 12.8 for Windows (the driver can stay as it is): "
                "https://developer.nvidia.com/cuda-12-8-0-download-archive" +
                (" - Volta (V100) and Pascal need 12.x, CUDA 13 dropped them" if min(archs) < 75 else ""))
    if min(archs) < 75:
        return ("Volta (V100) and Pascal need CUDA 12.x - Ubuntu 24.04: sudo apt-get install -y nvidia-cuda-toolkit "
                "(CUDA 12.0), "
                "or NVIDIA's cuda-toolkit-12-8 package: https://developer.nvidia.com/cuda-12-8-0-download-archive")
    if max(archs) >= 100:
        return "NVIDIA's cuda-toolkit-12-8 (or newer) package: https://developer.nvidia.com/cuda-downloads"
    return ("Ubuntu 24.04: sudo apt-get install -y nvidia-cuda-toolkit (CUDA 12.0), or NVIDIA's packages: "
            "https://developer.nvidia.com/cuda-downloads")


def cuda_lib_dirs(nvcc: str) -> list:
    """The toolkit's library folders for the engine's LD_LIBRARY_PATH (none for a distribution's /usr/bin/nvcc); on
    Windows its DLL folders (bin, and bin\\x64 in CUDA 13) for the engine's PATH."""
    if WIN:
        b = Path(nvcc).parent
        return [str(p) for p in (b, b / "x64") if p.is_dir()]
    base = Path(nvcc).resolve().parent.parent
    if base == Path("/usr"):
        return []
    return [str(p) for p in (base / "lib64", base / "targets" / "x86_64-linux" / "lib") if p.is_dir()]


# ------------------------------------------------------------------------------------------------ 1. the PC
def choose_gpus(a, found, min_cc: int = MIN_CC, family: str = "") -> list:
    """The GPUs the model runs on: --gpu / --gpus, else asked when several can share it (all of them recommended)."""
    byid = {g["index"]: g for g in found}
    usable = [g for g in found if int(g["arch"]) >= min_cc]
    if a.gpus or a.gpu is not None:
        try:
            want = [int(x) for x in str(a.gpus).split(",") if x.strip()] if a.gpus else [a.gpu]
        except ValueError:
            fail(f"--gpus takes GPU numbers as nvidia-smi numbers them, e.g. --gpus 0,1, not {a.gpus!r}")
        if not 1 <= len(want) <= MAX_GPUS or len(set(want)) != len(want):
            fail(f"Mantissa runs on one GPU or splits the model's layers across up to {MAX_GPUS}: --gpu 0, or "
                 "--gpus 0,1,2,3 (each number once)")
        for i in want:
            if i not in byid or int(byid[i]["arch"]) < min_cc:
                fail(f"GPU {i} cannot be used" + ("" if i in byid else " (not found)"),
                     "use one of: " + ", ".join(str(g["index"]) for g in usable))
        return [byid[i] for i in want]
    if not usable:
        fail("none of the GPUs can run this model",
             f"it needs an NVIDIA GPU of compute capability {min_cc / 10:.1f} or newer (" +
             ("V100 and newer)" if min_cc < 80 else "RTX 30 / A100 and newer)"))
    best = sorted(usable, key=lambda g: (-round(g["vram_gb"]), g["index"]))
    # A card with under a quarter of the biggest one's VRAM (a 2 GB display card beside 32 GB ones) still gets whole
    # layers of the split and runs out of memory at the pack; the automatic pick leaves it out (--gpus still takes it).
    small = [g for g in best[1:] if g["vram_gb"] < SMALL_GPU_SHARE * best[0]["vram_gb"]]
    for g in small:
        say(f"    {gpu_label(g)} is left out: too little VRAM beside the others for a part of the split "
            f"(--gpus takes it anyway)")
    best = [g for g in best if g not in small]
    if len(best) == 1:
        return best
    opts = ([best[:MAX_GPUS]] if len(best) > 2 else []) + [best[:2], best[:1]]
    labels = []
    for gs in opts:
        if len(gs) > 2:
            labels.append(f"all {len(gs)} together: GPUs " + ", ".join(str(g["index"]) for g in gs) +
                          f" ({sum(g['vram_gb'] for g in gs):.0f} GB of VRAM)")
        elif len(gs) == 2:
            labels.append(f"{gpu_label(gs[0])} + {gpu_label(gs[1])} together")
        else:
            labels.append(f"{gpu_label(gs[0])} only")
    intro = ["It can run on one GPU, or split the model's layers across several: each then caches the experts of "
             "its", "own layers, so together they hold more of them."]
    pick = choose("Which GPUs?", intro,
                  [(label, "recommended" if i == 0 else None, None) for i, label in enumerate(labels)], 0,
                  a.yes or a.check,
                  ["(--gpus picks any others, e.g. --gpus 0,2,5; a model with a draft block drafts tokens on two GPUs "
                   "or more)"] if len(best) > 2 and S.UI is None else [])   # (the plain setup's; not on the screen)
    return opts[pick]


def oomd_active() -> bool:
    """Linux: systemd-oomd runs (stock Ubuntu 22.04 and newer; it ends a session's whole scope when its memory pressure
    stays over 50% for 20 s - a long load's page-cache reclaim can do that, #497)."""
    if WIN or not sys.platform.startswith("linux"):
        return False
    return S.out(["systemctl", "is-active", "systemd-oomd"]).strip() == "active"


def check_pc(a) -> dict:
    step(1, "checking this PC")
    if not (WIN or sys.platform.startswith("linux")):
        fail("it runs on Linux and Windows", "the engine needs an NVIDIA GPU and CUDA")
    min_cc = MIN_CC
    if S.is_wsl():
        warn("this is WSL2, which is not supported: WSL2's driver pins only about 1 GB of RAM for the GPU, and the "
             "engine's RAM tier pins tens of GB. Use a native Linux install.")
    found = S.gpus()
    if not found:
        fail("no NVIDIA GPU found (nvidia-smi did not answer)",
             ("install the NVIDIA driver (https://www.nvidia.com/drivers)" if WIN else
              "install the NVIDIA driver (Ubuntu: sudo ubuntu-drivers install)") + f", restart, and run {ME} again")
    say("  NVIDIA GPUs:")
    for g in found:
        say(f"    {gpu_label(g)} - " + ("can be used" if int(g["arch"]) >= min_cc else
                                       f"too old (this model needs compute capability {min_cc / 10:.1f} or newer)"))
    chosen = choose_gpus(a, found, min_cc)
    archs = sorted({int(g["arch"]) for g in chosen})
    vram = sum(g["vram_gb"] for g in chosen)
    ok("using " + " + ".join(gpu_label(g) for g in chosen) +
       ("" if len(chosen) < 2 else f": the model's layers are split across the {len(chosen)}"))
    if any(g.get("unified_memory") for g in chosen):
        say("  the GPU's memory is the system's RAM: the engine fills it with the most-used experts and leaves the "
            "rest to the RAM tier and the SSD, so the free RAM at the start is what the pool can take")
    problems = []                                      # (what is wrong, how to fix it): all of them at once

    nvcc, nv = find_nvcc(archs, a.nvcc)
    lo, hi = nvcc_range(archs)
    want = f"CUDA {lo[0]}.{lo[1]} or newer" + (
        f" but older than {hi[0]}.0 (CUDA 13 dropped Volta and Pascal)" if hi else "")
    if nvcc is None:
        problems.append((f"the CUDA toolkit (nvcc) is not installed; these GPUs need {want}", toolkit_hint(archs)))
    elif nv is None:
        problems.append((f"{nvcc} does not say its version (nvcc --version)", "pass the toolkit's nvcc with --nvcc"))
    elif nv < lo or (hi is not None and nv >= hi):
        problems.append((f"nvcc {nv[0]}.{nv[1]} ({nvcc}) cannot build for these GPUs; they need {want}",
                         toolkit_hint(archs) + " (toolkits can be installed side by side: the newest that fits is "
                                                "used, or pass one with --nvcc)"))
    else:
        ok(f"CUDA toolkit {nv[0]}.{nv[1]}: {nvcc}")

    drv = min(S.driver_major(g) for g in chosen)
    need_drv = 580 if nv and nv >= (13, 0) else 525
    if drv < need_drv:
        problems.append((f"the NVIDIA driver {chosen[0]['driver']} is too old: {need_drv} or newer is needed",
                         ("" if WIN else "Ubuntu: sudo ubuntu-drivers install, then restart; or ") +
                         "https://www.nvidia.com/drivers"))
    else:
        ok(f"NVIDIA driver {chosen[0]['driver']}")

    if WIN:
        vcvars = S.find_vcvars(nvcc=nvcc)
        if vcvars is None:
            problems.append(("the C++ compiler (Visual Studio Build Tools, 'Desktop development with C++') is "
                             "not installed", "https://visualstudio.microsoft.com/visual-cpp-build-tools/ - in the "
                             "installer tick 'Desktop development with C++' (CUDA 12.x needs 2019 or 2022; "
                             + ("CUDA 12.x does not take 2026 - install 2022 alongside it, or use CUDA 13.2+"
                                if nv and nv < (13, 2) else "2026 works with CUDA 13.2 and newer") + ")"))
        else:
            ok(f"C++ compiler: Visual Studio Build Tools ({vcvars})")
    elif a.host_compiler:
        if shutil.which(a.host_compiler) is None:
            problems.append((f"--host-compiler {a.host_compiler} is not installed",
                             f"Ubuntu/Debian: sudo apt-get install -y {Path(a.host_compiler).name}"))
        else:
            ok(f"C++ compiler for nvcc: {a.host_compiler}")
    elif shutil.which("g++") is None:
        problems.append(("the C++ compiler (g++) is not installed", "Ubuntu/Debian: sudo apt-get install -y build-essential"))
    else:
        ok("C++ compiler: " + (S.out(["g++", "--version"]).splitlines() or ["g++"])[0])

    sc = pick_cmake() or shutil.which("cmake")
    scv = tool_version(sc) if sc else (0, 0)
    if scv >= (3, 24):
        ok(f"CMake {scv[0]}.{scv[1]}")
    else:
        ok((f"CMake {scv[0]}.{scv[1]} is older than 3.24" if sc else "no CMake on PATH") +
           ": a current one goes into .venv in step 3 (pip)")
    ok(f"Python {sys.version.split()[0]} ({sys.prefix})")

    total, avail = mem_gb()
    ok(f"RAM: {total:.0f} GB, {avail:.0f} GB available now" +
       ("" if total >= 60 else " - it runs with 32 GB; more RAM keeps more experts close and is faster"))
    pf = S.page_file_gb()
    need_pf = int(vram + 8.999)   # the card's memory and the pinned RAM tier are both charged to RAM + page file
    if pf is not None and pf < need_pf:
        warn(f"Windows' page file is {pf:.0f} GB; set it to at least {need_pf} GB. Under Windows every allocation on "
             f"the graphics card ({vram:.0f} GB here) and the engine's pinned RAM tier are both charged to RAM + page "
             f"file, so with {pf:.0f} GB the RAM tier stays about {need_pf - pf:.0f} GB short of your free RAM and "
             "those experts are read from the SSD (issue #20: 2.4-4.1 -> 8.4-11 tokens/s on an RTX 5090). \"System "
             f"managed\" can stay small (8 GB on a 128 GB PC): set a custom size of {need_pf} GB or more - System > "
             "About > Advanced system settings > Performance > Advanced > Virtual memory - and restart")
    if oomd_active() and total >= 128:
        warn("systemd-oomd is running: while a large RAM tier loads (the page cache reclaimed for minutes), it can "
             "end the terminal's whole session with nothing in dmesg (issue #497). Stop it for the run (sudo "
             "systemctl stop systemd-oomd) or exempt your session: docs/SETUP.md, 'Linux: systemd-oomd'")
    cpu, avx2, avx512 = S.cpu_info()
    if S.ARM:
        ok(f"CPU: {cpu} (ARM64, {os.cpu_count()} threads; the expert kernels use ggml-cpu's NEON paths)")
    elif not avx2:
        warn(f"the CPU ({cpu}) has no AVX2: the engine runs, its CPU expert lane on ggml's own kernels (slower)")
    else:
        ok(f"CPU: {cpu} ({'AVX-512' if avx512 else 'AVX2'}, {os.cpu_count()} threads)")

    if problems:
        say()
        for what, how in problems:
            say(f"  [X]  {what}")
            say(f"       {how}")
        fail("something the engine needs is missing (above)",
             f"install it and run {ME} again - this script installs nothing system-wide")
    return {"backend": "cuda", "gpus": chosen, "archs": archs, "nvcc": nvcc,
            "vcvars": str(vcvars) if WIN else None}


# ------------------------------------------------------------------------------------------------ 2. choices
def context_label(n: int) -> str:
    """A context size as the menus show it: 32768 -> "32K", 1048576 -> "1M"."""
    return f"{n // 1048576}M" if n % 1048576 == 0 else f"{n // 1024}K"


def choose_context(a, prev_ctx, contexts=QWEN4_CONTEXTS, recommended=QWEN4_DEFAULT_CONTEXT) -> int:
    if a.context:
        return a.context
    default = prev_ctx if prev_ctx in contexts else recommended
    pick = choose("Context?", ["Context length = how much text the model sees at once (the chat, files, tool output). "
                               "A longer one takes", "VRAM from the expert cache, so answers get a little slower:"],
                  [(f"{context_label(c)} tokens", "recommended" if c == recommended else None, None) for c in contexts],
                  contexts.index(default), a.yes)
    return contexts[pick]


def shard_names(m: dict, pattern: str | None = None) -> list:
    """A download's files under their names on Hugging Face: a GGUF's shards, or a model's every file."""
    if "files" in m and pattern is None:
        return list(m["files"])
    return [(pattern or m["file"]).format(i=i, n=m["shards"]) for i in range(1, m["shards"] + 1)]


def old_names(m: dict) -> list:
    """The names a model's files had on Hugging Face before ("was", newest first), each as its list of shards."""
    return [shard_names(m, p) for p in m.get("was") or []]


def hf_name(m: dict, local: Path) -> str:
    """A local file's name on Hugging Face (a file under an earlier name downloads from, and checks against, it)."""
    for names in old_names(m):
        if local.name in names:
            return shard_names(m)[names.index(local.name)]
    return local.name


def config_family(cfg: dict) -> str:
    """"qwen" for a config of the `mantissa` engine's Qwen path, "ik2" for Inkling (mantissa_quants.family_of: the server
    reads configs by it too)."""
    return Q.family_of(cfg)


# each model's name on the setup's screen, under its logo (Qwen's: the model, whichever of its files - never its id)


# ------------------------------------------------------------------------------------------------ 3. tools
def tools_step(a, packages=PY_PACKAGES) -> Path:
    """The Python packages (into .venv) and llama.cpp's source at the pinned commit - listed, and asked, first."""
    step(3, "Python packages and llama.cpp's source")
    stamp = Path(sys.prefix) / ".strata-pip.json"          # S.pip_install's record of what it installed
    have = read_json(stamp) if stamp.exists() else []
    need = [p for p in packages if p not in (have if isinstance(have, list) else [])]
    llama = Path(a.llama_dir).expanduser().resolve() if a.llama_dir else ROOT / "third_party" / "llama.cpp"
    llama_ok = (llama / "ggml" / "CMakeLists.txt").exists() and (llama / "gguf-py").is_dir()
    if a.llama_dir and not llama_ok:
        fail(f"{llama} is not a llama.cpp checkout (its ggml/ and gguf-py/ folders are missing)")
    downloads = []
    if need:
        downloads.append("Python packages from PyPI into .venv: " + ", ".join(need) + " (roughly 50-100 MB)")
    if not llama_ok:
        downloads.append(f"llama.cpp's source at the pinned commit {S.LLAMA_CPP_COMMIT[:10]} from GitHub, "
                         f"{S.LLAMA_CPP_ZIP} (tens of MB): ggml for the engine build, gguf-py for the pack builder")
    if downloads:
        say("  This step downloads:")
        for d in downloads:
            say("    - " + d)
        if ask("  Download them now?", ["y", "n"], "y", a.yes) != "y":
            fail("nothing was downloaded", f"run {ME} again when you are ready (or pass --llama-dir with a "
                                           f"llama.cpp checkout at commit {S.LLAMA_CPP_COMMIT[:10]})")
    S.pip_install(list(packages), ", ".join(packages))
    if not llama_ok:
        llama = S.get_llama_cpp()
    ok(f"llama.cpp {S.LLAMA_CPP_COMMIT[:10]}: {llama}")
    return llama


# ------------------------------------------------------------------------------------------------ 4. the engine
def cached_generator():
    """The CMake generator build/ was configured with before (another one cannot be used there), or None."""
    m = re.search(r"^CMAKE_GENERATOR:INTERNAL=(.*)$", (BUILD / "CMakeCache.txt").read_text(errors="replace"), re.M) \
        if (BUILD / "CMakeCache.txt").exists() else None
    return m.group(1).strip() if m else None


def arch_setting(archs) -> str:
    """CMAKE_CUDA_ARCHITECTURES for these GPUs: the compute capabilities of the cards choose_gpus() took, by name -
    never "native", which also builds for every other card in the PC (a Quadro P400 display card beside V100s: sm_61,
    which the kernels cannot be compiled for)."""
    return ";".join(str(x) for x in archs)


def toolkit_root_defs(nvcc) -> list:
    """CUDAToolkit_ROOT for the toolkit whose nvcc builds the engine.  Without it CMake can take cudart and cuBLAS from
    another toolkit: with --nvcc /opt/cuda-13.0/bin/nvcc on Ubuntu 24.04 that also has the distribution's CUDA 12.0
    (nvidia-cuda-toolkit), the engine was compiled with the 13.0 headers but linked libcudart.so.12 from
    /usr/lib/x86_64-linux-gnu.  The distribution's own nvcc (/usr/bin) keeps CMake's search as before (Strata #1359)."""
    root = Path(nvcc).resolve().parent.parent
    return [] if root == Path("/usr") else [f"-DCUDAToolkit_ROOT={root}"]


def compile_engine(archs, gpu_ids, nvcc, host_compiler, llama: Path, src: str, soft=False,
                   target: str = "mantissa") -> dict | None:
    """cmake configure + build of the `mantissa` target in build/; the exact commands are
    printed as they run.  soft: an update's rebuild (refresh_engine) - a failure stops with the reason and says that
    the engine from before is not started (#805)."""
    def stop(what):
        msg = f"the engine build stopped while {what} (the reason is above)"
        hint = ("common causes: 'unsupported Microsoft Visual Studio version' - CUDA 12.x needs Visual Studio 2019 or "
                "2022 (its Build Tools are enough; only CUDA 13.2 and newer take 2026);" if WIN else
                "common causes: 'unsupported GNU version' - install an older g++ your CUDA accepts (e.g. g++-13) and run "
                "again (it is found by itself), or pass --host-compiler g++-13;") + (
                "\n       'Unsupported gpu architecture compute_70' (or compute_61) - CUDA 13 cannot build for Volta "
                "or Pascal, install CUDA 12.x;\n       the compiler killed (out of memory) - close programs and run it "
                "again "
                "(it continues)")
        if soft:
            # (not the engine compiled before: it is from the older source, and this version's server and config
            #  start it with settings it may not know or silently ignore - #805)
            fail("Mantissa's NVIDIA engine changed with this update, and " + msg + ": the engine from before does not "
                 "match this version, so it is not started",
                 hint + "\n       fix the reason, then start Mantissa again (it compiles again)")
        fail(msg, hint)

    cmake = pick_cmake()
    if cmake is None:
        return stop(f"looking for CMake 3.24+ (pip installs one into .venv: run {ME} --setup)")
    gen = cached_generator()
    ninja = venv_tool("ninja") or shutil.which("ninja")
    conf = [cmake]
    if ninja and gen in (None, "Ninja"):
        conf += ["-G", "Ninja", f"-DCMAKE_MAKE_PROGRAM={ninja}"]
    cuda_archs = arch_setting(archs)
    conf += ["-S", str(ROOT), "-B", str(BUILD), "-DCMAKE_BUILD_TYPE=Release",
             "-DSTRATA_ENABLE_CUDA=ON", f"-DCMAKE_CUDA_ARCHITECTURES={cuda_archs}",
             "-DSTRATA_NATIVE_EXPERTS=ON", "-DSTRATA_BUILD_TESTS=OFF",
             f"-DCMAKE_CUDA_COMPILER={nvcc}", *toolkit_root_defs(nvcc), f"-DSTRATA_GGML_DIR={llama}"]
    if S.ARM and S.arm_cpu_arch():
        conf.append(f"-DGGML_CPU_ARM_ARCH={S.arm_cpu_arch()}")
    if host_compiler:
        conf.append(f"-DCMAKE_CUDA_HOST_COMPILER={shutil.which(host_compiler) or host_compiler}")
    # (CMake's compiler checks see only the chosen cards, numbered as nvidia-smi numbers them)
    env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=",".join(str(i) for i in gpu_ids))
    # nvcc takes 2-4 GB per job on the big kernels: half the threads, and no more jobs than RAM / 4 GB
    jobs = max(2, min((os.cpu_count() or 4) // 2, int(mem_gb()[0] // 4) or 2))
    build = [cmake, "--build", str(BUILD), "--target", target, "-j", str(jobs)]
    say("  Compiling the engine for " + ", ".join(f"sm_{x}" for x in archs) +
        " (10-30 minutes the first time, a few minutes after an update) ...")
    stopped = cmake_steps(conf, build, env, "build-mantissa.bat", nvcc=nvcc)
    if stopped:
        return stop(stopped)
    # the targets compiled from this source for these GPUs
    old = read_json(STAMP)
    same = old.get("src") == src and old.get("archs") == archs and old.get("nvcc") == nvcc
    meta = {"src": src, "archs": archs, "gpu_ids": list(gpu_ids), "nvcc": nvcc, "host_compiler": host_compiler,
            "llama": str(llama), "lib_dirs": cuda_lib_dirs(nvcc), "date": time.strftime("%Y-%m-%d %H:%M"),
            "targets": sorted({target} | (set(old.get("targets") or ["mantissa"]) if same else set()))}
    STAMP.write_text(json.dumps(meta, indent=1), encoding="utf-8")
    ok(f"engine compiled: {exe_for_target(target)}")
    return meta


def cmdline(cmd) -> str:
    """One command as a line of a Windows .bat."""
    return " ".join(f'"{x}"' if re.search(r'[\s;&|<>^()]', str(x)) else str(x) for x in cmd)


def shell_join(cmd) -> str:
    """One command as it is typed here: a POSIX shell, or Windows' cmd."""
    return cmdline(cmd) if WIN else shlex.join(cmd)


def path_unquoted(value: str) -> str:
    """A Windows PATH with the double quotes taken out of its entries (an entry that is quoted because it holds a ';'
    is left out: it cannot be written without them)."""
    entries, cur, quoted = [], [], False
    for ch in value:
        if ch == '"':
            quoted = not quoted
        elif ch == ";" and not quoted:
            entries.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    entries.append("".join(cur))
    return ";".join(e for e in entries if ";" not in e)


def vs_env(env=None) -> dict:
    """The environment for a .bat that calls Visual Studio's vcvars64.bat: PATH's entries without quotes.  A quoted
    entry with a parenthesis in it - "C:\\Program Files (x86)\\NVIDIA Corporation\\PhysX\\Common", as some installers
    write it - stops vcvars64.bat at once with '\\NVIDIA was unexpected at this time.' and the build or the toolkit
    probe with it (issue #251); Windows finds the same programs without the quotes."""
    env = dict(os.environ if env is None else env)
    for k in [k for k in env if k.upper() == "PATH"]:
        if '"' in env[k]:
            env[k] = path_unquoted(env[k])
    return env


def cmake_steps(conf, build, env, bat_name: str, vcvars=None, nvcc=None) -> str | None:
    """CMake's configure, then its build (once more when that stops: it continues where it stopped).  None when both
    worked, else what stopped.  On Windows both run in a .bat that first calls Visual Studio's vcvars64.bat - the
    compiler's environment - the way Strata's setup.py builds there (cmake_build).  `nvcc` says which toolkit the
    CUDA build uses: its release decides whether a VS 2026-only PC is usable (S.find_vcvars)."""
    if not WIN:
        if run(conf, env=env, check=False).returncode != 0:
            return "configuring"
        if run(build, env=env, check=False).returncode != 0:
            say("  (the build stopped - trying it once more: it continues where it stopped)")
            if run(build, env=env, check=False).returncode != 0:
                return "compiling"
        return None
    vcvars = vcvars or S.find_vcvars(nvcc=nvcc)
    if vcvars is None:
        return "looking for Visual Studio's C++ compiler (the Build Tools with 'Desktop development with C++')"
    bat = ROOT / bat_name
    bat.write_text(f'@echo off\r\ncall "{vcvars}" >nul\r\n{cmdline(conf)} || exit /b 3\r\n{cmdline(build)} && exit /b 0'
                   '\r\necho   (the build stopped - trying it once more: it continues where it stopped)\r\n'
                   f'{cmdline(build)} || exit /b 4\r\n', encoding="utf-8")
    say(f"  > {bat}   (Visual Studio's environment, then:)")
    say("  > " + cmdline(conf))
    say("  > " + cmdline(build))
    rc = run(["cmd", "/c", str(bat)], env=vs_env(env), check=False, echo=False).returncode
    return None if rc == 0 else "compiling" if rc == 4 else "configuring"


PROBE_CU ="""#include <cmath>
#include <string>
#include <vector>
__global__ void k(float* x) { x[0] = rsqrtf(x[0]) + sinf(x[1]) + expf(x[2]) + __expf(x[3]) + sqrtf(x[4]); }
int main() { std::vector<std::string> v(1); return (int) std::cos(0.0) - 1 + (int) v.size() - 1; }
"""


def toolchain_for(archs, nvcc_given: str | None, hc_given: str | None) -> tuple:
    """(nvcc, host compiler or None for the default) that compile the engine's kind of CUDA here.  Every installed
    toolkit that can build for these GPUs (newest first; --nvcc alone if given) with the default g++, then each
    installed g++-N (newest first; --host-compiler alone if given), on a small file the way the engine compiles:
    C++20 and the math functions the kernels use.  A toolkit refuses a g++ newer than it supports, and a newer
    glibc's own rsqrtf/sinpi declarations clash with older CUDA headers - nothing but trying tells which pair works
    on a given system.  On Windows the compiler is Visual Studio's (in its vcvars64.bat environment): only the
    toolkits are tried."""
    import tempfile

    if nvcc_given:
        nvccs = [nvcc_given]
    else:
        seen, found = set(), []
        for c in nvcc_candidates():
            if c and Path(c).exists() and os.path.realpath(c) not in seen:
                seen.add(os.path.realpath(c))
                found.append((c, S.nvcc_version(c)))
        lo, hi = nvcc_range(archs)
        nvccs = [c for c, v in sorted((f for f in found if f[1]), key=lambda f: f[1], reverse=True)
                 if v >= lo and (hi is None or v < hi)]
    hcs = [None] if WIN else [hc_given] if hc_given else [None] + sorted(
        {q.name for d in ("/usr/bin", "/usr/local/bin") for q in Path(d).glob("g++-[0-9]*")
         if re.fullmatch(r"g\+\+-\d+", q.name)}, key=lambda n: -int(n[4:]))
    say("  Finding a CUDA toolkit and C++ compiler that build the engine here ...")
    with tempfile.TemporaryDirectory() as t:
        src = Path(t) / "probe.cu"
        src.write_text(PROBE_CU, encoding="utf-8")
        for nv in nvccs:
            vcvars = S.find_vcvars(nvcc=nv) if WIN else None   # which VS a toolkit takes is in its release (S.find_vcvars)
            for c in hcs:
                cmd = [nv, "-std=c++20", "-c", str(src), "-o", str(Path(t) / "probe.o")] + \
                      (["-ccbin", shutil.which(c) or c] if c else [])
                if vcvars:                             # cl.exe is on PATH only inside Visual Studio's environment
                    bat = Path(t) / "probe.bat"
                    bat.write_text(f'@echo off\r\ncall "{vcvars}" >nul\r\n{cmdline(cmd)}\r\n', encoding="utf-8")
                    cmd = ["cmd", "/c", str(bat)]
                if subprocess.run(cmd, capture_output=True, text=True,
                                  env=vs_env() if vcvars else None).returncode == 0:
                    ok(f"{nv} with " + ("Visual Studio's C++ compiler" if WIN else c or "the default g++"))
                    return nv, c
    warn("no installed CUDA toolkit and C++ compiler pair compiled a test file: the build will show why (" +
         toolkit_hint(archs) + ")")
    return (nvccs[0] if nvccs else nvcc_given), hc_given


def build_step(a, pc, llama: Path, target: str = "mantissa") -> dict:
    step(4, "the engine")
    src = S.source_hash(S.ENGINE_SOURCES)              # src/, include/, third_party/ggml, CMakeLists.txt
    meta = read_json(STAMP)
    exe = exe_for_target(target)
    if (exe.exists() and not a.rebuild and meta.get("src") == src and set(pc["archs"]) <= set(meta.get("archs", []))
            and target in (meta.get("targets") or ["mantissa"])
            and (not a.nvcc or a.nvcc == meta.get("nvcc"))
            and (not a.host_compiler or a.host_compiler == meta.get("host_compiler"))):
        ok(f"engine already compiled for " + ", ".join(f"sm_{x}" for x in meta["archs"]) + f": {exe}")
        return meta
    nvcc, hc = toolchain_for(pc["archs"], a.nvcc, a.host_compiler)
    pc["nvcc"] = nvcc or pc["nvcc"]
    return compile_engine(pc["archs"], [g["index"] for g in pc["gpus"]], pc["nvcc"], hc, llama, src, target=target)


def refresh_engine(cfg: dict) -> None:
    """At a start: the engine's source changed since it was compiled (a git pull) - compile what changed."""
    meta = read_json(STAMP)
    exe = Path(cfg["exe"]).resolve()
    if not meta or exe != EXE.resolve():
        return
    src = S.source_hash(S.ENGINE_SOURCES)
    if meta.get("src") == src and "mantissa" in (meta.get("targets") or ["mantissa"]):
        return
    say("  The engine's source changed since it was compiled (an update): compiling what changed ...")
    nvcc, llama = meta.get("nvcc"), Path(meta.get("llama") or ROOT / "third_party" / "llama.cpp")
    if not nvcc or not Path(nvcc).exists() or not (llama / "ggml" / "CMakeLists.txt").exists():
        # (the engine from before would run under this version's server and config: not started - #805)
        fail(f"the engine changed with this update, but the CUDA compiler ({nvcc}) or llama.cpp's source "
             f"({llama}) it was compiled with is gone: the engine from before does not match this version, so it is "
             "not started",
             f"{ME} --setup --rebuild finds the compiler and compiles the engine again")
    gpu_ids = meta.get("gpu_ids") or (cfg.get("gpu") if isinstance(cfg.get("gpu"), list) else [0])
    compile_engine(meta["archs"], gpu_ids, nvcc, meta.get("host_compiler"), llama, src, soft=True, target="mantissa")


# ------------------------------------------------------------------------------------------------ 5. the model
def shard_set(first: Path) -> list:
    """All files of a split GGUF from its first one (<name>-00001-of-0000N.gguf), or just the file."""
    m = SHARD_RE.search(first.name)
    if not m:
        return [first]
    n, stem = int(m.group(2)), first.name[:m.start()]
    return [first.with_name(f"{stem}-{i:05d}-of-{n:05d}.gguf") for i in range(1, n + 1)]


def incomplete(path: Path):
    """Why this GGUF file is not whole, or None when it is: as long as its own tensor directory says (the same test
    as Strata's check_shards, without stopping).  Reads the header only."""
    if not path.exists():
        return "missing"
    from gguf_reader import GGUFFile
    try:
        g = GGUFFile(path)
    except Exception as e:                             # noqa: BLE001 - a partial header raises anything
        return f"not a whole GGUF file ({e})"
    # a shard of metadata alone (unsloth's first: the tokenizer, no tensors) is whole at its header's end - its writer
    # leaves out the alignment padding no data follows (#83), and the engine reads it so
    need = (g.data_start + max(t.offset + (t.expected_bytes() or 0) for t in g.tensors) if g.tensors
            else g.header_end)
    have = path.stat().st_size
    return None if have >= need else f"short: {have:,} of {need:,} bytes"


def file_incomplete(m: dict, path: Path):
    """Why a download's file is not whole, or None when it is: a GGUF by its own tensor directory (incomplete), an
    model's file listed by size, by its published size."""
    if "files" not in m:
        return incomplete(path)
    if not path.exists():
        return "missing"
    have, want = path.stat().st_size, m["files"][hf_name(m, path)]
    return None if have == want else f"{have:,} of {want:,} bytes"


def sha256_ok(path: Path, want) -> bool:
    """`want`: the published sha256, or a list of them - a file published again with only its header changed (v1.0.28:
    the architecture spelled as llama.cpp spells it) keeps the earlier download valid."""
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(64 << 20), b""):
            h.update(b)
    return h.hexdigest() in [w.lower() for w in ([want] if isinstance(want, str) else want)]


VERIFIED = ".mantissa-verified.json"                   # in a model folder: the files whose sha256 matched, by size and time


def sha256_checked(path: Path, want) -> bool:
    """sha256_ok, read once: a file that matched is remembered (VERIFIED) with its size and modification time, and not
    read again until either changes."""
    book = read_json(path.parent / VERIFIED)
    st = path.stat()
    seen = book.get(path.name) or {}
    if seen.get("size") == st.st_size and seen.get("mtime_ns") == st.st_mtime_ns:
        return True
    say(f"  checking {path.name}'s sha256 ...")
    if not sha256_ok(path, want):
        return False
    book[path.name] = {"size": st.st_size, "mtime_ns": st.st_mtime_ns}
    try:
        (path.parent / VERIFIED).write_text(json.dumps(book, indent=1), encoding="utf-8")
    except OSError:
        pass
    return True


def import_catalog(models: Path) -> list:
    """Every published model file Mantissa's setup would put under the models folder, for --import-model: {"label": the
    model's folder, "rel": the file's place, "size": its published size (None for a GGUF the table lists by sha256
    only), "sha": the accepted sha256 values}, with the layout the setup downloads into."""
    import contextlib
    import io
    cat = []

    def add(label: str, base: str, names: dict, sizes: dict | None = None):
        for name, sha in names.items():
            cat.append({"label": label, "rel": f"{base}/{name}", "size": (sizes or {}).get(name),
                        "sha": [x.lower() for x in ([sha] if isinstance(sha, str) else sha)]})

    def entry(label: str, base: str, m: dict):
        if m.get("files"):
            add(label, base, m["sha256"], m["files"])
        else:                                          # (a GGUF: shards, the sha256 per name)
            add(label, base, {n: m["sha256"][n] for n in shard_names(m) if n in m["sha256"]})

    quiet = contextlib.redirect_stdout(io.StringIO())

    def tolerant(make, *args):                         # (a manifest that is not published yet: fail() exits)
        try:
            with quiet:
                return make(*args)
        except (SystemExit, OSError, KeyError, ValueError):
            return None
    for quant, (qdir, _, _) in QWEN_UNSLOTH.items():
        q = tolerant(qwen_entry, quant)
        if q:
            entry(qdir, qdir, q)
            v = tolerant(qwen_vision_model, quant)
            if v:
                entry(qdir, f"{qdir}/vision", v)
    # Inkling 2 Mini (the Windows release's and Lumo's): no revision pinned, so by its name and its GGUF header, in
    # <models>/Inkling-2-Mini where Lumo and the release look; its vision tower only beside it
    cat.append({"label": INKLING_DIR, "rel": f"{INKLING_DIR}/{INKLING_FILE}", "size": None, "sha": [],
                "names": [INKLING_FILE], "check": "inkling2", "least": 10 * 10**9})
    cat.append({"label": INKLING_DIR, "rel": f"{INKLING_DIR}/{INKLING_MMPROJ}", "size": None, "sha": [],
                "names": [INKLING_MMPROJ], "check": "", "least": 10**8, "beside": f"{INKLING_DIR}/{INKLING_FILE}"})
    return cat


def import_model(a, folders) -> int:
    """--import-model <folder or file> ...: find the published model files there by their size and sha256 (whatever
    the downloader named them, in whatever subfolders, also a Hugging Face cache's blobs/snapshots; Inkling's by name
    and header), and use them where they are: hard-linked into the models folder's layout (the same drive), linked
    to (another drive), or copied (--copy, or a yes) when no link can be made; then print what was found, what is
    missing and what did not match.  Nothing is moved or deleted.  Lumo passes the files it found this way."""
    srcs = [Path(os.path.abspath(Path(f).expanduser())) for f in ([folders] if isinstance(folders, str) else folders)]
    for f, src in zip([folders] if isinstance(folders, str) else folders, srcs):
        if not src.exists():
            fail(f"{f} is not there", f"{ME} --import-model <the folder with the downloaded files, or the files>")
    have = configs()
    inst = (read_json(have[0]).get("installer") or {}) if have else {}
    models = (Path(a.models_dir).expanduser().resolve() if a.models_dir else
              Path(inst["models_dir"]) if inst.get("models_dir") else
              Path(inst["data_dir"]) / "models" if inst.get("data_dir") else N.own_models_dirs(ROOT)[0])
    cat = import_catalog(models)
    say(f"  Looking in {', '.join(map(str, srcs))} for Mantissa's model files (by size and sha256, not by name); "
        f"they are used from {models}")
    files = []
    for src in srcs:
        if src.is_dir():
            files += MI.files_under(src)
        else:
            files.append((src, src.resolve(), src.stat().st_size))   # (a cache's link: found by its name)
    got = MI.find(srcs[0], cat, progress=say, files=files)
    placed, shared = MI.choose(got["found"])
    if not placed and not shared:
        warn("none of the files there is one of Mantissa's model files")
    for path, _, size, hits in placed:
        say(f"  found  {path.name}  ({size / 1e9:.2f} GB)  ->  {hits[0]['rel']}" +
            (f" (+{len(hits) - 1} more places)" if len(hits) > 1 else ""))
    for path, labels in shared:
        say(f"  shared {path.name}: used by several models ({', '.join(labels[:3])}, ...) and none of them is in this "
            "folder - left where it is (the setup downloads it with the model)")
    have_lines, missing_lines = MI.report_lines(cat, placed, models)
    for label, absent in missing_lines:
        if absent:
            say(f"  missing for {label}: " + ", ".join(absent[:6]) + (f" and {len(absent) - 6} more" if len(absent) > 6 else ""))
        else:
            say(f"  {label}: every file is here")
    skipped = [(p, s) for p, s in got["unmatched"] if s >= (1 << 20)]
    if skipped:
        say(f"  {len(skipped)} file(s) there did not match any published file and are left alone"
            + (" (a download that is not finished, another version, or another model):" if len(skipped) <= 20 else
               " - the first 20:"))
        for p, s in skipped[:20]:
            say(f"      {p}  ({s / 1e9:.2f} GB)" if s >= 1e8 else f"      {p}  ({s / 1e6:.1f} MB)")
    if not placed:
        return 1
    linked = copied = 0
    skipped_now, unlinked = [], []
    for path, real, size, hits in placed:
        r = MI.place(path, real, size, hits, models, bool(a.copy), say)
        linked, copied = linked + r["linked"], copied + r["copied"]
        skipped_now += r["skipped"]
        if r["unlinked"]:
            unlinked.append((path, real, size, r["unlinked"]))
    if unlinked and not a.copy:
        say()
        say(f"  {len(unlinked)} file(s) are on another drive than {models} and no link to them can be made there" +
            (" (Windows: that needs Developer Mode)" if WIN else "") + ": they can only be copied - the original "
            "stays, so the space is used twice.")
        if ask("  Copy them? (y/n)", ["y", "n"], "n", a.yes) == "y":
            for path, real, size, entries in unlinked:
                r = MI.place(path, real, size, entries, models, True, say)
                copied += r["copied"]
                skipped_now += r["skipped"] + [f"{path.name}: not copied to {models}" for _ in r["unlinked"]]
        else:
            skipped_now += [f"{p} is on another drive: pass --copy to copy it into {models} (the original stays)"
                            for p, _, _, _ in unlinked]
    for line in skipped_now:
        warn(line)
    ok(f"{linked} file(s) used where they are (linked), {copied} copied into {models}; they are recorded as verified "
       "(no second check)")
    say(f"  Now run {ME} --setup and pick the model (or {ME} --setup --model <name>): the files are used where they are.")
    return 0


def file_url(m: dict, name: str) -> str:
    """A download's file on Hugging Face: from the model's repo, or the one its "sources" names for it.  "hub_names": a
    file whose name on the Hub is not its name here."""
    repo, revision = (m.get("sources") or {}).get(name) or (m["repo"], m["revision"])
    folder = (m.get("source_folders") or {}).get(name, m["folder"]) if name in (m.get("sources") or {}) else m["folder"]
    return hf_url(repo, revision, folder, (m.get("hub_names") or {}).get(name, name))


def hf_token() -> str | None:
    """The user's Hugging Face token, for a gated repo's files (download_gguf.json's "gated"): HF_TOKEN (or
    HUGGING_FACE_HUB_TOKEN), else the one `hf auth login` saved (<HF_HOME, or ~/.cache/huggingface>/token)."""
    for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        if os.environ.get(k, "").strip():
            return os.environ[k].strip()
    try:
        t = (Path(os.environ.get("HF_HOME") or Path.home() / ".cache" / "huggingface") / "token").read_text(
            encoding="utf-8").strip()
    except OSError:
        return None
    return t or None


# curl's part of every model download: resume a file where it stopped, and give up on a connection that stalls (under
# 1 KB/s for a minute) so it is run again instead of hanging
CURL_RESUME = ["-C", "-", "--speed-limit", "1024", "--speed-time", "60", "--connect-timeout", "30"]
DL_JOBS = 4         # files fetched at once (Hugging Face sends several streams faster than one)
DL_STUCK = 30       # runs of curl in a row that add nothing to a file before the setup gives up on it


def curl_drops_auth(curl: str) -> bool:
    """Whether this curl leaves a custom Authorization header out of a redirect to another host (7.58.0 and later -
    a gated repo's files redirect to its CDN, which must not get the token); False when its version cannot be read."""
    try:
        out = subprocess.run([curl, "--version"], capture_output=True, text=True, timeout=20).stdout
        v = tuple(int(x) for x in re.match(r"curl (\d+)\.(\d+)", out).groups())
    except (OSError, subprocess.SubprocessError, AttributeError, ValueError):
        return False
    return v >= (7, 58)


def fetch_files(m: dict, shards: list, missing: list, urls: dict) -> None:
    """The missing files with curl, DL_JOBS at a time, each resumed where it stopped and run again whenever its
    connection drops or stalls - a download stopped half way (a dropped line, Ctrl+C, a restart) loses nothing: the
    next run continues every file from its size on disk.  One line says how far the model is.  A gated repo's ("gated"):
    the token in an Authorization header, read by curl from a file only the user can read (not on its command line)."""
    want = {s: (m.get("files") or {}).get(hf_name(m, s)) for s in shards}
    auth = None
    token = hf_token() if m.get("gated") else None
    queue, running = list(missing), {}
    try:   # (from here: whatever happens, the finally removes the token's file)
        if token:
            import tempfile
            auth = Path(tempfile.mkdtemp(prefix="mantissa-hf-")) / "header"   # (mkdtemp's folder: the user's alone)
            fd = os.open(auth, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(f"Authorization: Bearer {token}\n")
        total = sum(want.values()) if all(want.values()) else m.get("download_gb", 0) * 1e9
        size = lambda s: s.stat().st_size if s.exists() else 0   # noqa: E731
        stuck, after, start_size = {s: 0 for s in missing}, {s: 0.0 for s in missing}, {}
        t0, base, last = time.time(), sum(size(s) for s in shards), 0.0
        while queue or running:
            now = time.time()
            for s in [q for q in queue if after[q] <= now][:max(0, DL_JOBS - len(running))]:
                queue.remove(s)
                start_size[s] = size(s)
                cmd = ["curl", "-sS", "-L", "--fail"] + (["-H", f"@{auth}"] if auth else []) + CURL_RESUME + \
                    ["-o", str(s), urls[s]]
                running[s] = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                              stderr=subprocess.PIPE)
            time.sleep(1)
            for s, p in list(running.items()):
                rc = p.poll()
                if rc is None:
                    continue
                del running[s]
                err = (p.communicate()[1] or b"").decode(errors="replace").strip().splitlines()
                have = size(s)
                if want[s] is not None and have > want[s]:   # (more than the file: its tail is wrong - start it over)
                    s.unlink()
                    have = 0
                if want[s] is None and rc == 0 or want[s] is not None and have == want[s]:
                    continue
                stuck[s] = 0 if have > start_size[s] else stuck[s] + 1
                if stuck[s] >= DL_STUCK:
                    S.progress()
                    fail(f"the download of {s.name} keeps stopping without progress "
                         f"({err[-1] if err else f'curl exit code {rc}'})",
                         f"check the connection, then run {ME} --download-model again: it continues where it stopped")
                after[s] = time.time() + min(60, 5 * stuck[s])   # (again at once after progress, slower when stuck)
                queue.append(s)
            if time.time() - last > 2 or not (queue or running):
                last = time.time()
                have = sum(size(s) for s in shards)
                rate = (have - base) / max(1e-3, last - t0)
                eta = (total - have) / rate if rate > 0 and total > have else 0
                left = f" · {int(eta // 3600)} h {int(eta % 3600 // 60):02d} min left" if eta else ""
                share = f" ({100 * have / total:.0f}%)" if total else ""
                S.progress(f"{have / 1e9:.1f} / {total / 1e9:.1f} GB{share} · {rate / 1e6:.0f} MB/s{left} · "
                         f"{len(running)} files at once", have / total if total else None)
    finally:
        for p in running.values():   # (stopped half way: no curl keeps writing behind the setup's back)
            p.terminate()
        if auth is not None:
            auth.unlink(missing_ok=True)
            try:
                auth.parent.rmdir()
            except OSError:
                pass
        S.progress()


def disk_of(path: Path):
    """An id of the disk path is on (its st_dev)."""
    return os.stat(path).st_dev


def linked_downloads(m: dict, d: Path, missing: list) -> dict:
    """The part of a download that lands on another disk than d's: a shard that is a link (a symlink, on Windows too)
    to a file on that disk is written there, not into d.  {the folder it lands in: (GB free on that disk, GB still to
    download into it)}; only for the GGUFs whose shard sizes the manifest lists (m["files"])."""
    out: dict = {}
    if "files" not in m:
        return out
    try:
        home = disk_of(existing(d))
    except OSError:
        return out
    for s in missing:
        if not s.is_symlink():
            continue
        try:
            target = Path(os.path.realpath(s))
            where = existing(target.parent)
            if disk_of(where) == home:
                continue
            have = target.stat().st_size if target.exists() else 0
            need = max(0, m["files"].get(hf_name(m, s), 0) - have) / 1e9
            free = shutil.disk_usage(where).free / 1e9
        except (OSError, KeyError):
            continue
        prev = out.get(str(where), (free, 0.0))
        out[str(where)] = (free, prev[1] + need)
    return out


def offer_download(a, quant: str, d: Path, shards: list, m: dict | None = None) -> bool:
    """Shows what would be downloaded - the source, the size, the exact commands - and downloads only after a yes
    (or --download-model).  False: nothing was downloaded."""
    missing = [s for s in shards if file_incomplete(m, s)]
    urls = {s: file_url(m, hf_name(m, s)) for s in shards}
    on_disk = sum(s.stat().st_size for s in shards if s.exists()) / 1e9
    remaining = max(0.0, m["download_gb"] - on_disk)
    free = shutil.disk_usage(existing(d)).free / 1e9
    curl = shutil.which("curl")
    if curl and m.get("gated") and not curl_drops_auth(curl):   # (an old curl would send the token on to the CDN)
        curl = None
    cmds = [["mkdir"] + ([] if WIN else ["-p"]) + [str(d)]] + \
        [["curl", "-L", "--fail", "--retry", "5"] + CURL_RESUME + ["-o", str(s), urls[s]] for s in missing]
    say(f"  {quant}: {m['about']}.")
    say(f"  Source: https://huggingface.co/{m['repo']}" + (f" (folder {m['folder']}/)" if m["folder"] else "") +
        (f" (branch {m['branch']})" if m.get("branch") else "") + "; the files' own license applies.")
    for repo in dict.fromkeys(r for r, _ in (m.get("sources") or {}).values()):
        names = [n for n, (r, _) in m["sources"].items() if r == repo]
        say(f"  And from https://huggingface.co/{repo}: " + ", ".join(names))
    token = hf_token() if m.get("gated") else None
    if m.get("gated"):
        say(f"  The repo is gated: accept its terms at https://huggingface.co/{m['repo']} with your account; the download "
            "sends your Hugging Face token (" + ("found" if token else "none found here") + ").")
    say(f"  The model is {m['download_gb']:.1f} GB in {len(shards)} file{'s' if len(shards) != 1 else ''}; "
        f"{len(missing)} still to download, about "
        f"{remaining:.0f} GB, into")
    say(f"    {d}   ({free:.0f} GB free there)")
    also = float(m.get("also_gb") or 0)   # (what the setup downloads after it, beside it: the space for both)
    if also:
        say(f"  Then {m.get('also_what', 'more files')}: {also:.0f} GB more.")
    linked = linked_downloads(m, d, missing)   # (a shard that is a link to another disk lands on that disk)
    here = remaining - sum(need for _, need in linked.values())
    for where, (gb_free, need) in linked.items():
        say(f"    {need:.0f} GB of it, linked from there, into {where}   ({gb_free:.0f} GB free)")
    if free < here + also + 3:
        fail(f"not enough free space in {d}: about {here + also + 3:.0f} GB are needed (the model" +
             (f", {m.get('also_what', 'more files')}" if also else "") + " + its pack)",
             f"free some space, or put the model on another drive: {ME} --setup --models-dir " +
             (r"D:\Mantissa-models" if WIN else "/path/on/nvme"))
    for where, (gb_free, need) in linked.items():
        if gb_free < need + 3:
            fail(f"not enough free space in {where}: about {need + 3:.0f} GB of the model are linked into it from {d}",
                 "free some space there, or link the files to another drive")
    if rotational(d):
        warn(f"{d} is on a spinning hard disk: the engine reads experts from these files while it answers - use an "
             "NVMe SSD (--models-dir)")
    say("  The exact commands (resumable: running them again continues an interrupted download):")
    bearer = '-H "Authorization: Bearer %HF_TOKEN%" ' if WIN else '-H "Authorization: Bearer $HF_TOKEN" '
    for c in cmds:   # (a gated repo's: the token as the shell expands it, never the token itself)
        line = shell_join(c)
        say("    " + ("curl " + bearer + line[5:] if m.get("gated") and c[0] == "curl" else line))
    if "files" in m:                                   # (--gguf-dir takes GGUF files only)
        say(f"  You can also run them yourself (or download the files any other way into that folder), then run {ME}")
        say("  again.")
    else:
        say("  You can also run them yourself (or download the files any other way into that folder, or pass")
        say(f"  --gguf-dir <folder with the files>), then run {ME} again.")
    say(f"  Files you downloaded with another program, under any names: {ME} --import-model <their folder> finds them")
    say("  by size and sha256 and moves them into place.")
    if not curl:
        warn("curl is not installed" + ("" if WIN else " (sudo apt-get install -y curl)") + ": if you say yes, the "
             "same URLs are downloaded with Python instead (also resumable)")
    if m.get("gated") and not token and missing:
        fail(f"{m['repo']} is gated and no Hugging Face token was found",
             f"accept its terms at https://huggingface.co/{m['repo']}, then set HF_TOKEN (a read token from "
             f"https://huggingface.co/settings/tokens) or run `hf auth login`, and run {ME} again")
    if not a.download_model and ask(f"  Download about {remaining:.0f} GB now with these commands? (y/n)",
                                    ["y", "n"], "n", False) != "y":
        say()
        say(f"Nothing was downloaded. When the files are in place, run {ME} again "
            f"({ME} --download-model downloads them without asking).")
        return False
    d.mkdir(parents=True, exist_ok=True)
    if curl:
        fetch_files(m, shards, missing, urls)
    for s in missing:
        if not curl:
            S.download(urls[s], s, headers={"Authorization": f"Bearer {token}"} if token else None)
        why = file_incomplete(m, s)
        if why:
            fail(f"{s.name} after the download: {why}", f"delete it and run {ME} --download-model again")
        want = m["sha256"].get(hf_name(m, s))
        if want and not sha256_checked(s, want):
            s.unlink(missing_ok=True)                  # complete by size but damaged: kept, it would pass as done
            fail(f"{s.name}: the sha256 does not match the published one (the file was removed)",
                 f"run {ME} --download-model again")
        ok(f"{s.name} downloaded")
    return True


# ------------------------------------------------------------------------------------------------ 6. the pack
def pack_source(pack: Path):
    """The first .gguf file a pack indexes (native_experts.txt's header names it), or None (no pack there)."""
    try:
        with open(pack / "native_experts.txt", encoding="utf-8") as f:
            m = re.search(r"absolute offsets in ([^,)]+)", f.readline())
    except OSError:
        return None
    return m.group(1) if m else None


PACK_SOURCES = "sources.json"                      # in a pack: its model files' sizes and times when it was built


def pack_stale(pack: Path, shards: list):
    """Why a pack no longer matches its model files, or None.  The pack holds where every tensor sits in them: a file
    that changed after the pack was built leaves those places wrong (#155: a pack built while a download manager was
    still filling files it had created at full size indexed regions with no data yet, and the engine answered garbage,
    fast).  A pack from before the record (PACK_SOURCES): a model file written after the pack's index counts."""
    rec = read_json(pack / PACK_SOURCES).get("files")
    if rec:
        old = {r.get("name"): r for r in rec}
        for s in shards:
            r, st = old.get(s.name) or {}, s.stat()
            if r.get("size") != st.st_size or r.get("mtime_ns") != st.st_mtime_ns:
                return f"{s.name} changed after the pack was built"
        return None
    try:
        built = (pack / "native_experts.txt").stat().st_mtime
    except OSError:
        return None
    late = [s.name for s in shards if s.stat().st_mtime > built + 60]
    return f"{late[0]} was written after the pack was built" if late else None


def stamp_pack(pack: Path, shards: list) -> None:
    """The model files' sizes and times into the pack (PACK_SOURCES), for pack_stale."""
    files = [{"name": s.name, "size": s.stat().st_size, "mtime_ns": s.stat().st_mtime_ns} for s in shards]
    try:
        (pack / PACK_SOURCES).write_text(json.dumps({"files": files}, indent=1), encoding="utf-8")
    except OSError:
        pass


def compile_vision(pc, meta, llama: Path, src: str) -> bool:
    """mantissa-vision: llama.cpp's mtmd at the pinned commit with what it needs changed (tools/vision/mtmd_patch.py,
    idempotent), for the same GPUs and toolkit as the engine."""
    cmake = pick_cmake()
    if cmake is None:
        return False
    run([sys.executable, str(ROOT / "tools" / "vision" / "mtmd_patch.py"), str(llama)])
    gen = re.search(r"^CMAKE_GENERATOR:INTERNAL=(.*)$", (VBUILD / "CMakeCache.txt").read_text(errors="replace"), re.M) \
        if (VBUILD / "CMakeCache.txt").exists() else None
    ninja = venv_tool("ninja") or shutil.which("ninja")
    conf = [cmake]
    if ninja and (gen is None or gen.group(1).strip() == "Ninja"):
        conf += ["-G", "Ninja", f"-DCMAKE_MAKE_PROGRAM={ninja}"]
    archs = meta.get("archs") or pc.get("archs") or []
    nvcc = meta.get("nvcc") or pc["nvcc"]
    conf += ["-S", str(ROOT / "tools" / "vision"), "-B", str(VBUILD), "-DCMAKE_BUILD_TYPE=Release",
             f"-DLLAMA_DIR={llama}", "-DSTRATA_VISION_CUDA=ON",
             "-DCMAKE_CUDA_ARCHITECTURES=" + ";".join(str(x) for x in archs),
             f"-DCMAKE_CUDA_COMPILER={nvcc}", *toolkit_root_defs(nvcc)]
    if S.ARM and S.arm_cpu_arch():
        conf.append(f"-DGGML_CPU_ARM_ARCH={S.arm_cpu_arch()}")
    if meta.get("host_compiler"):
        conf.append(f"-DCMAKE_CUDA_HOST_COMPILER={shutil.which(meta['host_compiler']) or meta['host_compiler']}")
    jobs = max(2, min((os.cpu_count() or 4) // 2, int(mem_gb()[0] // 4) or 2))
    say("  Compiling the vision encoder (llama.cpp's image library with ggml's CUDA kernels: 10-20 minutes, once) ...")
    if cmake_steps(conf, [cmake, "--build", str(VBUILD), "--target", "mantissa-vision", "-j", str(jobs)],
                   None, "build-mantissa-vision.bat", nvcc=nvcc):
        return False
    VSTAMP.write_text(json.dumps({"src": src, "archs": archs, "llama": str(llama), "backend": "cuda",
                                  "date": time.strftime("%Y-%m-%d %H:%M")}, indent=1), encoding="utf-8")
    return VEXE.exists()


# ------------------------------------------------------------------------------------------------ 8. config + start
def parse_env(items) -> dict:
    env = {}
    for it in items:
        k, sep, v = it.partition("=")
        if not sep or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", k):
            fail(f"--env takes KEY=VALUE, e.g. --env MANTISSA_EXPERT_RAM_GB=16, not {it!r}")
        env[N.read_as(k)] = v                          # (in memory under the name the code reads; MANTISSA_ on disk)
    return env


def write_run_script(cfg_path: Path, port: int) -> Path:
    """run-<config>.sh (.bat): this config's start through mantissa.py - on its screen in a terminal (its loading and
    dashboard), else (--plain, or no terminal: a service) the server's text as it prints."""
    cmd = [sys.executable, str(HERE / "mantissa.py"), "--config", str(cfg_path), "--port", str(port)]
    if WIN:
        script = ROOT / f"run-{cfg_path.stem}.bat"
        script.write_text(f'@echo off\r\nrem starts the Mantissa dashboard and API (written by mantissa.py; {ME} does '
                          f'the same)\r\ncd /d "{ROOT}" || exit /b 1\r\n{cmdline(cmd)} %*\r\n', encoding="utf-8")
        return script
    script = ROOT / f"run-{cfg_path.stem}.sh"
    script.write_text("#!/bin/sh\n# starts the Mantissa dashboard and API (written by mantissa.py; ./mantissa.sh does the "
                      "same)\ncd " + shlex.quote(str(ROOT)) + " || exit 1\nexec " + shlex.join(cmd) + ' "$@"\n',
                      encoding="utf-8")
    script.chmod(0o755)
    return script


def keep_args(old: list, new: list, flags: tuple) -> list:
    """The engine arguments `flags` as the old config had them (edited by hand, or written by an earlier setup):
    their values replace the new ones, or are added.  `new` is changed in place; what was kept is returned."""
    kept = []
    for flag in flags:
        if flag not in old[:-1]:
            continue
        v = old[old.index(flag) + 1]
        if flag in new[:-1]:
            if new[new.index(flag) + 1] == v:
                continue
            new[new.index(flag) + 1] = v
        else:
            new += [flag, v]
        kept.append(f"{flag} {v}")
    return kept


def speed_calibration(cfg_path: Path, why: str = "") -> bool:
    """The speed calibration: the MTP drafter or none, measured on this PC (qwen_draft_calibration)."""
    return bool(qwen_draft_calibration(cfg_path) is not None)


def drafting_choice(a, drafter: str, minutes: str) -> str:
    """How a setup settles its drafter: "measure" (the speed calibration), or the user's own choice without
    measuring - "on" (draft with it) or "off".  --drafting, or --no-speed-calibration (= on), else asked; --yes
    measures."""
    if getattr(a, "drafting", None):
        return a.drafting
    if getattr(a, "no_speed_calibration", False):
        return "on"
    say()
    say(f"  {drafter}: Mantissa can measure on this PC whether drafting makes answers faster ({minutes} minutes, the")
    say("  model loaded twice), or you choose now and skip the measuring.")
    r = ask("  m = measure, y = draft with it, n = no drafting (m/y/n)", ["m", "y", "n"], "m", a.yes)
    return {"m": "measure", "y": "on", "n": "off"}[r]


def keep_drafting(cfg_path: Path, on: bool) -> None:
    """The user's choice instead of the speed calibration: the config drafts with its MTP drafter (on) or not, and
    installer.mtp_calibration records the choice - so a start does not measure by itself (--calibrate measures any
    time)."""
    cfg = read_json(cfg_path)
    args = cfg.get("args") or []
    if "--mtp-max-t" in args[:-1]:
        i = args.index("--mtp-max-t")
        del args[i:i + 2]
    if "--mtp" not in args[:-1]:   # (the server needs the drafter loaded either way)
        args += ["--mtp", str(Path(args[args.index("--pack") + 1]) / "mtp")]
    if not on:
        args += ["--mtp-max-t", "1"]
    cfg.setdefault("installer", {})["mtp_calibration"] = {"date": time.strftime("%Y-%m-%d %H:%M"),
                                                           "skipped": "chosen", "kept": "mtp" if on else "none"}
    cfg_path.write_text(json.dumps(N.env_out(cfg), indent=1), encoding="utf-8")
    ok(f"speed calibration skipped: {'drafts with the MTP drafter' if on else 'decodes without drafting'}, as chosen")


def server_command(cfg_path: Path, a) -> tuple:
    """The dashboard's server for an installed config: (its command, its environment, what the setup's screen shows of
    it).  The engine is compiled again first when its source changed (an update)."""
    cfg = read_json(cfg_path)
    try:
        old_env = any(str(k).startswith(N.OLD) for k in
                      json.loads(cfg_path.read_text(encoding="utf-8-sig")).get("env") or {})
    except (OSError, ValueError, AttributeError):
        old_env = False
    if old_env:
        cfg_path.write_text(json.dumps(N.env_out(cfg), indent=1), encoding="utf-8")
    args = cfg.get("args") or []
    pack = Path(args[args.index("--pack") + 1]) if "--pack" in args[:-1] else None
    for p, what in ((Path(cfg.get("exe", "")), "the engine"), (pack, "the pack"),
                    (Path(cfg.get("tokenizer", "")) / "vocab.json", "the tokenizer")):
        if p is None or not p.exists():
            fail(f"{cfg_path.name}: {what} is missing ({p})", f"run {ME} --setup to repair it")
    # a model file changed after its pack was built (pack_stale, #155): the pack's places in it are wrong
    src = pack_source(pack)
    if src is not None and all(s.exists() for s in shard_set(pack.parent / src)):
        why = pack_stale(pack, shard_set(pack.parent / src))
        if why is not None:
            fail(f"{cfg_path.name}: {why}, so its index of where the tensors sit is wrong",
                 f"run {ME} --setup --repack to build it again (a few minutes)")
        if not (pack / PACK_SOURCES).exists():
            stamp_pack(pack, shard_set(pack.parent / src))
    cfg_path.touch()                                   # the most recently used model
    refresh_engine(cfg)
    port = a.port or cfg.get("port") or 8080
    host = a.host or cfg.get("host") or "127.0.0.1"
    key = a.api_key or cfg.get("api_key")
    cmd = [sys.executable, str(ROOT / "serve" / "server.py"), "--engine", "mantissa", "--config", str(cfg_path),
           "--port", str(port)]
    if a.host:
        cmd += ["--host", a.host]
    if a.api_key:
        cmd += ["--api-key", a.api_key]
    if a.gpus or a.gpu is not None:                    # this start only, on these cards
        cmd += ["--gpu", str(a.gpus or a.gpu)]
    if WIN or sys.platform == "darwin" or os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"):
        cmd.append("--open")                           # a desktop: the browser opens when the model is ready
    here = "127.0.0.1" if host in ("0.0.0.0", "::", "") else host
    ctx = args[args.index("--max-context") + 1] if "--max-context" in args[:-1] else None
    gpus = str(a.gpus or a.gpu if a.gpus or a.gpu is not None else cfg.get("gpu", 0)).strip("[]").split(",")
    info = {"model": cfg.get("model_name", QWEN4_MODEL_NAME), "quant": (cfg.get("installer") or {}).get("quant"),
            "label": Q.config_label(cfg),                # (what the screen's card shows)
            "context": ctx, "dashboard": f"http://{here}:{port}/", "api": f"http://{here}:{port}/v1",
            "log": cfg.get("log"), "key": (key or "").split(",")[0],      # (its dashboard reads /metrics with it)
            "gpus": [int(g) for g in gpus if g.strip().isdigit()]}         # (its load: one part each, in this order)
    env = dict(os.environ, MANTISSA_RESTART_ON_UPDATE="1")  # (the dashboard may update the install)
    if S.UI is not None:                               # (the setup's screen shows the same in its card, and reads
        env["PYTHONUNBUFFERED"] = "1"                  # the server's output from a pipe)
        info["vram"] = {g["index"]: g["vram_gb"] for g in S.gpus()}   # (its load: a GPU not started yet, by its VRAM)
        return cmd, env, info
    say()
    say("  " + "-" * 100)
    say(f"  Starting {info['label'] or cfg.get('model_name', QWEN4_MODEL_NAME)} ({cfg_path.name}).")
    say(f"  Dashboard:        http://{here}:{port}/")
    say(f"  API (OpenAI):     http://{here}:{port}/v1        (any model name; the API key: "
        + ("the one you set)" if key else "any)"))
    say(f"  API (Anthropic):  http://{here}:{port}/v1/messages")
    if host not in ("127.0.0.1", "localhost", "::1"):
        say("  Other devices:    the server prints this machine's addresses when it is ready" +
            ("" if key else " - WARNING: no API key, anyone on your network can use it (--api-key KEY)"))
    say("  Loading takes a few minutes: the engine places the most-used experts in VRAM, the next ones in RAM as far")
    say("  as the free RAM goes (MANTISSA_EXPERT_RAM_GB caps it) and reads the rest from the SSD when they are routed.")
    say("  Ctrl+C (or closing this terminal) stops it. Engine log: " + str(cfg.get("log", "")))
    say("  " + "-" * 100)
    return cmd, env, info


def start(cfg_path: Path, a) -> int:
    """Mantissa's server for an installed config: on a screen of its own in a terminal (tools/setup_tui.py: its
    dashboard - the Monitor's numbers from the engine - and its log), else in the terminal as it prints."""
    if setup_screen(a, asks=False):
        import setup_tui
        rc = setup_tui.run(lambda: serve_on_screen(cfg_path, a), mantissa_version(), None, ME, steps=False)
        return after_server(rc, a)
    cmd, env, _ = server_command(cfg_path, a)
    return after_server(run_server(cmd, env=env), a)


STOP_WAIT_S = 150   # a stop's longest wait for the server: its request in progress (40 s) and the engine's QUIT (50 s)


def run_server(cmd, env=None, wait_s: float = STOP_WAIT_S) -> int:
    """Mantissa's server in this terminal until it ends: its exit code.  It ends with this process, however this one
    ends: its stdin is a pipe from here (--parent-pipe), so when this process ends - Ctrl+C, SIGTERM or SIGHUP (a
    service manager, `kill`, the terminal closed: KeyboardInterrupt here, stop_signals), a crash, even SIGKILL - the
    pipe closes and the server stops as on Ctrl+C: the request in progress answers, the engine gets QUIT and keeps its
    conversation.  On Windows a job object also ends the server and everything it started at once when this process
    ends without the time for that (setup.end_with_me: the console closed, taskkill /F).  A stop here closes the pipe
    and waits for the server (up to `wait_s` seconds, then it is ended)."""
    p = subprocess.Popen(list(cmd) + ["--parent-pipe"], env=env, stdin=subprocess.PIPE)
    S.end_with_me(p)
    deadline = None
    while True:
        try:
            return p.wait(timeout=0.5)
        except subprocess.TimeoutExpired:
            if deadline is not None and time.monotonic() > deadline:
                say(f"  (the server did not end within {wait_s:.0f} s of the stop: ended)")
                p.kill()
                return p.wait()
        except KeyboardInterrupt:                      # (the server gets Ctrl+C itself; a signal here: the pipe says it)
            if deadline is None:
                deadline = time.monotonic() + wait_s
                try:
                    p.stdin.close()
                except OSError:
                    pass


def stop_signals() -> None:
    """SIGTERM and SIGHUP (and Windows' SIGBREAK: Ctrl+Break, the console closed) stop mantissa.py as Ctrl+C does - a
    KeyboardInterrupt - so a service manager, `kill <pid>` or a closed terminal stop the setup, or the server it runs
    (run_server), the same way.  A signal that is ignored (nohup) stays ignored."""
    import signal

    def stop(signum, frame):
        raise KeyboardInterrupt
    for name in ("SIGTERM", "SIGHUP", "SIGBREAK"):
        sig = getattr(signal, name, None)
        try:
            if sig is not None and signal.getsignal(sig) is not signal.SIG_IGN:
                signal.signal(sig, stop)
        except (OSError, RuntimeError, ValueError):     # (not the main thread: an embedding caller)
            pass


def serve_on_screen(cfg_path: Path, a) -> int:
    """Mantissa's server on the setup's screen (setup.UI): its exit code; one it did not choose stops there, with the
    last line its engine logged in this start (mostly the reason: "strata generate: pack: out of memory")."""
    S.model_named(QWEN_SHOWN)
    cmd, env, info = server_command(cfg_path, a)
    log = Path(info["log"]) if info.get("log") else None
    seen = log.stat().st_size if log is not None and log.is_file() else 0
    rc = S.UI.serve(cmd, env, info)
    if rc not in (0, UPDATE_EXIT, RESTART_EXIT):
        last = last_line(log, seen)
        fail(f"Mantissa stopped: its server ended with exit code {rc}",
             (f"its engine's last line: {last} (the whole log: {log})" if last else "the reason is in its output")
             + f"; {ME} starts it again")
    return rc


def last_line(path: Path | None, since: int) -> str:
    """The last line written to `path` after byte `since` ("": none, or no such file)."""
    try:
        with open(path, "rb") as f:
            f.seek(max(since, f.seek(0, os.SEEK_END) - 8192))
            lines = [s.strip() for s in f.read().decode(errors="replace").splitlines() if s.strip()]
    except (OSError, TypeError):
        return ""
    return lines[-1][:200] if lines else ""


def after_server(rc: int, a) -> int:
    """The server ended: its exit code - or About > Updates moved this folder to a new release, and the new version
    starts: its mantissa.py compiles what changed in the engine and loads the same model (the most recently used, so no
    question)."""
    if rc not in (UPDATE_EXIT, RESTART_EXIT):
        return rc
    again = [sys.executable, str(HERE / "mantissa.py"), "--yes"]
    # (a new port from the dashboard: not this start's --port - the config's, which it saved, applies)
    port = None if rc == RESTART_EXIT else a.port
    config = getattr(a, "config", None)
    # the Models page: another model to start (a switch), or this one with its new engine settings - the server's
    # note says which config, on the port it listened on (so the page finds it again)
    note = read_json(ROOT / SWITCH_FILE) if rc == RESTART_EXIT else {}
    try:
        (ROOT / SWITCH_FILE).unlink()
    except OSError:
        pass
    why = None
    if note.get("config") and Path(note["config"]).is_file() and time.time() - float(note.get("time") or 0) < 600:
        config, why = Path(note["config"]), note.get("why")
        port = note.get("port") or port
    for flag, v in (("--port", port), ("--host", a.host), ("--api-key", a.api_key),
                    ("--gpu", a.gpu), ("--gpus", a.gpus), ("--config", config)):
        if v is not None:
            again += [flag, str(v)]
    say()
    say("  Updated from the dashboard: starting the new version ..." if rc != RESTART_EXIT else
        f"  Switching to {config.name} from the dashboard ..." if why == "switch" else
        f"  {config.name}'s engine settings changed from the dashboard: starting Mantissa again with them ..."
        if why == "settings" else "  The port changed from the dashboard: starting Mantissa again on it ...")
    sys.stdout.flush()
    if WIN:
        return subprocess.call(again)
    os.execv(sys.executable, again)
    return 0


# ------------------------------------------------------------------------------------------------ the report
# the engine log's lines that tell where the time goes: how the model was split across VRAM / RAM / the SSD, the
# prompt path's chunks, stalls, and errors
REPORT_LINES = re.compile(r"mantissa (?:serve|generate): (?:layer split|prompt chunk|the prompt path|stall report|gpu)|"
                          r"ERR|error|failed|out of memory|"
                          # the Monitor's GPU readings: a reading that failed, a reader that stopped and why
                          r"^\[mantissa\] (?:a GPU reading failed|the GPU readings)",
                          re.I)


def speed_lines(text) -> list:
    """The log lines REPORT_LINES picks."""
    return [x.strip() for x in text if REPORT_LINES.search(x.strip())]


def gpu_readings_report() -> str:
    """--report: what the dashboard's Monitor reads on each NVIDIA GPU (serve/telemetry.py's NVML reader, a process of
    its own): each card's readings given or not, any that failed with its error - never an error of the report's own."""
    try:
        from serve import telemetry as TM
        return TM.readings_report()
    except Exception as e:  # noqa: BLE001 - the report goes on without this part
        return f"not read ({type(e).__name__}: {e})"


def report(version: str, cfg_path: Path | None = None) -> int:
    """--report: mantissa-report.txt in the Mantissa folder - this PC, the installed setup and the engine log's speed lines,
    for a bug or speed report.  Nothing is sent anywhere; the home folder is written as ~ and API keys are left out."""
    home = str(Path.home())
    lines = []
    have = [cfg_path] if cfg_path is not None else configs()
    stamp = read_json(STAMP)

    def add(title, text=""):
        lines.append(f"## {title}")
        lines.extend(str(text).rstrip().replace(home, "~").splitlines() or ["(nothing)"])
        lines.append("")

    git = S.out(["git", "-C", str(ROOT), "log", "-1", "--format=%h %cd", "--date=short"]).strip()
    add("Mantissa", f"version {version}, commit {git or '?'}, Python {sys.version.split()[0]}, "
                f"{sys.platform}{' (WSL)' if S.is_wsl() else ''}")
    import platform
    add("System", f"{platform.platform()}")
    add("GPUs", S.out(["nvidia-smi", "--query-gpu=index,name,memory.total,memory.used,driver_version,"
                                     "pcie.link.gen.max,pcie.link.width.current,pcie.link.width.max,power.limit,"
                                     "temperature.gpu", "--format=csv"]) or "nvidia-smi did not answer")
    add("GPU readings (the Monitor's NVML reader, read now)", gpu_readings_report())
    cpu, avx2, avx512 = S.cpu_info()
    total, avail = mem_gb()
    pf = S.page_file_gb()
    add("CPU and RAM", f"{cpu}, {os.cpu_count()} threads, {'AVX-512' if avx512 else 'AVX2' if avx2 else 'no AVX2'}\n"
                       f"RAM {total:.1f} GB, {avail:.1f} GB available now" +
                       (f", page file {pf:.0f} GB" if pf is not None else ""))
    if WIN:
        disks = S.out(["powershell", "-NoProfile", "-Command", "Get-PhysicalDisk | Format-Table -AutoSize "
                                                              "FriendlyName,MediaType,BusType,Size | Out-String -Width 200"])
    else:
        disks = S.out(["lsblk", "-d", "-o", "NAME,MODEL,ROTA,TRAN,SIZE"])
    add("Disks", disks)
    keys = ("archs", "nvcc", "host_compiler", "date")
    add("Engine build", json.dumps({k: stamp.get(k) for k in keys})
        if stamp else "not compiled yet")
    if not have:
        add("Setup", f"no mantissa-*.json yet: {ME} has not finished a setup here")
    for c in have:
        cfg = read_json(c)
        args = cfg.get("args") or []
        pack = Path(args[args.index("--pack") + 1]) if "--pack" in args[:-1] else None
        ctx = args[args.index("--max-context") + 1] if "--max-context" in args[:-1] else "?"
        d = pack.parent if pack else None
        images = "on" if cfg.get("vision") else "off"
        where = ""
        if d is not None and d.exists():
            gb = sum(p.stat().st_size for p in d.glob("*.gguf")) / 1e9
            where = (f"\nmodel folder {d}: {gb:.1f} GB of GGUF, {shutil.disk_usage(d).free / 1e9:.0f} GB free, "
                     f"{'a spinning hard disk' if rotational(d) else 'not a hard disk'}")
        add(f"Setup {c.name}", f"model {Q.config_label(cfg) or '?'} ({Q.config_key(cfg) or '?'}), context {ctx}, "
                               f"GPUs {cfg.get('gpu')}, images {images}, "
                               f"settings {json.dumps(cfg.get('env') or {})}" + where)
        log = Path(cfg.get("log") or c.with_suffix(".log"))
        if log.exists():
            text = log.read_text(encoding="utf-8", errors="replace").splitlines()
            picked = speed_lines(text)
            add(f"Engine log {log.name}: the speed and memory lines (last 80 of {len(picked)})", "\n".join(picked[-80:]))
            add(f"Engine log {log.name}: the last 25 lines", "\n".join(text[-25:]))
        else:
            add(f"Engine log {log.name}", "not written yet (start Mantissa once and ask it something)")
    bench_txt = ROOT / "mantissa-bench.txt"
    if bench_txt.exists():
        add("Benchmark (mantissa-bench.txt, from --bench)", bench_txt.read_text(encoding="utf-8", errors="replace"))
    out = ROOT / "mantissa-report.txt"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    say()
    ok(f"written: {out}")
    say("  Attach this file to your report (GitHub issue, X, or wherever you are asking). It has this PC's hardware,")
    say("  your Mantissa setup and the engine's speed lines - no API key, and your home folder is shown as ~.")
    say("  Best: run it right after a slow answer, so the log has that answer's numbers.")
    return 0


# ------------------------------------------------------------------------------------------------ the benchmark
# the same three questions on every machine (greedy, thinking off), after one warm-up answer, so speeds compare
BENCH_TOPICS = [
    "Write a Python function that parses a CSV file into a list of dictionaries, with type hints and a docstring.",
    "Explain how photosynthesis works, step by step, for a high-school student.",
    "Write a complete HTML page with a canvas that draws a bouncing ball animation in JavaScript.",
]


BENCH_MIN_ANSWER = 64   # an answer shorter than this (the model stopped early) is listed, not in the decode mean (#549)


def bench_chat(family: str, tokenizer_dir: Path):
    """--bench's prompt for a question in Qwen's chat format, the think block closed: the answer itself."""
    return "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n".format


def bench_gen_line(n_new: int, ids, multi: bool) -> str:
    """The GEN line --bench sends: an engine that runs several conversations (READY ... multi=<n>, a --parallel config)
    takes a request only with its id (#420, #509: 'GEN needs rid=<id>')."""
    return f"GEN {n_new} temperature=0{' rid=0' if multi else ''} " + ",".join(map(str, ids)) + "\n"


def bench_reply(line: str, multi: bool):
    """A DONE / ERR line's fields as a one-conversation engine writes them (several conversations: DONE <rid> ...,
    the id dropped); None for another request's line or one that is neither."""
    f = line.split()
    if not f or f[0] not in ("DONE", "ERR"):
        return None
    if multi and len(f) > 1 and f[1].isdigit():
        if f[1] != "0":
            return None
        f = f[:1] + f[2:]
    return f


def bench_decode_mean(results) -> tuple[float, int]:
    """The decode mean of --bench's answers and how many it covers: the answers of BENCH_MIN_ANSWER tokens or more (a
    short one - an answer the model ended early - says little about the speed, #549); all of them when none is."""
    dec = [r for r in results if r[0] == "decode"]
    full = [r for r in dec if r[3] >= BENCH_MIN_ANSWER] or dec
    return (sum(r[2] for r in full) / len(full) if full else 0.0), len(full)


def bench(cfg_path: Path, version: str) -> int:
    """--bench: a standard speed test of the installed model on this PC - decode (writing an answer) on three
    questions and prefill (reading a prompt) at 2k and 8k tokens of this folder's docs - through the engine alone, the
    way the dashboard starts it.  Writes mantissa-bench.txt (--report includes it).  A few minutes."""
    import urllib.request
    cfg = read_json(cfg_path)
    port = cfg.get("port") or 8080
    try:
        urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2)
        fail(f"the server is running (port {port}): the benchmark needs the GPU memory it holds",
             "stop it (Ctrl+C in its window), then run --bench again")
    except OSError:
        pass
    sys.path.insert(0, str(ROOT))
    import serve.server as SV                      # the server's own engine command and environment
    import strata_tokenizer as ST
    args = cfg.get("args") or []
    pack = Path(args[args.index("--pack") + 1]) if "--pack" in args[:-1] else None
    tp = Path(cfg.get("tokenizer") or (pack / "tokenizer" if pack else ""))
    if not (tp / "vocab.json").exists():
        fail(f"{cfg_path.name}: the tokenizer is missing ({tp})", f"run {ME} --setup to repair it")
    tok = ST.Tokenizer.from_dir(tp)
    ctx = int(args[args.index("--max-context") + 1]) if "--max-context" in args[:-1] else 32768
    text = "\n\n".join(p.read_text(encoding="utf-8", errors="replace")
                       for p in [ROOT / "README.md"] + sorted((ROOT / "docs").glob("*.md")) if p.exists())
    doc = tok.encode(text)
    lens = [n for n in (2048, 8192) if n + 64 <= ctx and n <= len(doc)]
    log_path = ROOT / "mantissa-bench.log"
    step(1, f"benchmark: {cfg_path.name} (loading the model first - a minute or a few)")
    t0 = time.time()
    with open(log_path, "w", encoding="utf-8") as log:
        p = subprocess.Popen([cfg["exe"], "--serve"] + SV.engine_args(cfg), stdin=subprocess.PIPE,
                             stdout=subprocess.PIPE, stderr=log, text=True, env=SV.child_env(cfg),
                             cwd=cfg.get("cwd") or str(ROOT), bufsize=1)

        multi = False   # (READY ... multi=<n>: a --parallel config's engine - its requests carry an id)

        def gen(ids, n_new):
            p.stdin.write(bench_gen_line(n_new, ids, multi))
            p.stdin.flush()
            while True:
                line = p.stdout.readline()
                if not line:
                    fail("the engine stopped during the benchmark", f"its log: {log_path}")
                f = bench_reply(line, multi)
                if f is not None:
                    return f

        while True:
            line = p.stdout.readline()
            if not line:
                fail("the engine stopped while loading", f"its log: {log_path}")
            if line.startswith("READY"):
                multi = any(w.startswith("multi=") for w in line.split())
                break
        ok(f"loaded in {time.time() - t0:.0f} s")
        fmt = bench_chat(config_family(cfg), tp)   # (the model's own chat format, thinking off - #416)
        chat = lambda q: tok.encode(fmt(q), parse_special=True)   # noqa: E731
        gen(chat("Say hello in five languages."), 64)          # warm-up: the first answer after a start is slower
        results = []
        for q in BENCH_TOPICS:
            f = gen(chat(q), 256)
            if f[0] == "DONE" and float(f[4]) > 0:
                results.append(("decode", q, int(f[1]) / float(f[4]) * 1000.0, int(f[1])))
                say(f"  decode  {results[-1][2]:6.1f} tokens/s   {q[:60]} ({f[1]} tokens)")
            elif f[0] == "ERR":
                warn("the engine refused a benchmark request: " + " ".join(f[1:]))
        if lens:                                            # warm-up: the first prompt after a start is slower
            gen(doc[-lens[0]:], 1)                          # (cold caches, issue #8); its opening is not reused below
        for i, n in enumerate(lens):
            f = gen(doc[i * 997:i * 997 + n], 1)            # different openings: nothing reused between them
            if f[0] == "DONE" and float(f[3]) > 0:
                results.append(("prefill", f"{n} tokens", n / float(f[3]) * 1000.0))
                say(f"  prefill {results[-1][2]:6.0f} tokens/s   a {n}-token prompt")
        p.stdin.write("QUIT\n")
        p.stdin.flush()
        try:
            p.wait(timeout=120)
        except subprocess.TimeoutExpired:
            p.kill()
    stats = speed_lines(log_path.read_text(encoding="utf-8", errors="replace").splitlines())
    mean, n_mean = bench_decode_mean(results)
    gpus = ", ".join(f"{g['name']} {g['vram_gb']:.0f} GB" for g in S.gpus()) or "?"
    total, _ = mem_gb()
    lines = [f"v{version} benchmark, {time.strftime('%Y-%m-%d %H:%M')}",
             f"GPUs: {gpus}; RAM {total:.0f} GB; CPU {S.cpu_info()[0]}",
             f"setup: {cfg_path.name}, context {ctx}, GPUs {cfg.get('gpu')}",
             f"decode (writing the answer): mean {mean:.1f} tokens/s over {n_mean} answers of up to 256 tokens "
             f"(greedy, thinking off)"]
    lines += [f"  {r[2]:6.1f} tokens/s  {r[1]}" + (f" ({r[3]} tokens: not in the mean)" if r[3] < BENCH_MIN_ANSWER and
                                                    n_mean < sum(x[0] == "decode" for x in results) else "")
              for r in results if r[0] == "decode"]
    lines += [f"prefill (reading the prompt): {r[2]:.0f} tokens/s, {r[1]}" for r in results if r[0] == "prefill"]
    lines += ["", "engine lines:"] + [x.replace(str(Path.home()), "~") for x in stats[-40:]]
    out = ROOT / "mantissa-bench.txt"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    say()
    for x in lines[:4 + len(results)]:
        say("  " + x)
    ok(f"written: {out} - attach it (with {ME} --report) to a speed report")
    return 0


# ------------------------------------------------------------------------------------------------ the setup
TUI_WHEELS = ROOT / "third_party" / "wheels"       # the setup's screen: Textual (MIT) and what it needs, pure Python


def setup_screen(a, asks: bool = True) -> bool:
    """Whether the setup - or Mantissa, `asks` False: nothing to answer - runs on a screen of its own (tools/setup_tui.py):
    in a terminal, not with --plain (nor a setup with --yes: nobody there to answer).  Its library comes with Mantissa
    (TUI_WHEELS) and goes into .venv from there the first time: nothing is downloaded.  False: plain text, as before."""
    if getattr(a, "plain", False) or (asks and getattr(a, "yes", False)) or os.environ.get("TERM") == "dumb" or \
            not (sys.stdin.isatty() and sys.stdout.isatty()):
        return False
    wheel = max(TUI_WHEELS.glob("textual-*.whl"), default=None)
    if wheel is None:
        return False
    want = wheel.name.split("-")[1]
    from importlib import invalidate_caches, metadata
    try:
        if metadata.version("textual") == want:
            return True
    except metadata.PackageNotFoundError:
        pass
    if sys.prefix == sys.base_prefix:                  # not Mantissa's .venv: nothing goes into a system Python
        return False
    say("  Preparing the setup's screen (Textual, from third_party/wheels: nothing is downloaded) ...")
    r = subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "--disable-pip-version-check", "--no-index",
                        "--find-links", str(TUI_WHEELS), f"textual=={want}"], capture_output=True, text=True)
    if r.returncode != 0:
        why = (r.stderr or r.stdout).strip().splitlines()
        warn("the setup's screen could not be installed, so the setup runs in plain text" +
             (f" ({why[-1]})" if why else ""))
        return False
    invalidate_caches()
    return True


def set_up(a, prev: dict) -> Path | None:
    """Steps 1-8, then the drafter measured: the config written, or None when the model was not downloaded.  `prev`:
    the config of the setup before (its answers are the defaults)."""
    S.model_named(QWEN_SHOWN)
    if prev and config_family(prev) != "qwen":
        prev = next((c for c in map(read_json, configs()) if config_family(c) == "qwen"), {})
    return set_up_qwen(a, prev)


# ------------------------------------------------------------------------------------------------ Qwen4-35B-A3B
def qwen_entry(quant: str = QWEN4) -> dict:
    """Qwen4-35B-A3B's download (unsloth's GGUF: tools/qwen/download_qwen4_35b.json) as offer_download's form."""
    _, path, _ = QWEN_UNSLOTH[quant]
    man = read_json(path)
    if not man.get("files") or not man.get("revision") or not man.get("ngram"):
        fail(f"{path} is missing or damaged", f"restore it (git checkout tools/qwen/{path.name})")
    src = man.get("sources") or {}
    return {"about": f"{man.get('model', 'Qwen4-35B-A3B')} in unsloth's {man.get('quant', 'UD-Q4_K_S')} GGUF "
                     f"({man.get('about', '')}); {man.get('license', 'Apache License 2.0')}",
            "format": "qwen-gguf", "repo": man["repo"], "revision": man["revision"],
            "folder": man.get("folder", ""),
            "files": {k: v[0] for k, v in man["files"].items()},
            "sha256": {k: v[1] for k, v in man["files"].items()},
            "sources": {k: (v["repo"], v["revision"]) for k, v in src.items()},
            "source_folders": {k: v.get("folder", "") for k, v in src.items()},
            "ngram": man["ngram"], "mtp": man.get("mtp"),
            "download_gb": sum(v[0] for v in man["files"].values()) / 1e9,
            "ngram_gb": man["files"][man["ngram"]][0] / 1e9,
            "memory_gb": float(man.get("memory_gb") or 47),
            "experts_gib": float(man.get("experts_gib") or 0) or None,
            "contexts": man.get("contexts"), "vision": man.get("vision")}


def qwen_kv_gb(ctx: int, quant: str = QWEN4, kv: str = QWEN_KV) -> float:
    """GB of VRAM the context's KV cache takes, INT8 or 4-bit (the GatedDeltaNet layers' state is fixed: ~0.1 GB)."""
    return ctx * (QWEN4_KV_Q4_BYTES if kv == "q4_0" else QWEN4_KV_BYTES) / 2**30


def qwen4_kv_resident(ctx: int, vram: float) -> int | None:
    """Qwen4-35B-A3B: the KV cells a sparse-attention layer keeps in VRAM (--kv-resident; the rest streamed from pinned
    RAM) - the most whose cache takes at most QWEN4_KV_VRAM of the VRAM, in steps of 4096 (8 GB: 20480, measured: 64K
    at 16K's decode rate), or None when the whole context fits that."""
    cells = int(QWEN4_KV_VRAM * vram * 2**30 / QWEN4_KV_BYTES) // 4096 * 4096
    return max(cells, 4096) if ctx > cells else None


def qwen4_kv(ctx: int, vram: float) -> tuple[str, int | None]:
    """Qwen4-35B-A3B's KV cache (--kv, --kv-resident): INT8 all in VRAM when it fits QWEN4_KV_VRAM; past that 4-bit
    all in VRAM while that fits QWEN4_KV_Q4_VRAM (8 GB: up to 128K - no pinned RAM copy, so the 18 GiB of experts keep
    their RAM); past that too INT8 with qwen4_kv_resident's cells in VRAM and the rest streamed from pinned RAM."""
    resident = qwen4_kv_resident(ctx, vram)
    if resident is None:
        return QWEN_KV, None
    if ctx * QWEN4_KV_Q4_BYTES <= QWEN4_KV_Q4_VRAM * vram * 2**30:
        return "q4_0", None
    return QWEN_KV, resident


def qwen_dir(a, models: Path, prev: dict, quant: str = QWEN4) -> Path:
    """The model's folder: --model-dir, else the folder of the setup before (its pack is inside it), else
    <models folder>/Qwen4-35B-A3B-UD-Q4_K_S."""
    if a.model_dir:
        return Path(a.model_dir).expanduser().resolve()
    args = prev.get("args") or []
    if "--native" in args[:-1] and ((prev.get("installer") or {}).get("qwen_quant") or QWEN4) == quant:
        d = Path(args[args.index("--native") + 1]).parent
        if d.is_dir():
            return d
    return models / QWEN_UNSLOTH[quant][0]


def link_published(dst: Path, size: int, sha: str, places: list) -> Path | None:
    """dst missing, the same published file (its size, then its sha256 - never assumed) whole in one of `places`:
    hard-linked from it (one copy on the disk, no second download), with its sha256 record.  The source linked, or None
    (none there, or on another drive: the download fetches it)."""
    if dst.exists():
        return None
    for src in dict.fromkeys(Path(p) for p in places):
        try:
            if src.resolve() == dst.resolve() or not src.is_file() or src.stat().st_size != size:
                continue
            if not sha256_checked(src, sha):
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            os.link(src, dst)
        except OSError:
            continue
        seen = read_json(src.parent / VERIFIED).get(src.name)
        if seen:   # (a hard link: the same size and time - its check still holds)
            book = read_json(dst.parent / VERIFIED)
            book[dst.name] = seen
            try:
                (dst.parent / VERIFIED).write_text(json.dumps(book, indent=1), encoding="utf-8")
            except OSError:
                pass
        ok(f"{dst.name}: linked from {src.parent} (the same file, one copy)")
        return src
    return None


def qwen_places(models: Path, rel: str) -> list:
    """Where another Qwen setup keeps the file `rel` (relative to its model folder): the default folder in the models
    folder and the folders of the Qwen configs here."""
    dirs = [models / v[0] for v in QWEN_UNSLOTH.values()]
    for c in configs():
        cfg = read_json(c)
        if config_family(cfg) == "qwen" and (cfg.get("installer") or {}).get("model_dir"):
            dirs.append(Path(cfg["installer"]["model_dir"]))
    return [x / rel for x in dirs]


def find_on_pc(a, wanted: list) -> None:
    """The model's files not in place yet that this PC already has - another app's download (Hugging Face's cache,
    LM Studio, Unsloth Studio), a copy in Downloads or any other folder: looked for as Lumo looks for them
    (mantissa_import.search: those apps' folders, then every drive by the file's name or its exact size, Windows' and
    programs' folders left out, at most 5 minutes), checked (the published size, then the sha256) and used where they
    are - hard-linked into place (the same drive: one copy on the disk), else linked to, else copied after a yes.
    wanted: [(the file's place, its download's form m)].  A file of the same name that is another version is said, and
    not used (the download fetches the published one).  --no-search: none of it."""
    need = [(f, m) for f, m in wanted if file_incomplete(m, f)]
    if getattr(a, "no_search", False) or not need:
        return
    forms = {}
    for f, m in need:
        hub = hf_name(m, f)
        repo, _ = (m.get("sources") or {}).get(hub) or (m.get("repo"), m.get("revision"))
        folder = ((m.get("source_folders") or {}).get(hub, m.get("folder", "")) if hub in (m.get("sources") or {})
                  else m.get("folder", ""))
        names = [f.name, hub] + (qwen_same_file(m["sha256"][f.name], f.name) if m.get("format") == "qwen-gguf" else [])
        forms[str(f)] = {"key": str(f), "names": list(dict.fromkeys(names)), "size": m["files"][hub],
                         "repo": repo, "folder": folder, "sha": m["sha256"][f.name], "dest": f,
                         "loud": QWEN_SHOWN.lower() in f.name.lower()}

    def verify(key: str, path: Path) -> str | None:
        w = forms[key]
        try:
            size = path.stat().st_size
        except OSError as e:
            return str(e)
        if size != w["size"]:
            return f"{size:,} bytes, the published file has {w['size']:,}"
        shown = f"checking {path.name} in {path.parent} ({size / 1e9:.1f} GB)"
        read = [0]

        def tick(n):
            read[0] += n
            S.progress(f"{shown}: {100 * read[0] // size}%", read[0] / size)
        digest = MI.sha256_of(path, tick)
        S.progress(None)
        want = w["sha"]
        return None if digest in [x.lower() for x in ([want] if isinstance(want, str) else want)] else \
            "another version of it (its sha256 is not the published one)"

    def looking(folders: int, where: Path):
        S.progress(f"looking on the drives: {folders:,} folders ({str(where)[:60]})")
    say(f"  Looking for {'it' if len(need) == 1 else 'them'} on this PC first (Hugging Face's and LM Studio's folders, "
        f"then every drive; a few minutes at most - {ME} --no-search skips it) ...")
    found, other = MI.search(list(forms.values()), verify, progress=looking, exclude=[f for f, _ in need])
    S.progress(None)
    for path, key, why in other:
        if forms[key]["loud"]:
            warn(f"{path}: not used - {why}; the published one is downloaded")
    for key, src in found.items():
        w = forms[key]
        done = MI.link_or_copy(src, w["dest"], w["size"], False)
        if done is None:
            say(f"  {src.name} is in {src.parent}, on another drive, and no link to it can be made there" +
                (" (Windows: that needs Developer Mode)" if WIN else "") + ".")
            if ask(f"  Copy it ({w['size'] / 1e9:.1f} GB, faster than the download; the original stays)? (y/n)",
                   ["y", "n"], "y", a.yes) == "y":
                done = MI.link_or_copy(src, w["dest"], w["size"], True)
        if done is None:
            continue
        MI.record(w["dest"])
        ok(f"{w['dest'].name}: found in {src.parent} - {done}" + (" it" if done == "linked to" else "") +
           ", not downloaded" + (" (one copy on the disk)" if done == "linked" else ""))
    if not found:
        say("  Not found on this PC.")


def qwen_same_file(sha: str, name: str) -> list:
    """The names a published file has in any of the Qwen downloads (the same sha256): `name` first.  The n-gram shard
    is one file under eight names (Qwen4-35B-A3B-UD-<quant>-00002-of-00002.gguf)."""
    names = [name]
    for key in QWEN_UNSLOTH:
        try:
            man = read_json(QWEN_UNSLOTH[key][1])
        except (OSError, ValueError):
            continue
        names += [n for n, v in (man.get("files") or {}).items() if len(v) > 1 and v[1] == sha and n not in names]
    return names


def qwen_model_step(a, d: Path, quant: str = QWEN4, models: Path | None = None) -> list | None:
    """The model's files in d (downloaded when they are not there, then checked against their published sha256): [the
    GGUF, or unsloth's shards and MTP head - the first shard first], or None when nothing was downloaded.  A file
    another Qwen setup here already has (the same sha256) is hard-linked from it."""
    step(5, f"the model ({Q.shown('qwen', quant)})")
    m = qwen_entry(quant)
    files = [d / n for n in m["files"]]
    for f in files:
        if file_incomplete(m, f) and models is not None:
            link_published(f, m["files"][f.name], m["sha256"][f.name],
                           [p for n in qwen_same_file(m["sha256"][f.name], f.name) for p in qwen_places(models, n)])
    v = None if getattr(a, "no_vision", False) else qwen_vision_model(quant)   # (its vision tower too: one search)
    find_on_pc(a, [(f, m) for f in files] + ([(d / "vision" / n, v) for n in v["files"]] if v else []))
    missing = [f for f in files if file_incomplete(m, f)]
    if missing and not offer_download(a, Q.shown("qwen", quant, m["download_gb"]), d, files, m):
        return None
    for f in files:                                    # (a file that was already there: checked once, then remembered)
        if not sha256_checked(f, m["sha256"][f.name]):
            fail(f"{f.name}: the sha256 does not match the published one - still being downloaded, or damaged",
                 f"let the download finish, or delete the file and run {ME} --download-model")
    ok(f"{Q.shown('qwen', quant)}: {sum(f.stat().st_size for f in files) / 1e9:.1f} GB in {d}")
    if rotational(d):
        warn(f"{d} is on a spinning hard disk: the engine reads the n-gram table ({m.get('ngram_gb', 52):.0f} GB) from "
             "it row by row on every token, and the experts RAM cannot hold - use an NVMe SSD (--models-dir)")
    return files


QWEN4_DRAFT_VOCAB = 32768   # the drafter's head: the first 32,768 BPE ids + the special tokens (of 248,320)


def qwen4_draft_vocab(pack: Path, gguf: Path, env: dict | None = None, force: bool = False) -> None:
    """<pack>/mtp/draft_vocab.bin for Qwen4 35B-A3B: the MTP drafter scores only these rows of the head (the engine
    reads the file when the drafter binds).  Its whole 248,320-row head took 2.2 ms of a ~34 ms decode round on an
    RTX 5070 Laptop, the subset 1.1 ms, with the same tokens per round (the 65 tok/s pass, round 2).  Written when
    missing (an older pack gets it at the next setup), again with a new pack."""
    out = pack / "mtp" / "draft_vocab.bin"
    if out.exists() and not force:
        return
    r = run([sys.executable, str(ROOT / "tools" / "draft_vocab.py"), "--gguf", str(gguf), "--first",
             str(QWEN4_DRAFT_VOCAB), "--out", str(out)], env=env, check=False)
    if r.returncode != 0:   # (a pack without it drafts over the whole head: slower, not wrong)
        out.unlink(missing_ok=True)
        say("  (the drafter's head subset could not be written: it drafts over the whole head)")


def qwen_pack_step(a, d: Path, files: list, llama: Path, mtp_gguf: Path | None = None, quant: str = QWEN4) -> Path:
    """tools/iq_pack.py's pack in <model>/pack (the index of every tensor, the small float weights, the tokenizer with
    the GGUF's chat template), and the MTP drafter built from the GGUF's NextN block (<pack>/mtp, tools/mtp_from_gguf.py;
    mtp_gguf: a separate MTP head) - built again when its tools or the model files changed."""
    step(6, "the pack (the engine's index of the model file) and the MTP drafter")
    pack = d / "pack"
    tools = S.source_hash(QWEN_PACK_TOOLS)
    need = PACK_FILES + ("mtp/dense.txt", "mtp/experts.bin")
    if not a.repack and read_json(pack / PACK_SOURCES).get("tools") == tools and \
            all((pack / f).exists() for f in need) and pack_stale(pack, files) is None:
        ok(f"pack already built: {pack}")
        qwen4_draft_vocab(pack, files[0], env=dict(os.environ, MANTISSA_GGUF_PY=str(llama / "gguf-py")))
        return pack
    if not os.access(d, os.W_OK):
        fail(f"{d} is not writable: the pack is written next to the GGUF file")
    env = dict(os.environ, MANTISSA_GGUF_PY=str(llama / "gguf-py"))
    say("  Writing the index of every tensor, the small float weights (about 1.5 GB) and the tokenizer; the experts and")
    say("  the n-gram table stay in the GGUF file (a few minutes) ...")
    # (--compat-bf16: the projections the engine reads as BF16 - the hyper-connections' mixes, the router - are
    #  quantized in this GGUF: they are dequantized and rounded to BF16, the experts and the n-gram table unchanged)
    run([sys.executable, str(ROOT / "tools" / "iq_pack.py"), "--gguf", str(files[0]), "--out", str(pack),
         "--compat-bf16"], env=env)
    missing = [f for f in PACK_FILES if not (pack / f).exists()]
    if missing:
        fail(f"the pack builder did not write {pack / missing[0]}", "the reason is in the messages above")
    say("  The MTP drafter from the model's NextN block (its 256 experts requantized to 2 "
        "bits for the drafts; a few minutes) ...")
    run([sys.executable, str(ROOT / "tools" / "mtp_from_gguf.py"), "--gguf", str(mtp_gguf or files[0]),
         "--out", str(pack / "mtp")], env=env)
    qwen4_draft_vocab(pack, files[0], env=env, force=True)
    run([sys.executable, str(ROOT / "tools" / "make_profile.py"),       # every pair ranked, interleaved across the
         "--out", str(pack / "expert-profile.bin")])                    # layers (40 x 256: the decode windows need one)
    stamp_pack(pack, files)
    rec = read_json(pack / PACK_SOURCES)
    rec["tools"] = tools
    (pack / PACK_SOURCES).write_text(json.dumps(rec, indent=1), encoding="utf-8")
    ok(f"pack: {pack}")
    return pack


def write_config_qwen(a, pc: dict, meta: dict, pack: Path, gguf: Path, ctx: int, models: Path, d: Path,
                      vision: dict | None = None, quant: str = QWEN4, ple: Path | None = None,
                      kv_resident: int | None = None, kv: str = QWEN_KV) -> Path:
    """mantissa-qwen4-35b.json and its start script.  A setup again keeps what the config before says that this one does not ask: its engine settings,
    where the server listens and its key; the model's own sampling and thinking level every setup.  ple: the shard
    that holds the n-gram table (unsloth's shard 2), else the GGUF itself."""
    step(8, "the configuration and the start script")
    port = a.port or 8080
    cfg_path = ROOT / f"{Q.config_stem('qwen', quant)}.json"
    old = read_json(cfg_path)
    profile = pack / "expert-profile.bin"
    # the Qwen path: the pack, the model file for its native weights and its n-gram table, decode windows of 2 tokens
    # (the MTP drafter where it measures faster - qwen_draft_calibration), prompts in chunks of 2048, the expert cache
    # sized from the free VRAM, the table read unbuffered, the experts all in RAM when they fit; the KV cache as
    # qwen4_kv chose it: --kv-resident, the KV cells past QWEN4_KV_VRAM of the VRAM in pinned RAM; 4-bit, all in VRAM
    args = ["--pack", str(pack), "--native", str(gguf), "--ple-gguf", str(ple or gguf), "--spec", "2", "--prefill",
            "2048", "--expert-cache", "auto", "--max-context", str(ctx), "--kv", kv] + QWEN4_ARGS
    if kv_resident:
        args += ["--kv-resident", str(kv_resident)]
    elif kv == "q4_0":
        args += ["--kv-streaming", "off"]
    if profile.exists():
        args += ["--expert-profile", str(profile)]
    # (the engine's server needs the MTP drafter loaded - the setup always builds it; drafting off is --mtp-max-t 1)
    if (pack / "mtp" / "dense.txt").exists():
        args += ["--mtp", str(pack / "mtp")]
    if vision:                                         # (pictures: GENI requests, each image's rows at its pad tokens)
        args.append("--vision")
    # (--kv not kept: the setup picks it with the context - an INT8 kept past 20K on 8 GB would fill the VRAM)
    kept = keep_args(old.get("args") or [], args, ("--mtp-max-t", "--vram-reserve-mib", "--pool-workers",
                                                   "--experts-from-gguf", "--ple-io"))
    inst = {"family": "qwen", "quant": QWEN_UNSLOTH[quant][0], "qwen_quant": quant}
    sampling, effort = Q.model_defaults({"installer": inst})   # (the model's own, every setup: its card's)
    cfg = {"exe": str(EXE), "args": args, "cwd": str(ROOT), "tokenizer": str(pack / "tokenizer"),
           "model_name": QWEN_UNSLOTH[quant][2],
           "gpu": [g["index"] for g in pc["gpus"]],
           "sampling": sampling, "reasoning_effort": effort,
           "lib_dirs": meta.get("lib_dirs") or old.get("lib_dirs") or [], "port": port,
           **({"vision": vision} if vision else {})}
    for k in ("host", "api_key", "cors_origins", "mcp_servers", "layer_split"):
        if old.get(k) is not None:
            cfg[k] = old[k]
            kept.append(k)
    env = {**(old.get("env") or {}), **parse_env(a.env)}
    if env:
        cfg["env"] = env
    if a.host:
        cfg["host"] = a.host
    if a.api_key:
        cfg["api_key"] = a.api_key
    if kept:
        ok("kept from the config before: " + ", ".join(kept))
    cfg["log"] = str(cfg_path.with_suffix(".log"))
    cfg["installer"] = {**inst, "models_dir": str(models), "model_dir": str(d), "written": time.strftime("%Y-%m-%d %H:%M")}
    cfg_path.write_text(json.dumps(N.env_out(cfg), indent=1), encoding="utf-8")
    ok(f"config: {cfg_path}")
    ok(f"start script: {write_run_script(cfg_path, port)}")
    return cfg_path


def qwen_decode_rate(cfg: dict, ids: list, extra: list, log) -> float | None:
    """The config's engine through its server protocol, as the dashboard runs it (a layer split over several GPUs
    works only there): a warm-up answer, then `ids` answered greedily, 192 tokens - its decode rate, or None."""
    sys.path.insert(0, str(ROOT))
    import serve.server as SV
    try:
        p = subprocess.Popen([cfg["exe"], "--serve"] + SV.engine_args(cfg) + extra, stdin=subprocess.PIPE,
                             stdout=subprocess.PIPE, stderr=log, text=True, env=SV.child_env(cfg),
                             cwd=cfg.get("cwd") or str(ROOT), bufsize=1)
    except OSError:
        return None

    def gen(n_new):
        p.stdin.write(f"GEN {n_new} temperature=0 " + ",".join(map(str, ids)) + "\n")
        p.stdin.flush()
        for line in p.stdout:
            if line.startswith("DONE") or line.startswith("ERR"):
                return line.split()
        return ["EOF"]

    try:
        for line in p.stdout:
            if line.startswith("READY"):
                break
        else:
            return None
        gen(32)                                          # (warm-up: the first answer after a start is slower)
        f = gen(192)
        p.stdin.write("QUIT\n")
        p.stdin.flush()
        p.wait(timeout=120)
    except (OSError, ValueError, subprocess.TimeoutExpired):
        p.kill()
        return None
    # DONE <generated> <prompt> <prompt ms> <decode ms> ...
    return int(f[1]) / float(f[4]) * 1000.0 if f[0] == "DONE" and len(f) > 4 and float(f[4]) > 0 else None


def qwen_draft_calibration(cfg_path: Path) -> bool | None:
    """The MTP drafter, measured on this PC: the same answer decoded with its drafts and without them (the engine's
    own decode rate, greedy - the same tokens either way).  The engine's server always loads the drafter (--mtp); its
    drafts are turned off with --mtp-max-t 1 (windows of one token, prompt-lookup drafts only), kept only when drafting
    is not at least 3% faster.  True / False: drafting on / off; None: not measured (the reason said)."""
    cfg = read_json(cfg_path)
    args = cfg.get("args") or []
    pack = Path(args[args.index("--pack") + 1])
    mtp = pack / "mtp"
    if not (mtp / "dense.txt").exists():
        warn("no MTP drafter in the pack: decoding without it")
        return None
    sys.path.insert(0, str(ROOT / "tools"))
    import strata_tokenizer as ST
    tok = ST.Tokenizer.from_dir(Path(cfg["tokenizer"]))
    ids = tok.encode("<|im_start|>user\n" + BENCH_TOPICS[0] + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
                     parse_special=True)
    for k in ("--mtp", "--mtp-max-t"):
        if k in args[:-1]:
            i = args.index(k)
            del args[i:i + 2]
    args += ["--mtp", str(mtp)]
    say()
    say("  Measuring the MTP drafter on this PC: one answer written with and without it (the model loads twice,")
    say("  a few minutes) ...")
    with open(ROOT / "mantissa-mtp-calibration.log", "w", encoding="utf-8") as log:
        off = qwen_decode_rate(dict(cfg, args=args), ids, ["--mtp-max-t", "1"], log)
        on = qwen_decode_rate(dict(cfg, args=args), ids, [], log)
    if off is None or on is None:
        warn("the drafter could not be measured (mantissa-mtp-calibration.log says why): decoding without it")
        return None
    use = on >= off * 1.03
    if not use:
        args += ["--mtp-max-t", "1"]
    cfg["args"] = args
    cfg.setdefault("installer", {})["mtp_calibration"] = {"off": off, "on": on, "date": time.strftime("%Y-%m-%d")}
    cfg_path.write_text(json.dumps(N.env_out(cfg), indent=1), encoding="utf-8")
    ok(f"MTP drafting {'ON' if use else 'off'}: {on / off:.2f}x the decode without it on this PC")
    return use


def qwen_vision_model(quant: str = QWEN4) -> dict | None:
    """The model's vision tower as offer_download's form (its manifest's "vision": llama.cpp's mmproj of it), or None
    when the manifest names none."""
    man = read_json(QWEN_UNSLOTH[quant][1]).get("vision") or {}
    if not man.get("files") or not man.get("repo") or not man.get("revision"):
        return None
    return {"about": "Qwen4-35B-A3B's vision tower (it lets the model read pictures): llama.cpp's mmproj of it",
            "format": "mmproj",
            "repo": man["repo"], "revision": man["revision"], "folder": man.get("folder", ""),
            "files": {k: v[0] for k, v in man["files"].items()}, "sha256": {k: v[1] for k, v in man["files"].items()},
            "download_gb": sum(v[0] for v in man["files"].values()) / 1e9}


def vision_encoder_ready(a, pc: dict, meta: dict, llama: Path) -> bool:
    """build-vision's mantissa-vision for this PC's GPUs, compiled when it is not there or its source changed."""
    src = S.source_hash(("tools/vision",))
    vmeta = read_json(VSTAMP)
    if VEXE.exists() and not a.rebuild and vmeta.get("src") == src \
            and set(meta.get("archs") or pc.get("archs") or []) <= set(vmeta.get("archs", [])):
        return True
    if compile_vision(pc, meta, llama, src):
        return True
    warn("the vision encoder did not compile (the reason is above): the model reads text only - "
         f"{ME} --setup --rebuild tries again")
    return False


def qwen_vision_step(a, pc: dict, meta: dict, llama: Path, d: Path, gguf: Path,
                     models: Path | None = None, quant: str = QWEN4) -> dict | None:
    """Step 7: the config's "vision" entry - mantissa-vision with the model's mmproj (in <model folder>/vision) and the
    GGUF's vocabulary - or None (text only, said why).  The server starts the encoder when a request carries a picture;
    the engine places its rows at the <|image_pad|> tokens with their M-RoPE positions (--vision: GENI requests).
    Another Qwen setup's copy is hard-linked."""
    step(7, "images (the vision encoder)")
    if a.no_vision:
        ok("skipped (--no-vision): the model reads text only")
        return None
    m = qwen_vision_model(quant)
    if m is None:
        warn(f"{QWEN_UNSLOTH[quant][1]} names no vision tower: the model reads text only")
        return None
    vd = d / "vision"
    files = [vd / n for n in m["files"]]
    for f in files:
        if models is not None and file_incomplete(m, f):
            link_published(f, m["files"][f.name], m["sha256"][f.name], qwen_places(models, f"vision/{f.name}"))
    if any(file_incomplete(m, f) for f in files) and not offer_download(a, "the vision tower", vd, files, m):
        warn(f"the vision tower was not downloaded: the model reads text only ({ME} --setup asks again)")
        return None
    for f in files:                                    # (offer_download checked the ones it fetched; these too)
        if not sha256_checked(f, m["sha256"][f.name]):
            f.unlink(missing_ok=True)                  # else the next run finds it complete and fails here again
            fail(f"{f}: the sha256 does not match the published one (the file was removed)", "run the setup again")
    if not vision_encoder_ready(a, pc, meta, llama):
        return None
    ok(f"pictures: ON - the vision encoder {VEXE} with {files[0].name} ({m['download_gb']:.1f} GB on the SSD); it "
       "starts only when a picture arrives, no VRAM kept for it")
    return {"exe": str(VEXE), "mmproj": str(files[0]), "model": str(gguf), "gpu": True}


def qwen4_cache_gib(vram_gib: float) -> float:
    """GiB of experts a GPU with this VRAM caches (the VRAM less QWEN4_ENGINE_VRAM_GIB and the desktop's reserve)."""
    return max(0.0, vram_gib - QWEN4_ENGINE_VRAM_GIB - (0.9 if vram_gib <= 7 else 1.2))


def recommended_qwen_quant(ram_gib: float, vram_gib: float = QWEN4_REF_VRAM_GIB) -> str:
    """The largest of unsloth's quants whose experts, less those the GPU caches beyond an 8 GB one's, fit this RAM
    with QWEN4_RAM_HEADROOM_GIB to spare (8 GB + 32 GB: UD-Q4_K_S; 16 GB + 32 GB: UD-Q4_K_XL; 6 GB + 32 GB:
    UD-IQ4_XS; 8 GB + 24 GB: none fits - the smallest, UD-IQ3_XXS)."""
    room = ram_gib - QWEN4_RAM_HEADROOM_GIB + qwen4_cache_gib(vram_gib) - qwen4_cache_gib(QWEN4_REF_VRAM_GIB)
    best = QWEN_QUANTS[0]
    for key in QWEN_QUANTS:
        try:
            gib = qwen_entry(key).get("experts_gib")
        except (SystemExit, OSError, KeyError, ValueError):
            continue
        if gib and gib <= room:
            best = key
    return best


def choose_qwen_quant(a, prev: dict, ram_gib: float | None = None, vram_gib: float = QWEN4_REF_VRAM_GIB) -> str:
    """Which Qwen files: --qwen-quant (or a --model id that names them); else asked - unsloth's Q3 and Q4 quants of
    Qwen4-35B-A3B, the one this PC's RAM and VRAM fit best recommended (recommended_qwen_quant), the setup's before the
    default; --yes: the recommended one on a first setup, else the same as before."""
    given = getattr(a, "qwen_quant", None)
    if given:
        return given
    before = str((prev.get("installer") or {}).get("qwen_quant") or "").lower()
    if ram_gib is None:
        return before if before in QWEN_UNSLOTH else QWEN4
    rec = recommended_qwen_quant(ram_gib, vram_gib)
    keys, options = [], []
    for key in QWEN_QUANTS:
        try:
            m = qwen_entry(key)
        except (SystemExit, OSError, KeyError, ValueError):
            continue
        keys.append(key)
        note = "recommended for this PC" if key == rec else ("set up now" if key == before else None)
        gib = f"{m['experts_gib']:.1f} GiB of experts in RAM" if m.get("experts_gib") else ""
        options.append((f"{Q.OTHERS[('qwen', key)].split()[-1]}  {m['download_gb']:.1f} GB", note,
                        f"{gib}; " + str(read_json(QWEN_UNSLOTH[key][1]).get("about") or "")))
    if not keys:
        return QWEN4
    default = keys.index(before) if before in keys else keys.index(rec) if rec in keys else 0
    pick = choose("Which quant?", ["unsloth's GGUFs of Qwen4-35B-A3B: the smaller, the less RAM its experts take and "
                                   "the faster on a small GPU;", f"the larger, the closer to the full model. This PC: "
                                   f"{ram_gib:.0f} GiB of RAM, {vram_gib:.0f} GB of VRAM."], options, default, a.yes)
    return keys[pick]


def set_up_qwen(a, prev: dict) -> Path | None:
    """Qwen4-35B-A3B's steps 1-8: the PC (NVIDIA from V100), the context, the engine (build/mantissa), the files (pinned,
    sha256-checked), the pack and the MTP drafter, the config; then the drafter measured."""
    inst = prev.get("installer") or {}
    prev_args = prev.get("args") or []
    prev_ctx = int(prev_args[prev_args.index("--max-context") + 1]) if "--max-context" in prev_args[:-1] else None
    pc = check_pc(a)                                   # 1
    total, _ = mem_gb()
    vram = sum(g["vram_gb"] for g in pc["gpus"])
    step(2, "your choices")                            # 2
    quant = choose_qwen_quant(a, prev, total, vram)
    m = qwen_entry(quant)
    if vram + total < m["memory_gb"]:
        warn(f"{vram:.0f} GB of VRAM and {total:.0f} GB of RAM: below the ~{m['memory_gb']:.0f} GB that hold all of its "
             "experts - the engine reads the others from the SSD when they are routed (slower)")
    ok(f"model: {Q.shown('qwen', quant, m['download_gb'])} - unsloth's GGUF of Qwen4-35B-A3B "
       "(Apache License 2.0, Qwen/Qwen4-35B-A3B's card)")
    rec = QWEN4_DEFAULT_CONTEXT
    ctx = choose_context(a, prev_ctx, QWEN4_CONTEXTS, rec)
    kv, resident = qwen4_kv(ctx, min(g["vram_gb"] for g in pc["gpus"]))
    ok(f"context: {ctx} tokens" + (" (recommended for this PC's VRAM)" if ctx == rec else "") +
       (f"; its KV cache: {qwen_kv_gb(resident, quant):.1f} GB of VRAM for the latest {resident} tokens, the rest "
        f"{qwen_kv_gb(ctx - resident, quant):.1f} GB of RAM" if resident else
        f"; its KV cache: {qwen_kv_gb(ctx, quant, kv):.1f} GB of VRAM" + (" (4-bit)" if kv == "q4_0" else "")))
    models = (Path(a.models_dir).expanduser().resolve() if a.models_dir else
              Path(inst["models_dir"]) if inst.get("models_dir") else N.own_models_dirs(ROOT)[0])
    d = qwen_dir(a, models, prev, quant)
    ok(f"model folder: {d}")
    llama = tools_step(a)                              # 3
    meta = build_step(a, pc, llama)                    # 4
    files = qwen_model_step(a, d, quant, models)       # 5
    if files is None:
        return None
    pack = qwen_pack_step(a, d, files, llama, d / m["mtp"] if m.get("mtp") else None, quant)   # 6
    vision = qwen_vision_step(a, pc, meta, llama, d, files[0], models, quant)                    # 7
    cfg_path = write_config_qwen(a, pc, meta, pack, files[0], ctx, models, d, vision, quant,
                                 d / m["ngram"], resident, kv)  # 8
    if "mtp_calibration" not in (read_json(cfg_path).get("installer") or {}) or a.calibrate:
        how = drafting_choice(a, "the MTP drafter", "10-40")
        if how != "measure":
            keep_drafting(cfg_path, how == "on")
        else:
            if S.UI is not None:
                S.UI.step(9, "speed calibration: the MTP drafter or none")
            qwen_draft_calibration(cfg_path)
    return cfg_path


def set_up_and_serve(a, prev: dict) -> tuple | None:
    """On the setup's screen: the setup, then Mantissa running on the same screen - its server's output there, Ctrl+C
    stops it.  (The config, the server's exit code or None when it was not started), or None when the model was not
    downloaded."""
    cfg_path = set_up(a, prev)
    if cfg_path is None or a.no_start:
        return cfg_path and (cfg_path, None)
    return cfg_path, serve_on_screen(cfg_path, a)


# ------------------------------------------------------------------------------------------------ main
def mantissa_version() -> str:
    return (HERE / "VERSION").read_text(encoding="utf-8").strip() if (HERE / "VERSION").exists() else "?"


def model_option(a) -> str | None:
    """--model as typed -> what the setup reads (in place): a.qwen_quant the files it names.  The error for a name it
    does not know, or for files --qwen-quant names otherwise; else None."""
    if not a.model:
        return None
    hit = Q.resolve(a.model)
    if hit is None:
        return f"--model {a.model}: not a model this setup knows - " + ", ".join(QWEN_QUANTS)
    _family, key = hit
    given = getattr(a, "qwen_quant", None)
    if key is not None and given and given != key:
        return f"--model {a.model} is {Q.shown('qwen', key)}, but --qwen-quant says {given}: give one of them"
    if key is not None:
        a.qwen_quant = key
    return None


def main() -> int:
    N.alias_env(os.environ)   # (MANTISSA_* settings under the names the code and the engines read, for all it starts)
    stop_signals()            # (SIGTERM / SIGHUP stop it as Ctrl+C does: the server it runs with it)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--setup", action="store_true", help="set up again instead of starting the installed model")
    ap.add_argument("--check", action="store_true", help="only check this PC and exit")
    ap.add_argument("--no-start", action="store_true", help="set up, but do not start the dashboard")
    ap.add_argument("--yes", action="store_true",
                    help="take the recommended answers (the model download still needs --download-model)")
    ap.add_argument("--plain", action="store_true",
                    help="the setup in plain text, the answers typed (not on the setup's own screen)")
    ap.add_argument("--import-model", metavar="PATH", nargs="+",
                    help="use model files downloaded some other way (a download manager, a copy from another PC, a "
                         "Hugging Face cache, Lumo's search): finds the published files in these folders or files by "
                         "size and sha256 (any names, any subfolders; Inkling 2 Mini by name) and uses them where "
                         "they are - linked into the models folder, nothing moved - or copies them with --copy when "
                         "no link can be made (another drive)")
    ap.add_argument("--copy", action="store_true",
                    help="with --import-model: copy files that cannot be linked (another drive); the originals stay")
    ap.add_argument("--no-search", action="store_true",
                    help="the setup does not look on this PC for the model's files before downloading them (it looks "
                         "where Lumo does: Hugging Face's and LM Studio's folders, then every drive, by name and size)")
    ap.add_argument("--download-model", action="store_true",
                    help="download the model without asking (the commands and the size are still printed)")
    ap.add_argument("--model", metavar="MODEL",
                    help=f"which model (default: {QWEN4}): " + ", ".join(Q.QWEN4_IDS[:2]))
    ap.add_argument("--qwen-quant", choices=list(QWEN_QUANTS),
                    help=f"Qwen's files: one of unsloth's Q3 / Q4 GGUFs of Qwen4-35B-A3B - {QWEN4} = UD-Q4_K_S (~34 GB; "
                         "one 8 GB GPU and 32 GB of RAM), qwen4-35b-iq3_xxs = UD-IQ3_XXS (~29 GB, the least RAM) ... "
                         "qwen4-35b-q4_k_xl = UD-Q4_K_XL (~36 GB); the same as --model <key>.  Not given: asked, the "
                         "one this PC's RAM fits recommended")
    ap.add_argument("--model-dir", help="use the model's files you already have: their folder; it must be writable - "
                                        "the pack is written inside it")
    ap.add_argument("--no-vision", action="store_true", help="text only: no image encoder (saves its build and "
                                                             "its files)")
    ap.add_argument("--models-dir", help="where downloaded models go, each in a folder named after it (default: "
                                         "Mantissa-data/models next to this folder); use a fast NVMe SSD")
    ap.add_argument("--gpu", type=int, help="run on this one GPU (nvidia-smi's numbering)")
    ap.add_argument("--gpus", help=f"split the model's layers across these GPUs (up to {MAX_GPUS}), e.g. 0,1 or "
                                   "0,1,2,3")
    ap.add_argument("--context", type=int, help=f"context length in tokens (default {QWEN4_DEFAULT_CONTEXT}; a setup "
                                                 "flag: a start of an installed config keeps its own, see --config)")
    ap.add_argument("--vram-reserve-mib", type=int, metavar="N",
                    help="VRAM in MiB the expert pool leaves free on each GPU for the driver, the desktop and other "
                         "programs, kept in the config")
    ap.add_argument("--port", type=int, help="the dashboard's and the API's port (default 8080)")
    ap.add_argument("--host", help="where the server listens: 127.0.0.1 = this machine only (default), 0.0.0.0 = also "
                                   "other devices on your network (set --api-key too)")
    ap.add_argument("--api-key", help="require this key from API clients and the dashboard")
    ap.add_argument("--env", action="append", default=[], metavar="KEY=VALUE",
                    help="an engine setting kept in the config, e.g. MANTISSA_EXPERT_RAM_GB=16 (docs/SETTINGS.md)")
    ap.add_argument("--nvcc", help="the CUDA toolkit's nvcc to build with (default: the newest that fits your GPUs)")
    ap.add_argument("--host-compiler", help="the C++ compiler nvcc uses, e.g. g++-12 (when the default g++ is newer "
                                            "than your CUDA accepts)")
    ap.add_argument("--llama-dir", help="a llama.cpp checkout at the pinned commit, instead of downloading its source")
    ap.add_argument("--rebuild", action="store_true", help="compile the engine again")
    ap.add_argument("--repack", action="store_true", help="build the pack again")
    ap.add_argument("--report", action="store_true", help="write mantissa-report.txt - this PC, the setup and the engine's "
                                                          "speed lines - to attach when you report a problem or a "
                                                          "speed (nothing is sent anywhere)")
    ap.add_argument("--bench", action="store_true", help="a standard speed test of the installed model (a few "
                                                         "minutes, with the server stopped): decode on three questions "
                                                         "and prefill at 2k / 8k tokens; writes mantissa-bench.txt")
    ap.add_argument("--calibrate", "--speed-calibration", dest="calibrate", action="store_true",
                    help="measure on this PC whether the MTP drafter decodes faster than without it and keep the "
                         "faster, then start the model (with --no-start: only measure)")
    ap.add_argument("--drafting", choices=("measure", "on", "off"),
                    help="the MTP drafter: measure = the speed calibration keeps it only if it is faster on this PC "
                         "(the default with --yes; asked otherwise), on = draft with it, off = without it - both skip "
                         "the measuring")
    ap.add_argument("--no-speed-calibration", action="store_true",
                    help="the same as --drafting on: draft with the drafter without measuring it")
    ap.add_argument("--config", type=Path, help="the installed JSON config to start (its run-mantissa-<model>.sh does), or "
                                              "for --bench or --report (default: most recently used). Starting an "
                                              "installed config uses the settings saved in it: setup flags such as "
                                              "--context or --model are ignored then (only the start's own apply: "
                                              "--port, --host, --api-key, --gpus); add --setup to set up again with "
                                              "them")
    a = ap.parse_args()
    why = model_option(a)
    if why:
        ap.error(why)
    if a.vram_reserve_mib is not None and a.vram_reserve_mib < 0:
        ap.error("--vram-reserve-mib takes a number of MiB, 0 or more, e.g. --vram-reserve-mib 2048")
    if a.config is not None and not a.config.is_file():
        ap.error(f"config not found: {a.config}")
    if not WIN and sys.prefix == sys.base_prefix and not os.environ.get("MANTISSA_SH"):
        # started as `python3 mantissa.py`: a system Python takes no pip installs (PEP 668, "externally-managed-
        # environment") - mantissa.sh makes the private .venv and runs this file with its Python
        say("Starting through ./mantissa.sh, which runs it with its own Python environment (.venv) ...")
        sys.stdout.flush()
        os.execve("/bin/sh", ["/bin/sh", str(HERE / "mantissa.sh"), *sys.argv[1:]], dict(os.environ, MANTISSA_SH="1"))
    version = mantissa_version()
    say(f"v{version} - {QWEN_SHOWN} on your own GPU(s).")
    if a.report:
        return report(version, a.config)
    if a.import_model:
        return import_model(a, a.import_model)
    if a.bench:
        have = [a.config] if a.config is not None else configs()
        if not have:
            fail("nothing is set up here yet", f"run {ME} first")
        return bench(have[0], version)

    have = configs() if a.config is None else [a.config.resolve()]   # (--config: that one, no question)
    setting_up = a.setup or a.check or a.model or a.model_dir or a.rebuild or a.repack or a.download_model
    if have and not setting_up and (a.calibrate or not a.no_start):
        pick = have[0]
        if len(have) > 1:
            say()
            for i, c in enumerate(have, 1):
                say(f"  {i}) {c.name}")
            pick = have[int(ask("Which one?", [str(i) for i in range(1, len(have) + 1)], "1", a.yes)) - 1]
        if a.calibrate:
            refresh_engine(read_json(pick))            # (the engine it measures is the current one)
            speed_calibration(pick)
            if a.no_start:
                return 0
        return start(pick, a)
    if not have and a.calibrate:
        say("Nothing is set up yet: the setup runs first, then the measuring.")
    prev = read_json(have[0]) if have else {}
    if a.check:
        check_pc(a)
        say()
        say(f"This PC can run it. Run {ME} without --check to set it up.")
        return 0
    rc = None                                          # the server's exit code, when it ran on the setup's screen
    if setup_screen(a):
        import setup_tui
        cfg_path, rc = setup_tui.run(lambda: set_up_and_serve(a, prev), version, ROOT / "mantissa-setup.log",
                                     ME) or (None, None)
    else:
        cfg_path = set_up(a, prev)
    if cfg_path is None:                               # the model was not downloaded (what to do next is above)
        return 0
    if rc is not None:
        return after_server(rc, a)
    if a.no_start:
        say()
        say(f"All set. Start it with {ME} (or " + (f"run-{cfg_path.stem}.bat" if WIN else f"./run-{cfg_path.stem}.sh")
            + ").")
        return 0
    return start(cfg_path, a)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        say("\nstopped.")
        sys.exit(1)
