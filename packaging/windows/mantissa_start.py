"""mantissa_start.py - starts Inkling 2 Mini from the prebuilt Windows zip (START-MANTISSA-IK2.bat runs it).

The zip holds mantissa-ik2.exe and cuBLAS (bin/), a Python of its own (python/) and the server (serve/), so a PC needs only
the NVIDIA driver.  This script checks the PC (GPU, driver, RAM, disk), downloads the model on the first start (after
asking), writes the tokenizer next to it, and starts the OpenAI- and Anthropic-compatible server on
http://127.0.0.1:18000/v1 (model "inkling-2-mini").

    START-MANTISSA-IK2.bat                          first start: finds the model if this PC has it (Hugging Face's or
                                                 LM Studio's folders, Downloads, any drive) and uses it where it is;
                                                 else asks, downloads 17.6 GB into models\\, then serves
    START-MANTISSA-IK2.bat --model D:\\x.gguf        a Inkling-2-Mini-UD-Q4_K_XL.gguf you already have
    START-MANTISSA-IK2.bat --context 131072          the longest context (default 65536)
    START-MANTISSA-IK2.bat --check                   only check the PC
    START-MANTISSA-IK2.bat --bench                   the speed test of bench/inkling2-mini/README.md (5,500-token prompt,
                                                 131K context, 512 tokens): a summary to paste into an issue
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO, FILE = "unsloth/Inkling-2-Mini-GGUF", "Inkling-2-Mini-UD-Q4_K_XL.gguf"
GiB = 1 << 30
EXPERTS_GIB = 14.7    # the experts a card that cannot hold them keeps in pinned RAM (mantissa-ik2 checks it again)
MIN_DRIVER = 580      # CUDA 13's runtime needs an R580 driver or newer
MIN_CC = (8, 0)       # the kernels use Ampere's instructions (RTX 30 and newer, A100, L4)


def say(msg: str = "") -> None:
    print(msg, flush=True)


def fail(msg: str) -> int:
    say()
    say("  " + msg.replace("\n", "\n  "))
    say()
    return 1


def gpus() -> list[dict] | None:
    """The NVIDIA GPUs as nvidia-smi lists them; None when there is no NVIDIA driver."""
    smi = shutil.which("nvidia-smi") or r"C:\Windows\System32\nvidia-smi.exe"
    try:
        out = subprocess.run([smi, "--query-gpu=name,compute_cap,driver_version,memory.total",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if out.returncode != 0:
        return None
    rows = []
    for line in out.stdout.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 4:
            continue
        try:
            cc = tuple(int(x) for x in parts[1].split("."))
        except ValueError:
            cc = (0, 0)
        try:
            mib = float(parts[3])
        except ValueError:
            mib = 0.0
        rows.append({"name": parts[0], "cc": cc, "driver": parts[2], "vram_gib": mib / 1024})
    return rows


def check_pc(model_dir: Path, need_model: bool) -> tuple[bool, float]:
    """Prints what it finds; (fine, the first GPU's VRAM in GiB)."""
    ok = True
    g = gpus()
    if g is None or not g:
        fail("No NVIDIA GPU or driver found (nvidia-smi did not answer).\n"
             "Install the NVIDIA driver from https://www.nvidia.com/Download/index.aspx and start again.")
        return False, 0.0
    first = g[0]
    say(f"  GPU:    {first['name']}, {first['vram_gib']:.1f} GiB, compute {first['cc'][0]}.{first['cc'][1]}, "
        f"driver {first['driver']}")
    if first["cc"] < MIN_CC:
        fail(f"This GPU (compute {first['cc'][0]}.{first['cc'][1]}) is older than the engine supports: it needs an "
             "RTX 30, 40 or 50 series card, or an A100 / L4 (compute 8.0 or newer).")
        ok = False
    try:
        major = int(first["driver"].split(".")[0])
    except ValueError:
        major = 0
    if 0 < major < MIN_DRIVER:
        fail(f"The NVIDIA driver is {first['driver']}; this build needs {MIN_DRIVER} or newer.\n"
             "Update it from https://www.nvidia.com/Download/index.aspx (or the NVIDIA App) and start again.")
        ok = False
    vram = first["vram_gib"]
    try:
        import psutil
        vm = psutil.virtual_memory()
        say(f"  RAM:    {vm.available / GiB:.1f} GiB free of {vm.total / GiB:.1f} GiB")
        if vram < 22 and vm.available / GiB < EXPERTS_GIB + 0.5:
            say(f"  Note:   a {vram:.0f} GB card keeps the model's experts in RAM (~{EXPERTS_GIB + 0.5:.0f} GiB). Windows "
                "makes room by moving other programs to disk, which can slow them and the load for a while: closing "
                "some (browser, games, Lumo) avoids it.")
        if vram < 22 and vm.total / GiB < EXPERTS_GIB + 2.5:
            fail(f"This PC has {vm.total / GiB:.1f} GiB of RAM: too little for this GPU, which cannot hold the "
                 "model's experts. It needs 24 GB of RAM or more (32 GB is comfortable), or a 24 GB GPU.")
            ok = False
    except ImportError:
        pass
    if need_model:
        free = shutil.disk_usage(model_dir if model_dir.exists() else ROOT).free / GiB
        say(f"  Disk:   {free:.1f} GiB free where the model goes ({model_dir})")
        if free < 18.5:
            fail(f"The model needs 17.6 GB and only {free:.1f} GiB is free on that drive.\n"
                 "Free some space, or download the model elsewhere and start with --model <path to the .gguf>.")
            ok = False
    return ok, vram


def download(model_dir: Path, yes: bool) -> Path | None:
    say()
    say(f"  The model is not here yet: {FILE} (17.6 GB) from huggingface.co/{REPO}")
    say(f"  It goes to {model_dir}")
    if not yes:
        try:
            ans = input("  Download it now? [y/N] ").strip().lower()
        except EOFError:
            ans = ""
        if ans not in ("y", "yes", "s", "si", "sì"):
            say("  Not downloaded. Start again with --model <path> if you already have the file.")
            return None
    from huggingface_hub import hf_hub_download
    model_dir.mkdir(parents=True, exist_ok=True)
    return Path(hf_hub_download(REPO, FILE, local_dir=str(model_dir)))


# Where the model may already be, in Lumo's order (Lumo's windows/src-tauri/src/mantissa.rs, find_model_file):
# Mantissa's models folders, then where other apps keep it, then what a search of the PC found before (here's or
# Lumo's), then - only when asked for here - every drive by its name.  Found, it is used where it is.
FOUND = ROOT / "model-files.json"                        # {file name: where it was found} - as Lumo keeps it
LUMO_FOUND = Path(os.environ.get("LOCALAPPDATA") or ".") / "com.rccrd12.lumo" / "mantissa" / "model-files.json"


def importer():
    sys.path.insert(0, str(ROOT / "tools"))
    import mantissa_import
    return mantissa_import


def whole(p: Path) -> bool:
    """The model there, whole: an Inkling 2 GGUF its own header says is complete."""
    return p.is_file() and importer().whole_gguf(p, "inkling2", 10 * 10**9) is None


def models_dirs() -> list[Path]:
    data = ROOT.parent / "Mantissa-data" / "models"
    return [ROOT / "models", data / "Inkling-2-Mini", data]


def remembered() -> Path | None:
    for book in (FOUND, LUMO_FOUND):
        try:
            p = Path(json.loads(book.read_text(encoding="utf-8")).get(FILE) or "")
        except (OSError, ValueError, AttributeError):
            continue
        if str(p) not in ("", ".") and whole(p):
            return p
    return None


def find_model(search_drives: bool) -> Path | None:
    """The model already on this PC, or None.  search_drives: also every drive by its name (a few minutes at most);
    what is found is remembered in model-files.json, so the next start does not look again."""
    MI = importer()
    for p in [d / FILE for d in models_dirs()] + MI.elsewhere(FILE, REPO):
        if whole(p):
            return p
    p = remembered()
    if p or not search_drives:
        return p
    say(f"  Looking for {FILE} on this PC first (every drive, by its name; a few minutes at most) ...")

    def looking(folders: int, where: Path) -> None:
        print(f"\r  {folders:,} folders ({str(where)[:60]})   ", end="", flush=True)
    found, other = MI.search([{"key": FILE, "names": [FILE], "size": None}],
                             lambda _, path: None if whole(path) else "not whole, or not Inkling 2 Mini",
                             progress=looking)
    print("\r" + " " * 90 + "\r", end="", flush=True)
    for path, _, why in other:
        say(f"  {path}: not used ({why})")
    p = found.get(FILE)
    if p:
        try:
            FOUND.write_text(json.dumps({FILE: os.path.abspath(p)}, indent=1), encoding="utf-8")
        except OSError:
            pass
    return p


def tokenizer(model: Path) -> Path:
    tok = ROOT / "ik2"
    if not (tok / "tokenizer" / "vocab.json").exists():
        say("  Writing the tokenizer from the model file (once) ...")
        sys.path.insert(0, str(ROOT / "tools"))
        import strata_tokenizer
        strata_tokenizer.extract(str(model), str(tok), str(ROOT / "tools" / "ik2" / "chat_template.jinja"))
    return tok / "tokenizer"


def cpu_name() -> str:
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
            return str(winreg.QueryValueEx(k, "ProcessorNameString")[0]).strip()
    except (ImportError, OSError):
        return platform.processor() or "unknown"


def bench(model: Path, tok: Path) -> int:
    """bench/inkling2-mini/README.md section 4 with this folder's engine: the first 5,500 tokens of docs/SETTINGS.md,
    a 131,072 context, 512 tokens generated; then the lines a report needs, in bench-result.txt too."""
    sys.path.insert(0, str(ROOT / "tools"))
    import strata_tokenizer
    text = (ROOT / "docs" / "SETTINGS.md").read_text(encoding="utf-8")[:40000]
    ids = strata_tokenizer.Tokenizer.from_dir(tok).encode(text)[:5500]
    prompt = ROOT / "prompt-5500.txt"
    prompt.write_text(",".join(map(str, ids)), encoding="utf-8")
    cmd = [str(ROOT / "bin" / "mantissa-ik2.exe"), "--model", str(model), "--max-context", "131072",
           "--tokens", "@" + str(prompt), "--gen", "512"]
    say(f"  Speed test: a {len(ids)}-token prompt, 131072 context, 512 tokens (a few minutes; close other GPU programs)")
    say()
    keep: list[str] = []
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                         errors="replace", cwd=ROOT)
    assert p.stdout is not None
    for line in p.stdout:
        line = line.rstrip()
        say("    " + line)
        if re.match(r"(plug and play|prompt: |generation: |host RAM|experts .* free:|mantissa-ik2: (not enough|error))", line) \
                or "plug and play" in line:
            keep.append(line)
    rc = p.wait()
    g = (gpus() or [{}])[0]
    try:
        import psutil
        ram = f"{psutil.virtual_memory().total / GiB:.1f} GiB"
    except ImportError:
        ram = "unknown"
    release = (ROOT / "RELEASE").read_text(encoding="utf-8").strip() if (ROOT / "RELEASE").exists() else "unknown"
    report = "\n".join([
        "### mantissa-ik2 speed test (prebuilt Windows zip)",
        "",
        f"- GPU: {g.get('name', 'unknown')}, {g.get('vram_gib', 0):.1f} GiB VRAM, driver {g.get('driver', 'unknown')}",
        f"- CPU: {cpu_name()}",
        f"- RAM: {ram}",
        f"- OS: {platform.platform()}",
        f"- Build: {release}",
        f"- Model: {model.name}, prompt {len(ids)} tokens (docs/SETTINGS.md), --max-context 131072, --gen 512",
        "",
        "```",
        *keep,
        "```",
    ]) + "\n"
    (ROOT / "bench-result.txt").write_text(report, encoding="utf-8")
    say()
    say("  ---- paste this into the issue (also in bench-result.txt) ----")
    say()
    say(report)
    if rc != 0:
        say(f"  The engine exited with {rc}: please include the lines above it too.")
    return rc


def main() -> int:
    ap = argparse.ArgumentParser(prog="START-MANTISSA-IK2.bat", description="Inkling 2 Mini on this PC's NVIDIA GPU")
    ap.add_argument("--model", help=f"an {FILE} you already have (default: models\\{FILE}, downloaded on first start)")
    ap.add_argument("--context", type=int, default=65536, help="the longest conversation in tokens (default 65536; "
                                                                "up to 131072 on 8 GB, 344064 on 24 GB)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=18000)
    ap.add_argument("--yes", action="store_true", help="download the model without asking")
    ap.add_argument("--no-search", action="store_true", help="do not look for the model on this PC's drives before "
                                                             "downloading it")
    ap.add_argument("--check", action="store_true", help="only check the PC")
    ap.add_argument("--bench", action="store_true", help="the speed test (5,500-token prompt, 131K context, 512 "
                                                         "tokens) and a summary to paste into an issue")
    a, extra = ap.parse_known_args()
    os.chdir(ROOT)
    say("Inkling 2 Mini (mantissa-ik2) for Windows")
    say()
    model_dir = ROOT / "models"
    model = Path(a.model or os.environ.get("MANTISSA_MODEL") or model_dir / FILE)
    if a.model and not model.exists():
        return fail(f"{model} does not exist: check the path.")
    if not (a.model or os.environ.get("MANTISSA_MODEL")) and not model.exists():
        model = find_model(not (a.check or a.no_search)) or model   # (--check: the usual places only)
        if model.exists():
            say(f"  Model:  {model} - found on this PC, used where it is")
    ok, _ = check_pc(model_dir, not model.exists())
    if not ok:
        return 1
    if a.check:
        say()
        say("  The PC is ready." + ("" if model.exists() else " The model will be downloaded on the first start."))
        return 0
    if not model.exists():
        if a.model:
            return fail(f"{model} does not exist.")
        got = download(model_dir, a.yes)
        if got is None:
            return 1
        model = got
    tok = tokenizer(model)
    if a.bench:
        return bench(model, tok)
    cfg = {
        "exe": str(ROOT / "bin" / "mantissa-ik2.exe"),
        "args": ["--model", str(model), "--max-context", str(a.context)],
        "env": {},
        "tokenizer": str(tok),
        "model_name": "inkling-2-mini",
    }
    cfg_path = ROOT / "mantissa-ik2.json"
    cfg_path.write_text(json.dumps(cfg, indent=1), encoding="utf-8")
    say()
    say(f"  Loading the model (a minute or two). Then the server answers on http://{a.host}:{a.port}/v1")
    say("  (model \"inkling-2-mini\", OpenAI and Anthropic APIs). Ctrl+C stops it.")
    say()
    return subprocess.call([sys.executable, str(ROOT / "serve" / "server.py"), "--engine", "mantissa",
                            "--config", str(cfg_path), "--host", a.host, "--port", str(a.port), *extra])


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
