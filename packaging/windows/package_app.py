"""packaging/windows/package_app.py - Mantissa for Windows: the folder Mantissa-Setup.exe installs (mantissa.iss), and
the same folder as a portable zip, from the engines the release workflow compiled.

    python packaging/windows/package_app.py --engine build/mantissa.exe --vision build-vision/bin/mantissa-vision.exe \\
        --cuda C:\\cuda --llama third_party/llama.cpp --archs 75,80,86,89,120 --ptx 120 --version v1.2.0 --out dist

makes dist/Mantissa/ (and dist/Mantissa-Windows-portable.zip with its .sha256), laid out as a source checkout is, so
mantissa.py runs from it unchanged - except that nothing is compiled there (mantissa.prebuilt()):
  build/              mantissa.exe (Qwen4-35B-A3B's engine, for the GPUs in --archs), the CUDA libraries it and the
                      vision encoder load (cuBLAS, the CUDA runtime), MANTISSA-BUILD.json saying "prebuilt"
  build-vision/bin/   mantissa-vision.exe, the image encoder (llama.cpp's mtmd), and its MANTISSA-BUILD.json
  python/             the embeddable CPython for Windows with the setup's and the server's packages and Textual (the
                      setup's screen), so the PC needs no Python
  serve/, tools/, mantissa.py, setup.py, docs/, README.md, VERSION, LICENSE
  third_party/        llama.cpp's gguf-py (the pack builder reads the GGUF with it) and the setup screen's wheels
  START-MANTISSA.bat, mantissa_app.py, mantissa.ico   what the Start menu's "Mantissa" runs
The models are not in it: the first start finds them on the PC or downloads them after asking, into
Mantissa-data\\models beside the folder.

The packages are wheels for win_amd64 and the embeddable Python's version, fetched with --platform, so the folder can
be put together on any OS.  --python-dir skips the Python's download (tests).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO))
import package as IK2  # noqa: E402  (the Inkling zip's: the embeddable Python, find_one)
import setup as S  # noqa: E402  (PY_PACKAGES: what the setup installs into .venv from a source checkout)

NAME = "Mantissa"
ZIP = "Mantissa-Windows-portable.zip"
DRIVER_MIN = 580                     # CUDA 13's driver
# the setup's packages without the build tools (nothing is compiled here); Textual comes from third_party/wheels
PACKAGES = [p for p in S.PY_PACKAGES if p not in ("cmake", "ninja")]
SKIP = shutil.ignore_patterns("test_*.py", "__pycache__", "*.pyc", "fake_*.py", "*_fake_*.py", "fixtures", "test",
                              "node_modules", "*.mjs")
CUDA_DLLS = ("cublas64_*.dll", "cublasLt64_*.dll", "cudart64_*.dll")

README = """Mantissa for Windows
====================

Big mixture-of-experts models on a small NVIDIA GPU: Qwen4-35B-A3B at 54-62 tok/s on an 8 GB laptop GPU, with a chat,
a monitor and the models in your browser, and an OpenAI / Anthropic compatible server for other programs.

What you need: an NVIDIA GPU of the RTX 20, 30, 40 or 50 series with 8 GB of VRAM or more, the NVIDIA driver
{driver} or newer, 32 GB of RAM, and about 40 GB free on an SSD for the model. No CUDA toolkit, Visual
Studio or Python to install: they are in this folder.

1. Start "Mantissa" from the Start menu (or double-click START-MANTISSA.bat in this folder).
2. The first time it checks the PC, asks how long the conversations may be, finds the model if it is already on the PC
   (or downloads it from Hugging Face after showing you the size and asking), and builds its index: about 20-60
   minutes, most of it the download.
3. The page opens in your browser when the model is ready: http://127.0.0.1:8080/
   Other programs talk to http://127.0.0.1:8080/v1 (OpenAI) or /v1/messages (Anthropic).

Closing Mantissa's window stops it. Start menu > Mantissa - set up again: another context length or model.
The models go into Mantissa-data\\models beside this folder (uninstalling asks before deleting them).

Help and source: https://github.com/Rccrd12/mantissa (release {version}, commit {commit}).
"""

THIRD_PARTY = """Third-party components in this folder
=====================================

build/cublas64_*.dll, build/cublasLt64_*.dll, build/cudart64_*.dll: NVIDIA cuBLAS and the CUDA runtime, from the
  CUDA Toolkit {cuda}, redistributed under the NVIDIA CUDA Toolkit End User License Agreement
  (https://docs.nvidia.com/cuda/eula/). Copyright NVIDIA Corporation.
build-vision/bin/mantissa-vision.exe: built with llama.cpp and ggml (MIT, third_party/llama.cpp/LICENSE).
third_party/llama.cpp/gguf-py: llama.cpp's GGUF reader (MIT, third_party/llama.cpp/LICENSE).
python/: the CPython {python} embeddable distribution for Windows, Python Software Foundation License
  (python/LICENSE.txt), and the packages in python/Lib/site-packages, each with its license in its *.dist-info folder.
The models are not included: the first start downloads them from Hugging Face (Qwen4-35B-A3B: Apache 2.0).
Mantissa: MIT (LICENSE).
"""


def crlf(text: str) -> bytes:
    return text.replace("\r\n", "\n").replace("\n", "\r\n").encode("utf-8")


def icon(dest: Path) -> None:
    """mantissa.ico (16-256 px) from the page's own icon."""
    from PIL import Image
    img = Image.open(REPO / "serve" / "web" / "icon-512.png").convert("RGBA")
    img.save(dest, format="ICO", sizes=[(s, s) for s in (16, 20, 24, 32, 40, 48, 64, 128, 256)])


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True, help="the built mantissa.exe (STRATA_PORTABLE=ON)")
    ap.add_argument("--vision", help="the built mantissa-vision.exe (without it the model reads text only)")
    ap.add_argument("--cuda", required=True, help="the CUDA toolkit it was built with (its DLLs are taken from it)")
    ap.add_argument("--llama", required=True, help="the llama.cpp checkout at the pinned commit (its gguf-py)")
    ap.add_argument("--archs", required=True, help="the compute capabilities compiled for, e.g. 75,80,86,89,120")
    ap.add_argument("--ptx", type=int, help="the one also compiled as PTX (newer GPUs run it), e.g. 120")
    ap.add_argument("--version", required=True, help="the release's tag, e.g. v1.2.0")
    ap.add_argument("--out", default="dist")
    ap.add_argument("--python-dir", help="an embeddable Python already extracted (default: download it)")
    ap.add_argument("--no-zip", action="store_true", help="the folder only")
    a = ap.parse_args()

    out = Path(a.out).resolve()
    dist = out / NAME
    if dist.exists():
        shutil.rmtree(dist)
    dist.mkdir(parents=True)
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO, capture_output=True,
                            text=True).stdout.strip() or "unknown"
    archs = sorted(int(x) for x in a.archs.replace(";", ",").split(",") if x.strip())
    cuda = Path(a.cuda)
    cuda_ver = ""
    if (cuda / "version.json").exists():
        v = json.loads((cuda / "version.json").read_text(encoding="utf-8")).get("cuda")   # (fetch_cuda.py's: "13.5.0";
        cuda_ver = v.get("version", "") if isinstance(v, dict) else str(v or "")             #  a toolkit's: {"version"})

    # the engines, their CUDA libraries, and what says they came compiled (mantissa.prebuilt)
    build = dist / "build"
    build.mkdir()
    shutil.copy2(a.engine, build / "mantissa.exe")
    for pat in CUDA_DLLS:
        hits = sorted(p for p in cuda.rglob(pat) if p.is_file())
        if not hits:
            if pat.startswith("cudart"):              # (the engine links it statically; only ggml-cuda loads it)
                continue
            sys.exit(f"{pat} not found under {cuda}")
        print(f"build: {hits[0].name} ({hits[0].stat().st_size / 2**20:.0f} MiB)", flush=True)
        shutil.copy2(hits[0], build / hits[0].name)
    stamp = {"prebuilt": a.version, "commit": commit, "archs": archs, "ptx": a.ptx, "cuda": cuda_ver,
             "driver_min": DRIVER_MIN, "targets": ["mantissa"], "date": time.strftime("%Y-%m-%d %H:%M")}
    (build / "MANTISSA-BUILD.json").write_text(json.dumps(stamp, indent=1), encoding="utf-8")
    if a.vision:
        vbin = dist / "build-vision" / "bin"
        vbin.mkdir(parents=True)
        shutil.copy2(a.vision, vbin / "mantissa-vision.exe")
        (dist / "build-vision" / "MANTISSA-BUILD.json").write_text(
            json.dumps({"prebuilt": a.version, "archs": archs, "backend": "cuda"}, indent=1), encoding="utf-8")

    # the setup, the server, the tools and what they read
    shutil.copytree(REPO / "serve", dist / "serve", ignore=SKIP)
    shutil.copytree(REPO / "tools", dist / "tools", ignore=SKIP)
    shutil.copytree(REPO / "docs", dist / "docs")
    for f in ("mantissa.py", "setup.py", "VERSION", "LICENSE", "README.md"):
        shutil.copy2(REPO / f, dist / f)
    llama = Path(a.llama)
    tp = dist / "third_party"
    shutil.copytree(llama / "gguf-py", tp / "llama.cpp" / "gguf-py", ignore=SKIP)
    shutil.copy2(llama / "LICENSE", tp / "llama.cpp" / "LICENSE")
    shutil.copytree(REPO / "third_party" / "wheels", tp / "wheels")
    shutil.copy2(HERE / "mantissa_app.py", dist / "mantissa_app.py")
    (dist / "START-MANTISSA.bat").write_bytes(crlf((HERE / "START-MANTISSA-APP.bat").read_text(encoding="utf-8")))
    icon(dist / "mantissa.ico")

    # the Python: embeddable CPython, its ._pth extended with site-packages and the folder above (mantissa.py, serve)
    py = dist / "python"
    if a.python_dir:
        shutil.copytree(a.python_dir, py)
    else:
        IK2.embeddable_python(py)
    pth = IK2.find_one(py, "python*._pth")
    lines = [ln for ln in pth.read_text(encoding="utf-8").splitlines() if ln.strip() and ln.strip() != "#import site"]
    lines += ["Lib\\site-packages", "..", "import site"]
    pth.write_text("\r\n".join(lines) + "\r\n", encoding="utf-8")
    site = py / "Lib" / "site-packages"
    site.mkdir(parents=True, exist_ok=True)
    wheels = REPO / "third_party" / "wheels"
    textual = max(wheels.glob("textual-*.whl")).name.split("-")[1]   # (the version mantissa.setup_screen looks for)
    subprocess.check_call([sys.executable, "-m", "pip", "install", "--quiet", "--disable-pip-version-check",
                           "--no-compile", "--only-binary=:all:", "--platform", "win_amd64", "--python-version",
                           IK2.PYTHON.rsplit(".", 1)[0], "--implementation", "cp", "--target", str(site),
                           "--find-links", str(wheels), *PACKAGES, f"textual=={textual}"])
    # S.pip_install's record: the setup finds them installed and installs nothing (there is no pip here)
    (py / ".strata-pip.json").write_text(json.dumps(sorted(PACKAGES), indent=0), encoding="utf-8")

    (dist / "RELEASE").write_text(f"{a.version} (commit {commit})\n", encoding="utf-8")
    (dist / "README-WINDOWS.txt").write_bytes(crlf(README.format(driver=DRIVER_MIN, version=a.version, commit=commit)))
    (dist / "THIRD-PARTY.txt").write_bytes(crlf(THIRD_PARTY.format(cuda=cuda_ver or "(unknown version)",
                                                                   python=IK2.PYTHON)))
    size = sum(p.stat().st_size for p in dist.rglob("*") if p.is_file())
    print(f"{dist}: {size / 2**20:.0f} MiB", flush=True)
    if a.no_zip:
        return 0

    zpath = out / ZIP
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for p in sorted(dist.rglob("*")):
            if p.is_file():
                z.write(p, Path(NAME) / p.relative_to(dist))
    h = sha256_file(zpath)
    (out / f"{ZIP}.sha256").write_text(f"{h}  {ZIP}\n", encoding="utf-8")
    print(f"{ZIP}: {zpath.stat().st_size / 2**20:.0f} MiB, sha256 {h}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
