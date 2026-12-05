# Windows releases

`.github/workflows/windows-release.yml` builds two things on GitHub's Windows runners, with NVIDIA's redistributable
CUDA (`fetch_cuda.py`: nvcc, the runtime and cuBLAS from NVIDIA's archives, no installer, SHA-256 checked).

## Mantissa for Windows: Mantissa-Setup.exe

The app a new user installs: Qwen4-35B-A3B's engine and the image encoder compiled, the setup, the server and the
web page, and a Python of its own. A PC needs only the NVIDIA driver (580 or newer).

* The workflow's `engine` job compiles `mantissa.exe` with `STRATA_PORTABLE=ON` (ggml's CPU code for any AVX2 CPU, the
  AVX-512 kernels picked at run time, the MSVC runtime linked in) for sm_75, 80, 86, 89 and 120 (PTX of 120 for newer
  cards); the `vision` job compiles `mantissa-vision.exe` (llama.cpp's mtmd with ggml-cuda, `tools/vision`) for the same.
* `package_app.py`: the folder `dist/Mantissa`, laid out as a source checkout so `mantissa.py` runs from it unchanged -
  `build/` (the engine, cuBLAS, the CUDA runtime, `MANTISSA-BUILD.json` saying `"prebuilt"`), `build-vision/`,
  `python/` (the embeddable CPython 3.12 with the setup's packages and Textual), `serve/`, `tools/`, `docs/`,
  llama.cpp's `gguf-py`, `START-MANTISSA.bat` (from `START-MANTISSA-APP.bat`), `mantissa_app.py`, `mantissa.ico` - and
  the same folder as `Mantissa-Windows-portable.zip` (an artifact of the workflow's run, not in the release).
* With `"prebuilt"` in `build/MANTISSA-BUILD.json`, `mantissa.py` (`prebuilt()`) asks for no CUDA toolkit, compiler or
  CMake: it checks that the GPU is one the engine was compiled for and the driver, and never compiles. The rest of the
  setup is the source's own: the context, the model found on the PC or downloaded after asking, the pack, the config,
  the page opened in the browser when the model is ready.
* `mantissa_app.py`: what the Start menu's "Mantissa" runs. A second start while Mantissa runs only opens the page.
* Updates: the page shows a note in the bottom right corner when a release is out (`announceUpdate`, serve/web/server.js).
  Its Update has the server download the release's `Mantissa-Setup.exe` and check it against its `.sha256`
  (`serve/update.py`, `_update_app`), note it in `.mantissa-update.json` and end; `mantissa_app.py` then starts a
  PowerShell with no window that waits for every program of the folder to end, runs the installer with `/VERYSILENT`
  and starts `START-MANTISSA.bat --after-update`. The release's tag must match `VERSION` (the workflow checks).
* `mantissa.iss`: `Mantissa-Setup.exe` (Inno Setup 6, per-user, no admin) into `%LOCALAPPDATA%\Programs\Mantissa`:
  the Start menu entries (Mantissa, set up again, check this PC, speed test), an optional desktop shortcut, a warning
  when no NVIDIA GPU answers. An update installs over the last one and keeps the configs and the models
  (`Mantissa-data\models` beside the folder); uninstalling asks before deleting the models.
* The installer and the programs are not code-signed (SmartScreen warns once). Signing needs a certificate: the
  workflow would sign `Mantissa-Setup.exe` and the programs in it before the release step.

## Inkling 2 Mini: the prebuilt mantissa-ik2 zip

`.github/workflows/windows-release.yml` builds `mantissa-ik2.exe` on a GitHub Windows runner and packs it with what it
needs, so a tester with an NVIDIA RTX 30 / 40 / 50 (or A100 / L4) and driver 580+ only extracts a zip and
double-clicks `START-MANTISSA-IK2.bat`.

* `fetch_cuda.py`: nvcc, the runtime and cuBLAS from NVIDIA's redistributable archives (no installer), SHA-256 checked.
* `package.py`: the zip - `bin/` (the exe, `cublas64_*.dll`, `cublasLt64_*.dll`; cudart is static), `python/` (the
  embeddable CPython 3.12 with the server's packages), `serve/`, `tools/`, `mantissa.py`, `setup.py`, the starter.
* `mantissa_start.py` + `START-MANTISSA-IK2.bat`: the starter. Checks the GPU (compute 8.0+), the driver (580+), RAM and
  disk; asks before downloading `Inkling-2-Mini-UD-Q4_K_XL.gguf` into `models\`; writes the tokenizer; starts
  `serve/server.py` on `http://127.0.0.1:18000/v1` with the model and the context only (plug and play picks the rest).
  `--model <path>` uses a GGUF already on the PC.
* `mantissa-ik2.iss`: the same folder as a per-user installer (Inno Setup 6, no admin): `%LOCALAPPDATA%\Programs\Inkling 2 Mini`,
  a Start menu entry that runs the starter, an optional desktop shortcut; uninstalling removes the downloaded model too.

## A release

Push a tag `v*` (for example `v1.2.0`: the dashboard's update check reads plain `vX.Y.Z` tags). The workflow builds both, and makes a **draft** release
with `Mantissa-Setup.exe` and its `.sha256` alone (the portable zip and Inkling's zip and installer stay the run's
artifacts); read it and press Publish. Or, without pushing a tag: "Run workflow" on the Actions page with `release_tag` set does the
same (the tag is made at that commit when the draft is published). A pull request that changes these files, or "Run
workflow" with `release_tag` empty, builds the same files as an artifact only.
