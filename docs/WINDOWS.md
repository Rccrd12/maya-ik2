# Mantissa on Windows

Back to the [README](../README.md).

## The app: Mantissa-Setup.exe

The quickest way: **[Mantissa-Setup.exe](https://github.com/Rccrd12/mantissa/releases/latest/download/Mantissa-Setup.exe)** from the latest release. It installs Mantissa for your user (into
`%LOCALAPPDATA%\Programs\Mantissa`, no admin) with Qwen4-35B-A3B's engine and the image encoder already compiled for
the RTX 20, 30, 40 and 50 series, and a Python of its own: no CUDA toolkit, Visual Studio, Python or Git to install.
It needs the NVIDIA driver 580 or newer, 8 GB of VRAM or more and 32 GB of RAM.

* **Mantissa** in the Start menu runs the same setup and dashboard as `START-MANTISSA.bat` from the source, minus the
  build: the first start checks the PC, asks for the context length, finds the model on the PC or downloads it after
  asking, builds its index, then opens the page in the browser. Later starts load the model straight away. Starting
  it while it's already running just opens the page.
* **Mantissa - set up again** asks the setup's questions again; **check this PC** and **speed test** are the
  `--check` and `--bench` of the source.
* The models go into `Mantissa-data\models` beside the install folder (pick another drive on the installer's folder
  page). A newer `Mantissa-Setup.exe` installs over the old one and keeps them, and the configs; uninstalling asks
  before deleting them.
* **Updates happen in the app.** When a new version is out, a note in the page's bottom right corner says so;
  **Update** downloads it while you keep chatting, then Mantissa closes, installs it silently (no installer
  window, no admin) and opens again by itself, and the page reloads.
* The installer isn't code-signed yet: SmartScreen may show "Windows protected your PC" (**More info**, then
  **Run anyway**).

How it's built: `.github/workflows/windows-release.yml` and [packaging/windows](../packaging/windows/README.md).

## From the source

The same installer sets Mantissa up natively on Windows 10/11 (64-bit), and the engine and the image encoder
compile there with Visual Studio 2022 and CUDA 12.8 (CUDA 13 works for RTX 20 and newer). Qwen4-35B-A3B and
Inkling 2 Mini are run every day on Windows 11 with an 8 GB RTX 5070 Laptop. Tell us how it runs on yours.

1. Install once:
   - The NVIDIA driver and [CUDA Toolkit 12.8](https://developer.nvidia.com/cuda-12-8-0-download-archive).
     CUDA 13 also works for RTX 20 and newer; V100 needs CUDA 12.x. The CUDA version shown by `nvidia-smi` is the
     driver's capability, not proof that the toolkit (`nvcc`) is installed.
   - [Visual Studio **2022** Build Tools](https://aka.ms/vs/17/release/vs_BuildTools.exe), with
     **Desktop development with C++**, **MSVC v143 - VS 2022 C++ x64/x86 build tools** and a **Windows 10 or 11 SDK**.
     The full Visual Studio IDE is optional. **VS 2026 Build Tools work too with CUDA 13.2 or newer** - which
     Visual Studio a CUDA release supports is in its installation guide ([13.2 onward list VS 2026's MSVC 195x](
     https://docs.nvidia.com/cuda/cuda-installation-guide-microsoft-windows/index.html), 13.1 and every 12.x stop
     at VS 2022); with a CUDA 12.x toolkit, 2026 alone does not satisfy the installer's check;
     2022 can be installed alongside it.
   - **64-bit Python 3.10+**, for example `winget install -e --id Python.Python.3.12 --scope user`.
   - [Git for Windows](https://git-scm.com/download/win) to clone and update the repository, or download and extract
     its source zip instead.
2. Open a **new PowerShell or Command Prompt** after installing the prerequisites. Clone the repository (or open
   the extracted folder), then check the PC:

   ```powershell
   git clone https://github.com/Rccrd12/mantissa.git
   cd mantissa
   .\START-MANTISSA.bat --check
   ```

   `--check` reports the GPUs, toolkit, compiler, RAM and page file without downloading the model or building the
   engine. Mantissa finds Visual Studio's compiler environment itself; a Developer Command Prompt is not needed.
3. Start the setup, putting the model on an NVMe SSD with enough [free space](MODELS.md#qwen4-35b-a3b) for the model (34.2 GB).
   Change the drive and folder to suit your PC:

   ```powershell
   .\START-MANTISSA.bat --setup --models-dir "D:\Mantissa-models"
   ```

   Choose the model and context when asked. The launcher creates its own `.venv`; setup installs its Python
   packages, CMake and Ninja there, builds the engine, and asks before downloading the model. Later, run
   `.\START-MANTISSA.bat` (or double-click it) to start the installed model, then open `http://127.0.0.1:8080`.
   All `./mantissa.sh` options also work here; PowerShell needs the leading `.\`. Add `--plain` for plain-text setup.

- **Check the page-file size, even with "System managed" enabled.** Windows' GPU allocations and Mantissa's pinned
  RAM tier consume commit capacity (RAM + page file). A small page file can keep the RAM tier below the free RAM
  available, leaving more experts on the SSD. `--check` recommends roughly the selected GPUs' total VRAM plus
  9 GB of page-file capacity (about 57 GB for a 48 GB card). If it warns, set a custom size at least as large as it
  recommends, with enough free disk space: System > About > Advanced system settings > Performance > Settings >
  Advanced > Virtual memory. Restart Windows after changing it. "System managed" can remain too small on a
  large-RAM PC.
- **A GPU filled to the brim pages instead of failing.** Windows' driver moves GPU memory to system RAM when the card
  runs out, and decode then falls to a few tokens per second. The expert pool checks the free VRAM again once it is
  written (`--expert-cache auto`, the default), and the engine log says at start how much is free on each GPU
  (`LOW` below 256 MiB). If it warns, or
  answers slow down after the first one, add `"--vram-reserve-mib", "1500"` (say) to the config's `"args"`, or set up
  again with `--vram-reserve-mib 1500` ([Qwen4's settings](SETTINGS.md#qwen4-35b-a3b)).
- With several CUDA toolkits installed, setup chooses the newest compatible one. To select one explicitly, add
  `--nvcc "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin\nvcc.exe"` to the setup command.
- After setup, `.\START-MANTISSA.bat --calibrate --no-start` measures whether the MTP drafter makes answers faster on
  your PC (stop a running server first). See [Tuning](SETTINGS.md) for the other settings, and `--bench` / `--report`
  ([SETUP.md](SETUP.md#options)) when something goes wrong.
- Not WSL2: WSL2's GPU driver pins only about 1 GB of RAM, and Mantissa pins tens of GB. Run
  `START-MANTISSA.bat` in Windows itself.
- A Tesla V100 runs Qwen4 too, built with CUDA 12.x; Inkling needs an RTX 30 / A100 or newer.
