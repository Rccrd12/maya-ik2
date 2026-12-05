# Changelog

Every release is on GitHub (Releases) with these notes. Update: the dashboard's Settings › About and updates, or
`git pull`, then `./mantissa.sh` (Windows: `START-MANTISSA.bat`) - it recompiles only what changed and starts; the model is
not downloaded again.

This log starts again at the separation from Project Maya. The releases before it, and their notes, are in this
repository's git history and on Project Maya's releases page.

## Unreleased

**The project is now Mantissa.** Every name with "maya" in it is renamed: `./mantissa.sh` and `START-MANTISSA.bat`
(`mantissa.py`), the engines `mantissa` (Qwen4) and `mantissa-ik2` (Inkling), the image encoder `mantissa-vision`,
the settings `MANTISSA_*`, the configs `mantissa-<model>.json`. The old names still work for now, so nothing has to
change on update:

- `./maya.sh`, `START-MAYA.bat` and `maya.py` start the renamed ones; `serve/server.py --engine maya` still works.
- A `MAYA_X` setting (environment, a config's `"env"`, `cmake -DMAYA_X=...`) counts as `MANTISSA_X` when that one is
  not set.
- A config from before (`maya-<model>.json`) is still found, and one that names `build/maya` or `build/maya-ik2`
  runs the renamed engine once it is built. The first start after updating builds the engine again (its name changed).
- Models in `Maya-data/models` stay where they are; the dashboard keeps its chats and settings from before.

**Mantissa for Windows: one installer.** Every release now has `Mantissa-Setup.exe`: Qwen4-35B-A3B's engine and the
image encoder already compiled (RTX 20, 30, 40 and 50 series), a Python of its own, and "Mantissa" in the Start menu.
No CUDA toolkit, Visual Studio, Python or Git to install, only the NVIDIA driver 580 or newer. The first start runs the
usual setup without the build (the PC, the context, the model found on the PC or downloaded after asking, its pack),
then the chat opens in the browser; a second start while it runs just opens the page. The release holds that file
alone. `mantissa.py` treats an engine whose `build/MANTISSA-BUILD.json` says `"prebuilt"` as installed:
it asks for no toolkit, compiler or CMake and never compiles. New versions install from the page: a note in the bottom right corner
says one is out, and Update downloads its installer (checked against its sha256), closes Mantissa, installs it with no
window and opens Mantissa again; the page reloads by itself.

The engine now holds only what runs here: Inkling (Inkling 2 Mini and Inkling-2-Small, on `mantissa-ik2`) and
Qwen4-35B-A3B (on `mantissa`, with its 2-bit MTP drafter).

- **Removed:** the engines, setup paths, tools, tests and docs of GLM-5.3 and GLM-5.3-Flash, DeepSeek-V4.1-Flash,
  MiniMax-M3.1-Flash, Hy4-Flash and Qwen3.8-Flash-Next (CYBER-FROST and UD-IQ2_XS); the AMD (HIP), Apple (Metal) and
  EXL3 paths; the Docker recipe and the old quant toolchains.
- **The setup** sets up Qwen4-35B-A3B on NVIDIA GPUs from Volta on; `--backend` is gone (CUDA only).
- **The Qwen4 pack** is built again on the first start after updating (a few minutes): its tools changed. The expert
  profile is now written for the model's own 40 x 256 layout.
- **`--bench`** reads its prompts from the rewritten docs, so its prompt-reading numbers are not comparable with
  an earlier version's.
- **Docs** are rewritten for the two models: [docs/MODELS.md](docs/MODELS.md), [docs/SETUP.md](docs/SETUP.md),
  [docs/SETTINGS.md](docs/SETTINGS.md).
