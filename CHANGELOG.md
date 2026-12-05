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

Qwen4-35B-A3B on smaller cards:

- **The setup chooses by the card's VRAM** the context (32K under 7 GiB, 64K up to 14.5 GiB, 128K above), the VRAM
  kept free (`--vram-reserve-mib`: 900 MiB on 6 GB cards, 1200 above) and the prompt chunk (`--prefill auto` up to
  12 GB: on 8 GB an 8192-token prompt read 27-31% faster than in chunks of 2048; 2048 from 16 GB, not measured). A config from before with the old default reserve 1200 gets the new one; a reserve set by hand stays.
  `--vram-reserve-mib` on the command line is now applied (it was read and ignored).
- **A GPU under 5.5 GiB:** the setup stops before anything is built and points to Inkling 2 Mini. Qwen4 does not
  start there (an 8 GB card acting as a 4 GB one: its fixed weights took the VRAM, the head found none).
- **The engine on a small card:** the server's prompt chunk is halved until its buffers fit the free VRAM (the start
  failed before), and so is `generate`'s, no bigger than the prompt (a 300-token prompt with a cache too small to
  lend stopped with "device buffers ... do not fit"); with no expert cache the adaptive tier stays off (it crashed) and the prompt path no longer asks
  for 1.5 GiB. When the weights do not fit, the message says how much VRAM was free.
  After a prompt that ran out of VRAM the next conversation no longer stops the engine (CUDA's error from the failed
  allocation was left set; the engine's exit then hung, 34 minutes in a field test).
- **A small expert cache lends the prompt more:** it keeps an eighth of its slots (at most 128, as before) and
  `--prefill auto` also tries chunks of 768 and 1536. A 6 GB card (318 slots) read prompts in chunks of 512 at
  491-523 tok/s; now in chunks of 1024 at 784-817 (measured on 8 GB acting as 6). 8 GB and up choose as before.
- **`tools/tier_bench.py`** measures the 8 and 6 GB rows (or any other) on one 8 GB card (`MANTISSA_BALLAST_MIB` holds the rest
  of the VRAM), and with `--ram-gib 16` in a 16 GB PC.
