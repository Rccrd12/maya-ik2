# Changelog

Every release is on GitHub (Releases) with these notes. Update: the dashboard's Settings › About and updates, or
`git pull`, then `./mantissa.sh` (Windows: `START-MANTISSA.bat`) - it recompiles only what changed and starts; the model is
not downloaded again.

This log starts again at the separation from Project Maya. The releases before it, and their notes, are in this
repository's git history and on Project Maya's releases page.

## Unreleased

**The setup finds a model you already have.** Before it downloads Qwen4-35B-A3B (any of its quants), it looks for its files on the PC as
Lumo looks for Inkling's: Hugging Face's cache (Unsloth Studio's too), LM Studio's models folders, then every drive -
Downloads, Desktop or any other folder - by the file's name or its exact size, leaving out Windows' and programs'
folders (a few minutes at most; `--no-search` skips it). What it finds is checked against the published sha256 and used
where it is: hard-linked into the model folder (one copy on the disk), linked to from another drive, or copied after a
yes. A file of the same name that is another upload of it is named, and the published one is downloaded.

- **`--import-model`** takes files as well as folders, several at once (Lumo passes the files it found), recognises
  Inkling 2 Mini (by its name and GGUF header: no revision of it is pinned) and Qwen's vision tower, and links the
  files instead of moving them: the app or folder they came from keeps them.
- **The Windows release of Inkling 2 Mini** (`START-MANTISSA-IK2.bat`) looks for the model in the same places before
  it downloads it, also where Lumo found it, and uses it where it is.

**Qwen4-35B-A3B in any of unsloth's Q3 and Q4 GGUFs.** Besides UD-Q4_K_S, the setup now offers UD-IQ3_XXS, UD-IQ3_S,
UD-Q3_K_XL, UD-IQ4_XS, UD-IQ4_NL, UD-Q4_K_M and UD-Q4_K_XL: 28.7 to 36.2 GB, with 13.2 to 19.9 GiB of experts in RAM
([docs/MODELS.md](docs/MODELS.md#qwen4-35b-a3b)).

- **The setup asks which one**, and recommends the largest whose experts leave about 13 GiB of the RAM free, less
  the experts a GPU larger than 8 GB caches in VRAM (8 GB + 32 GB: UD-Q4_K_S, as before; 6 GB + 32 GB: UD-IQ4_XS;
  16 GB + 32 GB: UD-Q4_K_XL; 24 GB of RAM or less: UD-IQ3_XXS). `--qwen-quant` or `--model` names one without asking
  (`qwen4-35b-iq3_xxs` ... `qwen4-35b-q4_k_xl`; `qwen4-35b` is still UD-Q4_K_S). The Models page lists all eight.
- **The n-gram table is downloaded once:** it is the same 11.5 GB file in every quant, so a second quant hard-links
  it from the first one's folder and downloads only its own weights.
- **The engine** reads a token embedding stored in Q5_K (UD-IQ3_S, UD-IQ4_XS and UD-Q4_K_M), as well as Q4_K, Q6_K
  and Q8_0 (`embed_supported()`; test: `embed_kquant_parity`). Every other tensor type in these files already had a
  kernel; [bench/qwen4-quants.md](bench/qwen4-quants.md) lists them layer by layer.
- Only UD-Q4_K_S is measured so far; the others' speeds come next.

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
