# The models

Two model families run here, each on an engine built for it. This page has each one's files, what they need and
what is special about it. Back to the [README](../README.md).

- [Qwen4-35B-A3B](#qwen4-35b-a3b)
- [Inkling 2 Mini](#inkling-2-mini)
- [Inkling-2-Small (by hand, for now)](#inkling-2-small-by-hand-for-now)

## Qwen4-35B-A3B

**[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)** (Qwen; 35B parameters, 3B active, Apache 2.0) runs on
the `mantissa` engine, from unsloth's GGUF as it is: the setup downloads it, checks each file's sha256 and indexes it in
place (`tools/iq_pack.py`), so nothing is converted or copied.

| Files | Size | Runs on |
| --- | --- | --- |
| [unsloth's UD-Q4_K_S](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) (IQ4_XS / Q4_K experts, Q5_K down) | 34.2 GB in two files: the weights with the MTP block (22.7 GB) and the per-layer n-gram table (11.5 GB) | NVIDIA from Volta (V100) on, Linux and Windows. Made for one 8 GB GPU in a PC with 32 GB of RAM; 6 GB and more work (measured on 8 GB acting as 6: decode 41-48 tok/s against 54-59, prompts ~800 tok/s against ~1,150-1,600); on 4 GB it does not start, Inkling 2 Mini runs there |

- **Experts:** 40 layers of 256, 8 a token. Their 18 GiB sit in RAM; the ones a conversation uses most stay in VRAM,
  and the rest are computed on the CPU or copied over PCIe, as the engine measures at start.
- **Drafting:** the model's own MTP block, built by the setup from the GGUF (`tools/mtp_from_gguf.py`, its experts
  requantized to 2 bits). Every draft is checked by the model, so the answer is the same with or without it.
- **Context:** 16K to 256K; by default 32K up to 6 GB of VRAM, 64K for 8-12 GB, 128K from 16 GB. The KV cache is INT8, and past a few percent of the VRAM it streams from
  pinned RAM.
- **Pictures:** the model's vision tower (`mmproj-F16.gguf`, 0.9 GB), read by `mantissa-vision` on the GPU only while a
  picture is encoded.
- **Thinking levels:** none, low, high and xhigh.
- **Measured:** on an RTX 5070 Laptop 8 GB with a Core Ultra 9 285H and 32 GB of RAM, 53-60 tok/s decoded and prompts
  read at about 1000 tok/s.

Set it up with `./mantissa.sh --setup` (`START-MANTISSA.bat --setup` on Windows). Its settings: [SETTINGS.md](SETTINGS.md#qwen4-35b-a3b).

## Inkling 2 Mini

**[Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)** (thinkingmachines; a 26B looped MoE,
Apache 2.0) runs on the `mantissa-ik2` engine, from [unsloth's GGUFs](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF)
as they are. Both the original `inkling2` layout and the `inkling2_loop` layout load, and give the same tokens.

| Files | Size | Runs on |
| --- | --- | --- |
| unsloth's UD-Q4_K_XL | 17.6 GB | NVIDIA from Ampere (`sm_80`) on, Linux and Windows; 24 GB of VRAM for every expert, or 8 GB and up with the experts in RAM |

The engine picks its settings at load (`IK2_AUTO`), so a model file and a context size are all it needs. The guide,
with the speeds measured on 8 to 24 GB: [INKLING2-MINI.md](INKLING2-MINI.md). The Windows download in the
[releases](https://github.com/Rccrd12/mantissa/releases/latest) runs it with no build.

- **Thinking levels:** none, low, medium, high and xhigh.

## Inkling-2-Small (by hand, for now)

**[Inkling-2-Small](https://huggingface.co/thinkingmachines/Inkling-2-Small)** (thinkingmachines; 594 B, ~17 B active,
Apache 2.0) runs on the same `mantissa-ik2` engine, from unsloth's GGUFs as they are - not from the setup yet: a
tokenizer folder and a run config by hand, then `serve/server.py` ([INKLING2.md](INKLING2.md) section 6).

| Files | Size | Runs on |
| --- | --- | --- |
| [unsloth's UD-Q4_K_XL](https://huggingface.co/unsloth/Inkling-2-Small-GGUF) (NVFP4 experts, layers 0-39) | 330 GiB; the experts ~323 GiB of pinned RAM | NVIDIA, Ampere on (CUDA), Linux; one or two GPUs. Run on H200 (35 tok/s) and RTX PRO 6000 (22; two: 42) |
| unsloth's UD-Q3_K_XL (IQ3_XXS / IQ4_XS experts) | 266 GiB; ~260 GiB of pinned RAM | the same; H200: 44.6 tok/s |

Text only, one request at a time. Its engine settings: [SETTINGS.md](SETTINGS.md#inkling-2-small).
