# The models

Two model families run here, each on an engine built for it. This page has each one's files, what they need and
what is special about it. Back to the [README](../README.md). The full guide of each model, with its benchmarks:
[Qwen4-35B-A3B](models/qwen4-35b-a3b.md), [Inkling 2 Mini](models/inkling-2-mini.md).

- [Qwen4-35B-A3B](#qwen4-35b-a3b)
- [Inkling 2 Mini](#inkling-2-mini)
- [Inkling-2-Small (by hand, for now)](#inkling-2-small-by-hand-for-now)

## Qwen4-35B-A3B

**[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)** (Qwen; 35B parameters, 3B active, Apache 2.0) runs on
the `mantissa` engine, from [unsloth's GGUFs](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) as they are: the setup
downloads one, checks each file's sha256 and indexes it in place (`tools/iq_pack.py`), so nothing is converted or copied.

Any of unsloth's eight Q3 and Q4 quants runs. Each is two files: the weights with the MTP block, which differ, and
the per-layer n-gram table (11.5 GB, IQ4_NL), which is the same file in all eight, so a second quant downloads only its
first file. The setup asks which one and recommends the largest whose experts leave about 13 GiB of the RAM free with an
8 GB GPU; a GPU with more VRAM caches more experts there (its VRAM less ~3.3 GiB for the engine and ~1.2 GiB for the
desktop), which the RAM no longer holds, and a smaller one fewer (8 GB + 32 GB: UD-Q4_K_S; 6 GB + 32 GB: UD-IQ4_XS;
4 GB + 32 GB: UD-Q3_K_XL; 16 GB + 32 GB: UD-Q4_K_XL; 24 GB of RAM or less: UD-IQ3_XXS); `--qwen-quant` (or `--model`) names one without asking.

| `--qwen-quant` | Files | Download | Experts in RAM |
| --- | --- | ---: | ---: |
| `qwen4-35b-iq3_xxs` | UD-IQ3_XXS: IQ3_XXS / IQ3_S / IQ4_XS experts, IQ3_S / Q4_K / IQ4_XS down | 28.7 GB | 13.2 GiB |
| `qwen4-35b-iq3_s` | UD-IQ3_S: IQ3_XXS / IQ3_S / IQ4_XS experts, IQ3_S / IQ4_XS / Q4_K down | 29.8 GB | 14.5 GiB |
| `qwen4-35b-q3_k_xl` | UD-Q3_K_XL: IQ3_S / IQ4_XS experts, Q4_K down | 30.9 GB | 15.0 GiB |
| `qwen4-35b-iq4_xs` | UD-IQ4_XS: IQ4_XS experts, Q4_K down | 32.0 GB | 16.2 GiB |
| `qwen4-35b-iq4_nl` | UD-IQ4_NL: IQ4_XS / Q4_K experts, Q4_K / Q5_K down | 33.1 GB | 17.0 GiB |
| `qwen4-35b` | **UD-Q4_K_S** (measured below): IQ4_XS / Q4_K experts, Q5_K down | 34.2 GB | 18.0 GiB |
| `qwen4-35b-q4_k_m` | UD-Q4_K_M: IQ4_XS / Q4_K / Q5_K experts, Q5_K / Q6_K down | 35.2 GB | 18.8 GiB |
| `qwen4-35b-q4_k_xl` | UD-Q4_K_XL: Q4_K / Q5_K experts, Q5_K / Q6_K down | 36.2 GB | 19.9 GiB |

All run on NVIDIA from Volta (V100) on, Linux and Windows, made for one 8 GB GPU; with it, the RAM they need is about
the experts plus 13 GiB. The tensor types of every file, layer by layer, are in
[bench/qwen4-quants.md](../bench/qwen4-quants.md).

- **Experts:** 40 layers of 256, 8 a token. They sit in RAM (18 GiB in UD-Q4_K_S); the ones a conversation uses most stay in VRAM,
  and the rest are computed on the CPU or copied over PCIe, as the engine measures at start.
- **Drafting:** the model's own MTP block, built by the setup from the GGUF (`tools/mtp_from_gguf.py`, its experts
  requantized to 2 bits). Every draft is checked by the model, so the answer is the same with or without it.
- **Context:** 16K to 256K; 64K by default. The KV cache is INT8, and past a few percent of the VRAM it streams from
  pinned RAM.
- **Pictures:** the model's vision tower (`mmproj-F16.gguf`, 0.9 GB), read by `mantissa-vision` on the GPU only while a
  picture is encoded.
- **Thinking levels:** none, low, high and xhigh.
- **Measured** (UD-Q4_K_S): on an RTX 5070 Laptop 8 GB with a Core Ultra 9 285H and 32 GB of RAM, 54-62 tok/s decoded
  (depending on the prompt) and prompts read at about 900-1,200 tok/s; against other engines in
  [the Qwen4 guide](models/qwen4-35b-a3b.md#against-other-engines). The other quants are new here and not measured yet.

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
