# Inkling 2 Mini on Mantissa: the full guide

[Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (Thinking Machines; a 26B looped MoE, Apache 2.0) runs on Mantissa's `mantissa-ik2` engine, from [Unsloth's GGUF](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) as it is. On an 8 GB laptop GPU it decodes at 35–40 tok/s with a 128K context, about twice the best llama.cpp setup found, and it picks its own settings for the card it finds.

Back to the [README](../../README.md) · the other model: [Qwen4-35B-A3B](qwen4-35b-a3b.md) · the 24 GB path, the kernels and the model's arithmetic: [INKLING2-MINI.md](../INKLING2-MINI.md) and [INKLING2.md](../INKLING2.md)

- [At a glance](#at-a-glance-where-it-wins-where-it-doesnt-and-why)
- [Why this exists](#why-this-exists)
- [Benchmarks](#benchmarks)
- [Quick start](#quick-start)
- [How it fits in 8 GB](#how-it-fits-in-8-gb)
- [On a 24 GB card](#on-a-24-gb-card)
- [Limits](#limits)

<p align="center"><img src="../../assets/inkling2-mini-8gb-bench.svg" alt="On an RTX 5070 Laptop 8 GB with a 128K context, mantissa-ik2 decodes Inkling 2 Mini at 34 to 40 tok/s after a 5,500-token prompt, against 19.9 and 18.3 for llama.cpp with the best expert offload found (Q3 and Q4), 14.1 for the original engine and 7 to 8 for Unsloth Studio automatic settings. It reads a 37K-token prompt in 33 to 37 s, against 38.5 and 42.1 s for tuned llama.cpp and 2 min 05 s for Unsloth Studio automatic settings." width="860"></p>

## At a glance: where it wins, where it doesn't, and why

| Where | Result | Why |
|---|---|---|
| **8 GB laptop, decode, 128K context** | 35–40 tok/s against 17–20 for llama.cpp with the best expert offload found (Q3 or Q4) and 7–8 for Unsloth Studio's automatic settings | The experts stay in RAM with a VRAM cache of the ones in use; the experts that miss it are computed on the CPU instead of being copied over PCIe; a whole token is one CUDA graph |
| **8 GB laptop, reading a long prompt** | Faster than tuned llama.cpp: a 37K-token prompt in 33–37 s against 38.5 s (Q3) and 42.1 s (Q4). | Big lent chunks; the next layer's experts are copied while the GPU computes the current one; during a prompt the cache keeps the looped layers' experts first |
| **16 and 12 GB, same file** (L4) | The fastest of the engines measured: 42.2 and 37.0 tok/s, 1.5–1.7× Strata on the same file | Same mechanism: the cache holds most of what the text uses, the CPU computes the rest at the same time |
| **24 GB** | A tie with the original engine (47.2 against 46.7) | Nothing new here: every expert fits in VRAM, the original engine's path |
| **12, 8 and 6 GB against Strata's own packs** | Ties (37.0 / 25.4 / 16.4 against 35.7 / 24.8 / 17.0); Strata is faster with only 4 CPU cores (24.8 against 20.8) | Strata's SQ-10 pack is a different, smaller quantization (10.5 GB against 17.6), so less of it has to live outside the card |
| **Prompt reading on 6 GB** (L4) | Faster than the other engines measured: 893 tok/s against 678 for the original and 464 for Strata's pack | A small cache lends almost all of itself to the prompt, and each layer's experts run in groups: the next group is copied while the GPU computes the current one |
| **Prompt reading on 4 GB** (L4) | Still slower than the original engine: 375 against 679 tok/s, though the original decodes 2.4× slower there (5.8 against 14.1) | With 3.6 GiB free the cache is too small to lend the prompt big chunks |
| **Setup** | Give it the model and a context size | At load it measures free VRAM, the PCIe link and the CPU, picks the settings and prints them |

Not measured yet: real 4, 6, 12 and 16 GB cards (only a laptop and an L4 with VRAM held back), llama.cpp with tuned expert offload on the L4, Ollama, ik_llama.cpp.

<p align="center"><img src="../../assets/inkling2-mini-l4-engines.svg" alt="Out of the box, decode speed on one NVIDIA L4 with VRAM held back to act as 24, 16, 12, 8 and 6 GB cards. This engine: 47.2, 42.2, 37.0, 25.4, 16.4 tok/s. Original maya-inkling-mini as it starts: 46.7, 7.0, 11.4, 11.4, 5.9. Plain llama-server: 34.1, 9.7, 3.5, then does not start. Strata on the same GGUF: 32.8, 28.7, 22.3, 14.2, 9.5. Strata with its own smaller packs: 32.9, 32.0, 35.7, 24.8, 17.0." width="860"></p>

## Why this exists

Inkling 2 Mini is a 26B looped MoE: 14.7 GiB of experts, 128 per layer, 8 per token. On a card with 8 to 16 GB the usual answer is to push the experts to the CPU, and on an 8 GB laptop that means 17–22 tok/s in llama.cpp with the best expert offload found, depending on the quant and the context, and 7–8 with Unsloth Studio's automatic settings at 128K. The original engine had an 8 GB mode, but it needed a dozen hand-picked `IK2_*` settings, and the right ones depend on the card, the CPU, the PCIe link and what else is using the GPU.

This engine makes that path the default:

* **Plug and play (`IK2_AUTO`).** At load the engine measures the free VRAM, the host-to-GPU link and the CPU, and sets what it needs: the expert cache, the CPU lane, FP8 KV when the context needs it, Q8 dense weights, the chunk size and the thread count. It prints one line saying what it chose. Anything you set by hand wins, and `IK2_AUTO=0` turns it all off.
* **The cache follows the GPU's real free memory (`IK2_VRAM_FOLLOW`).** On Windows, a 4K monitor or a browser on the same GPU used to push the engine's buffers into system RAM without a word, and decode fell from ~40 to 10–25 tok/s. The cache now gives VRAM back and takes it again as the desktop needs it.
* **The context grows with the conversation (`IK2_KV_GROW`).** Memory backs only the KV rows the chat has reached, so asking for 128K doesn't shrink the expert cache from the first message.
* **Long prompts in big chunks, with the copies hidden.** A long prompt reads in lent chunks of up to 4,096 tokens instead of 512 (8,192 where about 7 GiB or more is free), the next layer's experts are copied while the GPU computes the current one, and during a prompt the cache evicts the layers that run once before the looped ones: 37K tokens in 33–37 s on the laptop. On 6 and 4 GB a small cache lends almost all of itself and runs each layer's experts in groups, the next group copied while the current one computes.
* **No crash mid-prompt at full VRAM.** Every kernel and cuBLAS workspace is set up at load, so a 128K prompt never needs new VRAM halfway through.
* **Down to 4 GB.** Where the card can't even hold one layer's 128 experts, the cache shrinks below that and a prompt runs each layer's experts in groups that fit: an 8 GB laptop made to act as a 4 GB card (VRAM taken away at start, not a real 4 GB card) still decodes at about 20 tok/s (19.8–21.8). A real 4 GB card would usually sit in a machine with a slower CPU and less RAM, and the experts still need ~16 GB of free RAM.
* **Unsloth's current GGUF.** Both the original `inkling2` layout and the `inkling2_loop` layout Unsloth switched to on 2026-11-23 load, and give the same tokens.

On a 24 GB card nothing changes: every expert stays in VRAM, as in the original engine (see [On a 24 GB card](#on-a-24-gb-card)).

## Benchmarks

### Same laptop, different engines

RTX 5070 Laptop 8 GB (PCIe 4.0), Intel Core Ultra 9 285H, 32 GB DDR5, Windows 11, driver 621.40, CUDA 13.5. Inkling 2 Mini, greedy, 512-token answers, a cold prompt every run, one engine at a time on an idle GPU, measured on 2026-12-02. The prompts are 53 tokens, 5,500 tokens (`docs/SETTINGS.md`) and 37,000 tokens of real source code, the same tokens for every engine. This engine ran plug and play (`--model` and `--max-context` only). llama.cpp is the `llama-server` b12858 that ships with Unsloth Studio, run two ways: Studio's automatic settings, and the best settings found by hand for 8 GB, which keep the experts of as many looped layers (6 to 17, each run three times per token) on the GPU as fit, with `-b 2048 -ub 2048`, a q8_0 KV cache and flash attention. The [exact commands](../../bench/inkling2-mini/README.md#llamacpp-commands) are in the bench notes. Tokens per second:

| Engine, 128K context | Quant | Decode, short prompt | 5,500-token prompt: read / decode | 37K-token prompt: read / decode |
|---|---|---:|---:|---:|
| **mantissa-ik2 (this engine)**, `main` | UD-Q4_K_XL | **39.6** | **1,004** / **34–40** | **1,066** (33–37 s) / **30.8** |
| llama.cpp, best settings found (experts of layers 6–10 on GPU) | UD-Q3_K_XL | 20.1 | 940 / 19.9 | 962 (38.5 s) / 18.2 |
| llama.cpp, best settings found (experts of layers 6–9 on GPU) | UD-Q4_K_XL | 17.1 | 851 / 18.3 | 880 (42.1 s) / 16.6 |
| Unsloth Studio, automatic (DSpark drafter on) | UD-Q4_K_XL | 7.4 | 228 / 7.0 | 297 (2 min 05 s) / 3.2 |
| Unsloth Studio, automatic, drafter off | UD-Q4_K_XL | 7.6 | 79 / 8.2 | not run |
| Unsloth Studio, automatic (DSpark drafter on) | UD-Q3_K_XL | 7.5 | 259 / 7.9 | 273 (2 min 15 s) / 3.7 |
| llama.cpp, its LRU expert cache forced on (`--moe-cache-mib auto`) | UD-Q4_K_XL | 9.8 | 280 / 9.0 | not run |

With a 16K context llama.cpp fits more experts on the card: the best settings decode at 22.4 / 20.1 tok/s (Q3, short / 5,500 prompt) and 21.7 / 20.5 (Q4), and read the 5,500-token prompt at 1,004 and 906 tok/s. Studio's automatic settings at 16K reach 14–16 tok/s, up to 19.9 after the 5,500-token prompt with the drafter (86% of its drafts accepted on Q3). This engine wasn't run at 16K: the rows above are its 128K numbers.

What it says:

* **Decode:** this engine is 1.9–2.3× llama.cpp's best settings at the same 128K context, 1.7–1.8× them at 16K, and about 5× Studio's automatic settings.
* **Reading prompts:** at the same 128K context this engine reads faster than tuned llama.cpp: 1,007–1,113 tok/s on the 37K prompt against 880–962, and 1,004 against 851–940 on the 5,500-token one. With a 16K context llama.cpp Q3 reads the 5,500-token prompt at 1,004 tok/s too: a tie.
* **How much a single run says:** runs of this engine gave 36.0–41.4 tok/s on the short prompt and 34.1–40.2 after the 5,500-token one, over the report's runs and a [second A/B](../../bench/inkling2-mini/README.md#a-second-ab-on-the-laptop). In daily use in Lumo, for example, a 5,264-token question was read in 6 s and answered at 40 tok/s. Read every laptop number as a range.

And with the 5,500-token prompt and a 128K context, against the engine this one started from:

| Engine | Settings | Prompt | Decode |
|---|---|---:|---:|
| **mantissa-ik2 (this engine)**, `main` | `--model` and `--max-context` only | 891–1,085 tok/s | 34.1–40.2 tok/s |
| [alesha-pro/maya-inkling-mini](https://github.com/alesha-pro/maya-inkling-mini) `main` (Maya v1.1.84) | built on the same laptop | 812 tok/s | 14.1 tok/s |

On this laptop the original ran 59% of the expert picks on the CPU, and decodes at about 40% of this engine's speed. More detail in the [bench notes](../../bench/inkling2-mini/README.md#against-upstream-and-against-the-hand-picked-settings).

The same laptop made to act as a smaller card (VRAM taken at start with `IK2_BALLAST_MIB`), plug and play, 128K context, 5,500-token prompt:

| Card | Free VRAM at load | Prompt | Decode |
|---|---:|---:|---:|
| 8 GB (the laptop as it is) | 6.84 GiB | 1,004 tok/s | 34–40 tok/s |
| ~6 GB | ~5.3 GiB | 241 tok/s | 27.4 tok/s |
| 4 GB | ~3.6 GiB | 269–288 tok/s | 19.8–21.8 tok/s |

These rows were measured on an earlier build: prompt reading at 6 and 4 GB is faster now (see the L4 numbers below), decode is the same. With 2.8 GiB free the engine doesn't start: the cache needs a floor next to the dense weights. On this laptop, run-to-run differences of ~10% are normal (temperature, power state, what Windows is doing); the 4 GB row is three runs, and more rows (5 GB, a 16K prompt) are in the [bench notes](../../bench/inkling2-mini/README.md#the-laptop-as-a-smaller-card). The original engine on an L4 made into a 4 GB card reads faster (679 tok/s) but decodes at 5.8 tok/s.

### Four engines on the same card, from 24 GB down to 4 GB

On a Colab NVIDIA L4 (23 GB, 6 cores / 12 vCPU), every engine got a 131K context, the same 5,500-token prompt and 512 tokens to write, with no drafter (except Strata's own pack, run at its factory settings, where Strata makes that choice itself). Smaller cards were made by having an outside process hold the rest of the VRAM, the same for every engine. Every engine started as a new user would start it, with no tuning: the original maya-inkling-mini with only `IK2_KV=fp8` (not its hand-picked 8 GB settings, which would do better below 24 GB), llama.cpp with only the model and the context. The first four columns load the same Unsloth `UD-Q4_K_XL` file (17.6 GB); the last is [Strata](https://huggingface.co/strata-engine/Inkling-2-Mini-Strata) with its own SQ pack for that card size (a different quantization: 19.4 GB at 24 GB, 10.5 GB from 12 GB down), at its factory settings. Decode in tok/s:

| Free VRAM | **This engine** (plug and play) | Original maya-inkling-mini | llama.cpp (default `llama-server`) | Strata, same GGUF | Strata, own SQ pack |
|---|---:|---:|---:|---:|---:|
| 24 GB (whole card) | **47.2** | 46.7 | 34.1 | 32.8 | 32.9 (SQ-20, 19.4 GB) |
| 16 GB | **42.2** | 7.0 | 9.7 | 28.7 | 32.0 (SQ-15, 14.3 GB) |
| 12 GB | **37.0** | 11.4 | 3.5 | 22.3 | 35.7 (SQ-10, 10.5 GB) |
| 8 GB | **25.4** | 11.4 | doesn't start | 14.2 | 24.8 (SQ-10) |
| 8 GB, 4 CPU cores | 20.8 | 6.6 | doesn't start | 12.4 | **24.8** (SQ-10) |
| 6 GB | 16.4 | 5.9 | doesn't start | 9.5 | **17.0** (SQ-10) |
| 4 GB | **14.1** | 5.8 | – | – | – |

This engine's column was measured on 2026-12-02 with the [L4 notebook](../../bench/inkling2-mini/colab-l4-main-refresh.ipynb), where the engine holds the VRAM back itself (`IK2_BALLAST_MIB`) instead of an outside process: the same free memory. The other columns are from 2026-12-01. With about 7 GiB or more free the engine now reads prompts in 8,192-token chunks, which can cost 3–9% of the decode shown in the 8, 12 and 16 GB rows, for prompts up to 55% faster.

What it says:

* **How much to trust small differences.** Runs of this engine on other days gave 46.3–47.3 / 41.1–41.8 / 35.7–36.3 / 24.5–25.4 tok/s against 47.2 / 42.2 / 37.0 / 25.4 here: differences under ~5% are ties.
* **On the same file, out of the box, this engine is ahead from 16 GB down**: 1.4× to 1.8× Strata, and 2× to 6× the original engine started without its 8 GB settings (its 16 GB result, lower than its 12 GB one, suggests those defaults just don’t suit that size; not investigated). At 24 GB it ties the original (47.2 against 46.7): both keep every expert in VRAM. llama.cpp's default settings don't fit a 131K context at 8 GB or less; tuned `-ot` / `--n-cpu-moe` offload would do better and isn't measured on the L4 yet (on the laptop, the best `-ot` settings found decode at 17–20 tok/s at 128K against this engine's 35–40).
* **Strata's own packs catch up on small cards.** At 12, 8 and 6 GB its 10.5 GB SQ-10 pack (a different, smaller quantization) decodes as fast as this engine on the 17.6 GB file (35.7 / 24.8 / 17.0 against 37.0 / 25.4 / 16.4: ties); with only 4 CPU cores it is faster (24.8 against 20.8): a pack that small leaves less for the CPU lane to do. This engine is ahead at 24 and 16 GB.
* **Prompt reading: ahead down to 6 GB, behind at 4 GB.** On the whole card this engine reads at 1,821 tok/s (the original 1,732, Strata 958–1,022, llama.cpp 633). From 16 to 8 GB it reads the same 5,500-token prompt at 1,392 tok/s with 7 GiB free and 1,622 with 10 GiB, against 728–1,060 for Strata's SQ packs. At 6 GB (5.0 GiB free) it reads at 893, against 464 for Strata's pack and ~680 for the original; at 4 GB at 375, against the original's 679. A 37K-token prompt at 6 GB reads at 980 tok/s.

Strata ran through its chat API and the two Inkling engines from the command line, which costs Strata a little. The L4 is a 72 W server card on a 6-core VM: real cards with the same VRAM and a desktop CPU should all do better, not only this engine. Full table with prompt speeds, versions and commits: [bench/inkling2-mini](../../bench/inkling2-mini/README.md#2-nvidia-l4-on-colab-four-engines).

**Still to measure.** [Magnitude](https://github.com/magnitudedev/magnitude) hasn't run: Inkling 2 Mini doesn't seem to be in its model catalog. Ollama, and llama.cpp with tuned expert offload on the L4, aren't measured yet. Numbers from other machines are welcome as a [Speed report](https://github.com/Rccrd12/mantissa/issues/new?template=speed_report.yml) or a PR.

### What plug and play picks, card by card (reproducible)

To see what plug and play does on cards other than the laptop, the [Colab notebook](../../bench/inkling2-mini/colab-plug-and-play.ipynb) runs the engine on an NVIDIA L4 and takes part of its VRAM at start (`IK2_BALLAST_MIB`), so the same machine acts as a 16, 12 or 8 GB card. Same 5,500-token prompt, 131K context, 512 tokens.

| Free VRAM at load (NVIDIA L4) | Expert path | Prompt | Decode |
|---|---|---:|---:|
| whole card (21.8 GiB) | every expert in VRAM | 1,165 tok/s | **46.3 tok/s** |
| ~16 GB | cache + CPU lane | 1,143 tok/s | 41.1 tok/s |
| ~12 GB | cache + CPU lane | 758 tok/s | 36.3 tok/s |
| ~8 GB | cache + CPU lane | 755 tok/s | 25.4 tok/s |
| ~8 GB, CPU lane off | cache | 759 tok/s | 19.0 tok/s |

The L4 is a 72 W server card with 300 GB/s of memory bandwidth, and a Colab VM has 6 CPU cores for the CPU lane. A desktop card with the same VRAM, or a better CPU, does better: the 8 GB laptop above beats the "~8 GB" L4 row by about 40%. Run the notebook on an L4 or A100 (a T4 is too old) in 30–40 minutes, most of it the build and the download. More detail, and how to benchmark your own machine, in [bench/inkling2-mini](../../bench/inkling2-mini/README.md).

## Quick start

### Download and run (Windows)

The [latest release](https://github.com/Rccrd12/mantissa/releases/latest) has the engine prebuilt, nothing to compile:

* `mantissa-ik2-windows-x64-<version>-setup.exe`: an installer for your user only, with an "Inkling 2 Mini" entry in the Start menu.
* `mantissa-ik2-windows-x64-<version>.zip`: extract it anywhere and double-click `START-MANTISSA-IK2.bat`.

Each comes with a `.sha256` to check the download. You need an NVIDIA RTX 30, 40 or 50 (or an A100 / L4) with 4 GB of VRAM or more (8 GB for the speeds above), driver 580 or newer, and 24 GB of RAM in all on cards under 24 GB. The first start asks before downloading the 17.6 GB GGUF; if you already have it, pass `--model <path>`. Then the server answers on `http://127.0.0.1:18000/v1` as model `inkling-2-mini`: see the `curl` example below.

**Numbers from your card.** Everything above comes from two machines, so a run on any other NVIDIA card helps, 12 and 16 GB ones most of all. Start "Inkling 2 Mini - speed test" from the Start menu (or `START-MANTISSA-IK2.bat --bench` from the zip): it runs the fixed 5,500-token test at a 131K context and writes `bench-result.txt`. Paste that into a [Speed report](https://github.com/Rccrd12/mantissa/issues/new?template=speed_report.yml), good numbers or bad. On Linux the same test is in [section 4 of the bench notes](../../bench/inkling2-mini/README.md#4-your-own-machine).

### Build from source (Linux and Windows)

You need an NVIDIA GPU with compute capability 8.0 or newer (RTX 30, 40 and 50 series, A100, L4, H100; not Turing or older, so no T4), CUDA 12.8+ (13.x works), CMake 3.21+, Ninja, Python 3.10+, and about 16 GB of free system RAM on cards that can't hold the experts. Linux and Windows (MSVC) both work.

```bash
git clone https://github.com/Rccrd12/mantissa && cd mantissa
pip install numpy jinja2 regex pyyaml tqdm requests pillow psutil "jsonschema>=4.18,<5" huggingface_hub

# the engine: set CMAKE_CUDA_ARCHITECTURES to your GPU (80 A100, 86 RTX 30, 89 RTX 40 / L4, 120 RTX 50)
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=120 -DSTRATA_NATIVE_EXPERTS=OFF -DSTRATA_BUILD_TESTS=OFF
cmake --build build -j --target mantissa-ik2

# the weights (17.6 GB) and the tokenizer files
hf download unsloth/Inkling-2-Mini-GGUF Inkling-2-Mini-UD-Q4_K_XL.gguf --local-dir models
python tools/strata_tokenizer.py --gguf models/Inkling-2-Mini-UD-Q4_K_XL.gguf --out ik2 \
  --chat-template tools/ik2/chat_template.jinja --check

# an OpenAI- and Anthropic-compatible server on http://127.0.0.1:18000/v1, model "inkling-2-mini"
python serve/server.py --engine mantissa --config docs/inkling2-mini/ik2-mini-auto.json --host 127.0.0.1 --port 18000
```

On **Windows**, run the same commands from a Developer Command Prompt for VS 2022 (or 2026 with CUDA 13.2+). [docs/WINDOWS.md](../WINDOWS.md) has the prerequisites.

[`ik2-mini-auto.json`](../inkling2-mini/ik2-mini-auto.json) passes only the model and a 64K context; change `--max-context` to what you need (up to 131072 on 8 GB, 344064 on 24 GB). At start the engine prints what it picked, for example on the 8 GB laptop:

```
plug and play (14.71 GiB of experts, 6.84 GiB free, host -> GPU 23.7 GB/s): IK2_BATCH_PREFILL=1 IK2_Q8_UNROLL=1
  IK2_DENSE=q8 IK2_ROOM_MIB=auto IK2_GATE_TILE=64 IK2_KV=fp8 --chunk 512 IK2_CPU=1 IK2_CPU_Q8=1 IK2_LAZY_CPU=1
  IK2_LAZY_MAX=2 IK2_LAZY_PER=1 IK2_UP_MS=5
```

Then talk to it with any OpenAI or Anthropic client:

```bash
curl -s http://127.0.0.1:18000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "inkling-2-mini", "max_tokens": 300, "reasoning_effort": "none",
  "messages": [{"role": "user", "content": "Write a haiku about a lighthouse."}]}'
```

The server streams, and handles tool calls, reasoning effort and (with the image encoder built, see the [guide](../INKLING2-MINI.md#2-build-the-image-encoder-optional)) images. Without `"reasoning_effort": "none"` the model thinks first, and the thinking counts against `max_tokens`.

### Tips for 8 GB cards

* **Plug your monitor into the integrated GPU if you can.** On the test laptop a 4K monitor on the NVIDIA GPU's HDMI port cost 5–8 tok/s (33 against ~41) because the desktop's windows take VRAM. On the USB-C port, driven by the integrated GPU, the engine gets the whole card.
* **Keep ~16 GB of RAM free.** The experts not in VRAM stay pinned in host memory, 14.7 GiB of it.
* **128K fits.** The KV cache only takes memory as the conversation grows, so a large `--max-context` doesn't slow a short chat down; decode slows only as the chat itself gets long.
* **On Windows,** "CUDA - Sysmem Fallback Policy: Prefer No Sysmem Fallback" for `mantissa-ik2.exe` in the NVIDIA Control Panel turns a silent slowdown into a clear error if VRAM ever runs out.

## How it fits in 8 GB

Inkling 2 Mini has 24 layers, and layers 6 to 17 run three times, so a token is 48 layer visits, each with 8 of 128 experts. The experts are 14.7 GiB; an 8 GB card holds about a quarter of them next to the dense weights and the KV cache.

1. **The experts live in pinned host RAM, with a VRAM cache of them.** The cache keeps the experts the text keeps using: in the original project's 8 GB measurement 84% of the picks hit it.
2. **The CPU computes the misses (the "CPU lane").** Copying an expert over PCIe costs more than computing it where it is, so a missed expert runs on the CPU from host memory (AVX2, Q8 and NVFP4) while the GPU runs the cached ones, and background copies refresh the cache without making the GPU wait.
3. **One CUDA graph per token.** The GPU never waits for the host between the embedding and the logits (on the original's resident path a token is 757 launches replayed as one graph; llama.cpp runs about 7,350 for this model).
4. **The memory is watched while it runs.** The cache is built from 64 MiB chunks that it gives back when the desktop needs VRAM and takes again later; the KV cache only gets memory for the rows the conversation has reached.
5. **Plug and play** decides all of the above at load from three numbers: the VRAM free next to experts + dense weights + KV at your context, the host-to-GPU bandwidth it measures, and the CPU's kernels and cores. Every choice and its threshold is in [docs/SETTINGS.md](../SETTINGS.md) under `IK2_AUTO`.

The model is computed as the GGUF holds it: no pruning and no requantizing. The NVFP4 experts of layers 0 to 19 are Thinking Machines' own 4-bit codes, as Unsloth's file carries them. FP8 KV, which plug and play turns on only when the context needs it, moved 5 of 48 top-1 tokens off the float64 reference where FP16 moved none; set `IK2_KV=f16` to keep FP16 where it fits.

## On a 24 GB card

This is the original engine's path, unchanged: all 3,072 experts, the dense weights and an FP8 KV cache fit on one 24 GB card, with up to 344K context. The original project measured on one RTX 3090 at 300 W:

| Text, greedy (1× RTX 3090, the original project's numbers) | Plain decode | With the DSpark drafter | llama.cpp b12590 |
|---|---:|---:|---:|
| Prose | 126 tok/s | 131 tok/s | 57.0 tok/s |
| New code | 125 tok/s | 149 tok/s (182 to 207 over HTTP) | |
| Editing a document | 124 tok/s | 212 tok/s | |
| A 64K-token document | 104 tok/s | 125 tok/s | 42.7 tok/s |

Prefill runs at 2,742 tok/s on 4K tokens. The configs for that path are in [`docs/inkling2-mini/`](../inkling2-mini/) (`ik2-mini.json` with the drafter, `ik2-mini-long.json` for 344K), and the [guide](../INKLING2-MINI.md) has the build, the numbers and how the kernels work. The original project has kept going since: it now also runs ISTA's GSQ-RCO quants (`IQ3_S` to `IQ2_S`) and a `Q8_0` DSpark drafter, which this engine doesn't have yet. If you have a 24 GB card and no need for the 8 GB work, [the original project](https://github.com/alesha-pro/maya-inkling-mini) is the place to look.

## Limits

* **Measured hardware.** Every small-card number comes from two machines: one laptop (RTX 5070 Laptop, Windows 11) and an L4 with part of its VRAM taken. 6 and 4 GB were only simulated that way. A real 4, 6, 12 or 16 GB card, a desktop PCIe 5.0 x16 link and AMD GPUs are not measured on this path yet.
* **What it depends on.** On the cache path the CPU computes the experts that miss the cache, so a slower CPU or fewer cores costs decode speed (on the L4 at 8 GB: 25.4 tok/s with 6 cores, 20.8 with 4), and the experts need ~16 GB of free RAM, so 32 GB of system RAM in practice.
* **One quant.** Only `UD-Q4_K_XL` loads. `UD-Q8_K_XL` keeps the last 4 layers' experts in BF16, which the engine doesn't read.
* **One request at a time on 8 GB.** `--parallel N` works on cards that hold every expert; on the cache path, two requests would share the token rate and turn off the VRAM-saving features. Concurrent requests queue instead.
* **`sm_80` or newer.** The kernels use instructions that Turing (RTX 20, T4) and older don't have.
* **Prompt reading at 4 GB.** On the L4 with 3.6 GiB free this engine reads a prompt at 375 tok/s, where the original engine keeps ~680 (decoding 2.4× slower there). At 6 GB it's ahead (893 against ~680).
* **Bigger chunks cost a little decode.** With about 7 GiB or more free, plug and play reads prompts in 8,192-token chunks: on the L4 decode is 3–9% slower (25.5 to 24.6 tok/s at 7 GiB free) for prompts up to 55% faster. The 8 GB laptop (6.84 GiB free) stays at 4,096, and `IK2_LEND_CHUNK=4096` keeps that anywhere.
* **Decode slows with depth.** 8 of the 48 layer visits attend over the whole prefix: on the laptop, ~40 tok/s near the start of a chat, ~31 after 37K tokens, ~18 after 123K.
