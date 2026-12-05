# Inkling 2 Mini benchmarks: how they were measured

Back to the [README](../../README.md).

Every number here was measured with Unsloth's `Inkling-2-Mini-UD-Q4_K_XL.gguf` unless a row says otherwise, greedy, one engine at a time on an idle GPU, a cold prompt every run: the laptop on 2026-12-02 (section 1), the L4 on 2026-12-01 (sections 2 and 3).

## 1. RTX 5070 Laptop 8 GB: engines side by side

The machine: a laptop with an RTX 5070 Laptop GPU 8 GB (8,151 MiB, ~7.89 GiB free at idle, PCIe 4.0), Intel Core Ultra 9 285H (6 P + 8 E + 2 LP-E cores, no SMT), 32 GB DDR5 (31.4 GiB usable), Windows 11, driver 621.40, CUDA 13.5. Measured on 2026-12-02.

| Component | Version / file |
|---|---|
| mantissa-ik2 before #17 | `mantissa-ik2-windows-x64-dev-7aa470a` (the same inference kernels as `main` `9df04d6`), plug and play, `--max-context 131072` |
| mantissa-ik2, `main` with #17 | #17 (`perf/prefill-8gb`, `src/ik2/ik2_main.cu` +52 / −10 lines), merged into `main` as `c2cacf1` on 2026-12-02, plug and play |
| Original engine | `alesha-pro/maya-inkling-mini` `main` (Maya v1.1.84, `262540e4`), 128K context |
| llama.cpp | the `llama-server.exe` that ships with Unsloth Studio, `b12858-mix-86f7dbf` (`cuda13-newer`, CUDA graphs, native FP8 and FP4) |
| Weights | `Inkling-2-Mini-UD-Q4_K_XL.gguf` (16.42 GiB) and `UD-Q3_K_XL` (12.70 GiB), both `inkling2_loop` of 2026-11-25 |
| Drafter (Studio's automatic settings only) | `dspark-Inkling-2-Mini-Q8_0_Old.gguf` (0.37 GiB) |

Method: one engine at a time, ~7.89 GiB of VRAM free before each run; greedy (`temperature 0`, `top_k 1`); 512 tokens generated; a cold prompt every run (`cache_prompt=false` on `llama-server`). The prompts were tokenized and decoded back to text so every engine reads the same number of tokens: 53 tokens (a question about MoE), 5,500 (`docs/SETTINGS.md`, as in section 4), 16,000 and 37,000 (real source code of the Lumo app).

Two llama.cpp setups:
* **Studio's automatic settings**, the flags Studio launches: `--flash-attn on --ubatch-size 2048 --fit on --fit-ctx <ctx> --fit-target 1024 --ctx-checkpoints 10`, with the DSpark drafter Studio turns on (`--spec-type draft-dspark --spec-draft-n-max 2`) and without it.
* **The best settings found for 8 GB**: `--flash-attn on --batch-size 2048 --ubatch-size 2048 --cache-type-k q8_0 --cache-type-v q8_0 --load-mode none -t 12 --gpu-layers 99 --fit off --no-mmproj-auto`, no `--no-op-offload` (so the prompt runs on the GPU), and `-ot` keeping on the GPU the experts of as many looped layers (6 to 17, each run three times per token) as fit in 8 GB without spilling into shared system memory, probed for each quant and context. The commands are [below](#llamacpp-commands).

| Engine and settings | Quant | Context | Decode, 53-token prompt | 5,500 prompt: read | 5,500: decode | 37K prompt: read | 37K: decode | Peak VRAM |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **mantissa-ik2, `main` (with #17), plug and play** | UD-Q4_K_XL | 128K | **39.6** (36.0–41.4) | **1,004** (5.1–5.9 s) | **34.5** (34.1–34.9) | **1,066** (33.3–36.7 s) | **30.8** | 6,982–7,462 MiB |
| mantissa-ik2 before #17 (`9df04d6`), plug and play | UD-Q4_K_XL | 128K | 39.9 (39.3–40.7) | 742 (7.4 s) | 34.7 (33.0–36.6) | 763 (48.5 s) | 31.4 (31.2–31.5) | 6,982–7,462 MiB |
| llama.cpp, best, layers 6–13 on GPU | UD-Q3_K_XL | 16K | 22.4 (21.9–23.0) | 1,004 (5.5 s) | 20.1 (18.6–21.6) | | | 7,104 MiB |
| llama.cpp, best, layers 6–10 on GPU | UD-Q3_K_XL | 128K | 20.1 (19.6–20.5) | 940 (5.9 s) | 19.9 (19.8–19.9) | 962 (38.5 s) | 18.2 | 7,498 MiB |
| Studio automatic, drafter on | UD-Q3_K_XL | 16K | 14.2 (14.0–14.4) | 496 (11.1 s) | 19.9 (86% of drafts accepted) | | | 5,980 MiB |
| Studio automatic, drafter off | UD-Q3_K_XL | 16K | 15.7 | 546 (10.1 s) | 14.8 | | | 6,184 MiB |
| Studio automatic, drafter on | UD-Q3_K_XL | 128K | 7.5 (7.5–7.6) | 259 (21.2 s) | 7.9 | 273 (2 min 15 s) | 3.7 | 4,312 MiB |
| Studio automatic, drafter off | UD-Q3_K_XL | 128K | 8.4 (7.4–9.3) | 222 (24.8 s) | 8.0 | | | 5,110 MiB |
| llama.cpp, best, layers 6–12 on GPU | UD-Q4_K_XL | 16K | 21.7 (21.1–22.4) | 906 (6.1 s) | 20.5 (20.4–20.6) | | | 7,120 MiB |
| llama.cpp, best, layers 6–9 on GPU | UD-Q4_K_XL | 128K | 17.1 (16.7–17.4) | 851 (6.5 s) | 18.3 (17.9–18.7) | 880 (42.1 s) | 16.6 | 7,400 MiB |
| Studio automatic, drafter on | UD-Q4_K_XL | 16K | 15.1 (14.9–15.3) | 379 (14.5 s) | 17.5 (89% of drafts accepted) | | | 5,940 MiB |
| Studio automatic, drafter off | UD-Q4_K_XL | 16K | 14.3 (14.0–14.6) | 464 (11.8 s) | 12.8 | | | 5,940 MiB |
| Studio automatic, drafter on | UD-Q4_K_XL | 128K | 7.4 (7.2–7.7) | 228 (24.1 s) | 7.0 | 297 (2 min 05 s) | 3.2 | 4,632 MiB |
| Studio automatic, drafter off | UD-Q4_K_XL | 128K | 7.6 (7.4–7.8) | 79 (69.3 s) | 8.2 | | | 5,436 MiB |
| llama.cpp, LRU expert cache forced on (`--moe-cache-mib auto`) | UD-Q4_K_XL | 128K | 9.8 | 280 (19.6 s) | 9.0 | | | 5,436 MiB |

All speeds in tok/s; ranges are the lowest and highest of the runs. At 128K, Studio's `--fit on` keeps only ~4.3–5.4 GiB on the GPU, which is why its automatic settings fall to 7–8 tok/s there.

mantissa-ik2 before #17 (`9df04d6`), three runs (two for 37K):

| Prompt | Run 1 | Run 2 | Run 3 | Mean ± SD |
|---|---:|---:|---:|---:|
| 53 tokens, decode | 39.31 | 40.70 | 39.67 | 39.89 ± 0.72 |
| 5,500, read | 738.0 (7.45 s) | 732.9 (7.50 s) | 755.4 (7.28 s) | 742.1 ± 11.8 |
| 5,500, decode | 34.37 | 32.98 | 36.60 | 34.65 ± 1.83 |
| 37K, read | 756.5 (48.91 s) | 769.6 (48.07 s) | | 763.1 ± 9.3 |
| 37K, decode | 31.21 | 31.52 | | 31.37 ± 0.22 |

The `plug and play` line it printed: `14.71 GiB of experts, 6.84 GiB free, host -> GPU 24.4–24.9 GB/s: IK2_BATCH_PREFILL=1 IK2_Q8_UNROLL=1 IK2_DENSE=q8 IK2_ROOM_MIB=auto IK2_GATE_TILE=64 IK2_KV=fp8 --chunk 512 IK2_CPU=1 IK2_CPU_Q8=1 IK2_LAZY_CPU=1 IK2_LAZY_MAX=2 IK2_LAZY_PER=1 IK2_UP_MS=5`.

### What #17 changed

[#17](https://github.com/Rccrd12/mantissa/pull/17) (merged on 2026-12-02) changed three things in the prompt path on cards that use the cache: it drops an allocation `chunk_carve()` didn't need, so a 37K prompt reads in chunks of 3,572 tokens instead of 2,676; it copies the next layer visit's experts while the GPU computes the current one; and during a prompt the cache evicts the experts of layers that run once (0–5, 18–23) before those of the looped layers. The output is the same bit for bit (`IK2_CPU=0`, 64 greedy tokens).

| 8 GB laptop, 128K | `main` `9df04d6` | #17 | Change |
|---|---:|---:|---:|
| 5,500 prompt | 7.28–7.50 s (733–755 tok/s) | 5.07–5.95 s (891–1,085 tok/s) | +35% to +46% |
| 37K prompt | 48.07–48.91 s (757–770 tok/s) | 33.25–36.73 s (1,007–1,113 tok/s) | +39% to +46% |
| 37K prompt, host → GPU traffic | 362.6 GiB, 0 cache hits | 283.5 GiB, 54,752 hits | −22% |
| Decode after 37K, picks served by the GPU cache | 68.6% | 73.3% | +4.7 points |
| ~6 GB (`IK2_BALLAST_MIB=1536`), read / decode | 248.1 / 26.11 | 240.9 / 27.44 | |
| 4 GB (`IK2_BALLAST_MIB=3300`), read / decode | 267.5 / 20.85 | 256.9 / 18.41 | noise: see the A/B below |

On back-to-back runs Windows sometimes slows the 7 CPU-lane threads on a single run; clean A/B runs of the 5,500 prompt on the #17 binary gave 34.06–34.94 tok/s decode with its changes and 36.23 with them off (`IK2_PREFETCH=0 IK2_SCAN=0`).

#### A second A/B on the laptop

To check whether #17 costs decode speed (the single runs above hinted at it at 8 and 4 GB), three runs each, 128K context, the 5,500-token prompt, 512 tokens: the build before #17, `main` with #17, and `main` with its parts turned off one by one. #17 doesn't change the decode path (its prefetch and its evict order only run while a prompt is read), so the only way it could is through what the cache holds when decode starts.

| Setting | 8 GB: read | 8 GB: decode | 4 GB: read | 4 GB: decode |
|---|---:|---:|---:|---:|
| before #17 | 744–780 | 35.3 / 35.7 / 37.7 | 269–288 | 23.3 / 22.4 / 20.1 |
| `main` (#17) | 1,034–1,047 | 35.7 / 35.7 / 40.2 | 269–288 | 21.8 / 19.8 / 20.1 |
| `main`, `IK2_SCAN=0` | 1,049–1,074 | 36.7 / 36.6 / 40.8 | 269–288 | 22.3 / 19.9 / 20.1 |
| `main`, `IK2_PREFETCH=0 IK2_SCAN=0` | 768–775 | 35.7 / 35.3 / 40.7 | 269–288 | 22.9 / 20.0 / 19.7 |

Decode is the same within the run-to-run spread on every setting, and drops the same way from run to run on all of them (heat, the CPU lane). The prompt gain comes from the prefetch: with only the looped-aware eviction turned off the prompt reads as fast. At 4 GB the prefetch doesn't start (it needs 272 cache slots and there are 128), so the prompt reads at the same speed with or without #17.

### Against upstream and against the hand-picked settings

5,500-token prompt, 131,072 context, 512 tokens generated:

| Build | Settings | Prompt | Decode | Peak VRAM |
|---|---|---:|---:|---:|
| mantissa-ik2, `main` (with #17), plug and play | `--model`, `--max-context` | 891–1,085 | 34.1–34.9 | 6,982 MiB |
| mantissa-ik2 before #17, plug and play | `--model`, `--max-context` | 733–755 (avg 742) | 33.0–36.6 (avg 34.7) | 6,982 MiB |
| mantissa-ik2 before #17 | the 13 hand-picked 8 GB settings, `IK2_AUTO=0` | 748–775 (avg 762) | 36.5–38.0 (avg 37.2) | 6,982 MiB |
| alesha-pro/maya-inkling-mini `main`, Maya v1.1.84 (`262540e4`) | upstream build | 811.8 (6.77 s) | 14.10 | 7,446 MiB |

Upstream ran 59.4% of the expert picks on the CPU lane on this laptop.

### The laptop as a smaller card

Plug and play, 128K context, VRAM taken at start with `IK2_BALLAST_MIB`:

Before #17 (`9df04d6`); the runs with #17 are in the table under [What #17 changed](#what-17-changed) (8 GB: 1,004 / 34.5, ~6 GB: 240.9 / 27.44, 4 GB: 256.9 / 18.41, which the A/B above puts down to noise).

| Card | `IK2_BALLAST_MIB` | Free at load | Prompt | Read | Decode |
|---|---:|---:|---|---:|---:|
| 8 GB | 0 | 6.84 GiB | 5,500 | 742.1 (7.4 s) | 34.7 |
| ~6 GB | 1536 | ~5.34 GiB | 5,500 | 248.1 (22.2 s) | 26.1 |
| ~5 GB | 2048 | 4.84 GiB | 5,500 | 235.7 (23.3 s) | 22.6 |
| 4 GB | 3300 | ~3.62 GiB | 5,500 | 267.5 (20.6 s) | 20.9 |
| 4 GB | 3300 | ~3.62 GiB | 16,000 | 276.2 (57.9 s) | 19.5 |

With `IK2_BALLAST_MIB=4096` only 2.84 GiB was left, below the cache's minimum, and the engine didn't start.

### llama.cpp commands

The best settings found for 8 GB keep the looped layers' experts on the GPU (as many as fit) and move `token_embd` and the other layers' experts to the CPU:

```bash
# Q3, 16K: experts of layers 6..13 on the GPU
llama-server -m Inkling-2-Mini-UD-Q3_K_XL.gguf -c 16384 --batch-size 2048 --ubatch-size 2048 \
  --gpu-layers 99 --fit off --flash-attn on --cache-type-k q8_0 --cache-type-v q8_0 \
  --load-mode none --no-mmproj-auto -t 12 \
  -ot "token_embd.weight=CPU,blk.(0|1|2|3|4|5|14|15|16|17|18|19|20|21|22|23).ffn_.*_exps.weight=CPU"

# Q3, 128K: experts of layers 6..10 on the GPU
llama-server -m Inkling-2-Mini-UD-Q3_K_XL.gguf -c 131072 --batch-size 2048 --ubatch-size 2048 \
  --gpu-layers 99 --fit off --flash-attn on --cache-type-k q8_0 --cache-type-v q8_0 \
  --load-mode none --no-mmproj-auto -t 12 \
  -ot "token_embd.weight=CPU,blk.(0|1|2|3|4|5|11|12|13|14|15|16|17|18|19|20|21|22|23).ffn_.*_exps.weight=CPU"

# Q4, 16K: experts of layers 6..12 on the GPU
llama-server -m Inkling-2-Mini-UD-Q4_K_XL.gguf -c 16384 --batch-size 2048 --ubatch-size 2048 \
  --gpu-layers 99 --fit off --flash-attn on --cache-type-k q8_0 --cache-type-v q8_0 \
  --load-mode none --no-mmproj-auto -t 12 \
  -ot "token_embd.weight=CPU,blk.(0|1|2|3|4|5|13|14|15|16|17|18|19|20|21|22|23).ffn_.*_exps.weight=CPU"

# Q4, 128K: experts of layers 6..9 on the GPU
llama-server -m Inkling-2-Mini-UD-Q4_K_XL.gguf -c 131072 --batch-size 2048 --ubatch-size 2048 \
  --gpu-layers 99 --fit off --flash-attn on --cache-type-k q8_0 --cache-type-v q8_0 \
  --load-mode none --no-mmproj-auto -t 12 \
  -ot "token_embd.weight=CPU,blk.(0|1|2|3|4|5|10|11|12|13|14|15|16|17|18|19|20|21|22|23).ffn_.*_exps.weight=CPU"
```

If you find a faster llama.cpp command for an 8 GB card, open an issue with it and it will be run on the same laptop.

### Earlier numbers that were wrong

The 2026-12-01 version of this section compared against the Unsloth Studio profile the owner used day to day. It had `--no-op-offload`, which makes llama.cpp do the CPU-side experts' prompt work on the CPU, and small batches (`-b 512 -ub 128`), so it read the 37K prompt in 10 min 20 s (Q3, 60 tok/s) and 4 min 17 s (Q4, 145 tok/s): a measure of that profile, not of llama.cpp, which with the settings above reads it in 38.5 and 42.1 s. That run also gave mantissa-ik2 59 s (632 tok/s) for the 37K prompt at a 64K context; `main` now takes 33–37 s at 128K (48.5 s before #17). Its other Studio numbers (automatic settings at 64K: 9.6 tok/s with the drafter, 12.3–12.6 without; the LRU cache forced on: 4–5 tok/s) were at a different context and aren't comparable with the table above.

## 2. NVIDIA L4 on Colab: four engines

Same machine as below (NVIDIA L4, 12 vCPU / 6 cores, AVX-512, CUDA 13.0), a 5,500-token prompt, 512 tokens generated, a 131,072-token context, no drafter. Smaller cards: an outside process holds the rest of the VRAM, the same amount for every engine; "4 cores" pins the run to 4 CPU cores. The first four engines load the same file, Unsloth's current `Inkling-2-Mini-UD-Q4_K_XL.gguf` (`inkling2_loop`, 17.6 GB). Prompt / decode in tok/s:

| Card | mantissa-ik2, plug and play | Original maya-inkling-mini | llama.cpp, default `llama-server` | Strata, same GGUF |
|---|---:|---:|---:|---:|
| 24 GB (whole card) | 1,423.6 / **47.27** (every expert in VRAM) | 1,732.4 / **46.70** (every expert in VRAM) | 633.1 / **34.11** | 958 / **32.8** |
| 16 GB | 1,043.5 / **41.75** | 649.3 / **6.98** | 132.6 / **9.68** | 620 / **28.7** |
| 12 GB | 701.3 / **35.66** | 677.8 / **11.37** | 111.1 / **3.49** | 409 / **22.3** |
| 8 GB | 708.1 / **24.49** | 675.4 / **11.42** | out of memory at start (7.0 GiB compute buffer) | 250 / **14.2** |
| 8 GB, 4 cores | 757.2 / **20.10** | 678.3 / **6.56** | out of memory at start | 250 / **12.4** |
| 6 GB | 200.6 / **16.95** | 678.4 / **5.91** | out of memory at start (KV cache) | 209 / **9.5** |
| 4 GB | (not run) | 679 / **5.8** | | |

And Strata with its own pack for each card size (a different quantization: SQ-20 19.4 GB, SQ-15 14.3 GB, SQ-10 10.5 GB), launched as it comes, with its own tuning and drafting choices:

| Card | Pack | Prompt / decode |
|---|---|---:|
| 24 GB | SQ-20 | 1,022 / **32.9** |
| 16 GB | SQ-15 | 1,031 / **32.0** |
| 12 GB | SQ-10 | 1,060 / **35.7** |
| 8 GB | SQ-10 | 728 / **24.8** |
| 8 GB, 4 cores | SQ-10 | 726 / **24.8** |
| 6 GB | SQ-10 | 464 / **17.0** |

Versions: mantissa-ik2 `3e72683` (#9's branch), the original `262540e` (Maya v1.1.84), llama.cpp `92f76e5` (master), Strata's Inkling 2 Mini engine 0.1.71 (CUDA). The two Mantissa engines ran from the command line (`--tokens`, `--gen`); llama.cpp and Strata through their OpenAI-compatible chat endpoint, which adds a little overhead to theirs. llama.cpp ran with no settings beyond the model and the context, as a new user would start it; tuned expert offload (`-ot`, `--n-cpu-moe`) is not measured here.

After this run, the prompt fixes merged into `main` with #9 (`--chunk 4096` where every expert fits in VRAM, the lent chunk taken from the pool that can lend the most, the cache following the GPU's memory off Windows too) changed mantissa-ik2's rows:

| Card | Before (`3e72683`) | `main` |
|---|---:|---:|
| 24 GB, prompt | 1,423.6 | **1,855** (the original: 1,732) |
| 6 GB, prompt / decode | 200.6 / 16.95 | 388 / 15.7 |

### mantissa-ik2's rows again, with `main` and #17

On 2026-12-02 every row of mantissa-ik2 was run again on an L4 with [`colab-l4-main-refresh.ipynb`](colab-l4-main-refresh.ipynb): `main` at `e747737` (with #17), plug and play, the same 5,500-token prompt, 131,072 context and 512 tokens. Here the engine holds the VRAM back itself (`IK2_BALLAST_MIB`) instead of an outside process; "8 GB, 4 cores" pins it to 4 physical cores with `taskset` (plug and play then picks `--threads 4`). The README's L4 table uses these rows.

| Card | Ballast | Prompt / decode | Before (`3e72683` or #9's `main`) |
|---|---:|---:|---:|
| 24 GB (whole card) | 0 MiB | 1,821.3 / **47.22** | 1,855 / 47.27 |
| 16 GB | 6,754 MiB | 1,286.1 / **42.18** | 1,043.5 / 41.75 |
| 12 GB | 10,850 MiB | 1,073.0 / **37.03** | 701.3 / 35.66 |
| 8 GB | 14,946 MiB | 898.3 / **25.37** | 708.1 / 24.49 |
| 8 GB, 4 cores | 14,946 MiB | 899.0 / **20.81** | 757.2 / 20.10 |
| 6 GB | 16,994 MiB | 222.2 / **16.41** | 388 / 15.7 |
| 4 GB | 18,428 MiB | 207.3 / **14.14** | (not run) |

From 16 to 8 GB the prompt now reads 20–53% faster and decode is the same or a little faster. At 6 GB the prompt read at 222 tok/s against 388 in the run after #9: that run had more VRAM free, and the 6 GB prompt depends steeply on it (next section). At 4 GB plug and play turns off the lent chunks (`IK2_LEND_CHUNK=0`) and #17's prefetch doesn't start, so the prompt reads at ~210 tok/s: slower than the original (679), which decodes 2.4× slower (5.8). Magnitude hasn't run: Inkling 2 Mini doesn't seem to be in its catalog.

### The 6 GB prompt and free VRAM (`0b3e0b4`)

Same L4, same prompt and 131K context, plug and play, 64 tokens generated, free VRAM set with `IK2_BALLAST_MIB`. `main` (`e747737`) against the branch with `0b3e0b4`:

| Free VRAM | Slots | `main`: kept / chunk / copied / prompt | `0b3e0b4`: kept / chunk / copied / prompt |
|---|---:|---|---|
| 5.0 GiB (the "6 GB" row) | 364 | 148 / 574 / 232 GiB / 222.0 | 150 / 550 / 232 GiB / 217.1 |
| 5.3 GiB | 436 | 147 / 1,598 / 99 GiB / 467.0 | 163 / 1,375 / 99 GiB / 458.4 |
| 5.6 GiB | 509 | 293 / 574 / 231 GiB / 224.0 | 202 / 1,834 / 74 GiB / **576.7** |
| 6.0 GiB | 605 | 289 / 1,982 / 77 GiB / 613.3 | 234 / 2,750 / 50 GiB / **766.2** |
| 7.0 GiB ("8 GB") | 844 | (notebook run: 898.3) | 473 / 2,750 / 49 GiB / 870.0 |

`main` first tried to keep 288 slots (`prefetch_layer`'s need) and lent the prompt whatever was left, however little: at 5.6 GiB that was a 574-token chunk, 10 passes, each copying in the experts not in VRAM again. `0b3e0b4` keeps those slots only when that costs no extra pass, and evens a chunk shrunk to fit over the same passes. `IK2_PREFETCH=0 IK2_SCAN=0` (without #17) read the 5.0 GiB case at 218.1, so #17 is not involved. At 5.0 GiB the pools are too small to lend more (the second keeps the load's least, E + 16), so 217–222 was that row's number until #22 (next section), which adds a third, smaller keep. The 8 GB case keeps prefetch's slots and lends the same 2,750-token chunk as before; its 870 against the notebook's 898 is one run each, with the same choice of chunk. Decode is the same path (14.9–19.8 tok/s at 64 tokens, by free VRAM).

### #22: the prompt on 6 and 4 GB, and 8,192-token chunks

[#22](https://github.com/Rccrd12/mantissa/pull/22) changes the prompt's path where the VRAM can't hold every expert: a small cache lends almost all of itself (a third keep of 26 slots, `IK2_LEND_KEEP`, taken when it needs at least a quarter fewer passes), each layer's experts run in groups two at a time (the next group copied in while the current one computes, `IK2_GROUP_PP`, also where the pool can't prefetch, `IK2_GROUP_ALWAYS`), 4 GB plug and play lends 1,024-token chunks instead of none, and plug and play sets `IK2_LEND_CHUNK=8192` where about 7 GiB or more is free (on the L4 between 6.24 and 7.24 GiB free; not at 6.24, where it lost). It also fixes a crash: after a 37K prompt at 5.0 GiB free the first token ran out of VRAM building its CUDA graph, on `main` too; the graphs now give way and the tokens run without them.

L4 (Colab, 6 cores / 12 vCPU), the same 5,500-token prompt, 131K context, plug and play, free VRAM set with `IK2_BALLAST_MIB`, mean of 3 runs, 64 tokens generated; `main` is `4fa1287`. Notebooks: `colab-l4-pr22-checks.ipynb`, `-round2` and `-round3`. Prompt tok/s (decode tok/s):

| Free VRAM | `main` | #22 |
|---|---:|---:|
| 3.6 GiB (4 GB) | 207 (14.4) | 375 (14.4) |
| 5.0 GiB (6 GB) | 222 (16.8) | 893 (16.0) |
| 5.3 GiB | 468 (17.9) | 875 (17.8) |
| 5.6 GiB | 587 (19.3) | 919 (19.8) |
| 5.8 GiB | | 919 (20.5) |
| 6.0 GiB | 780 (21.1) | 859–872 (21.3) |

`IK2_LEND_CHUNK` 4096 against 8192, prompt tok/s (decode), round 3:

| Free VRAM | 5,500 tokens | 12,000 tokens | 37,000 tokens |
|---|---|---|---|
| 6.0 GiB | 872 → 909 (21.3 → 20.0) | 1,194 → 1,186 (20.1 → 19.2) | 1,116 → 981 (17.8 → 16.4) |
| 7.0 GiB | 921 → 1,392 (25.5 → 24.6) | 1,332 → 1,502 (24.0 → 23.2) | 1,182 → 1,199 (22.5 → 20.5) |
| 10.0 GiB | 1,048 → 1,622 (32.1 → 31.1) | 1,410 → 1,740 (29.4 → 29.6) | 1,305 → 1,798 (27.9 → 26.5) |

So plug and play takes 8,192 from about 7 GiB free: there it reads up to 55% faster and decodes 3–9% slower (the sliding layers' rings, sized for the bigger chunk, take ~300 MiB from the cache for good). At 6.0 GiB it lost on the long prompt, so it isn't set there, and the 8 GB laptop (6.84 GiB free) stays at 4,096. A 37K prompt at 5.0 GiB reads at 980 tok/s and now finishes, decoding at 13.8 tok/s without CUDA graphs (no VRAM left to build them).

Correctness, 64 forced tokens: with the same chunks, groups against one group are bit for bit equal (5.0, 3.6 and 5.6 GiB), and `main` against #22 on the whole card is bit for bit equal. Where the chunk size changes (5.0 and 3.6 GiB), KL mean 4.6e-3 / 5.8e-3, top-1 61/63 and 62/63, differing only where the two best tokens were within 0.006–0.13 of each other.

The README's L4 table keeps its 8, 12 and 16 GB rows from before #22 until the [L4 notebook](colab-l4-main-refresh.ipynb) is run again on `main`; the laptop's small-card rows likewise.

## 3. NVIDIA L4 on Colab, shrunk to smaller cards

[`colab-plug-and-play.ipynb`](colab-plug-and-play.ipynb) builds the engine, downloads the model, and runs `mantissa-ik2` from the command line with a 5,500-token prompt, `--max-context 131072` and `--gen 512`. Smaller cards are emulated with `IK2_BALLAST_MIB`, VRAM the engine takes for nothing at start. The machine: NVIDIA L4 (23 GB, 72 W, ~300 GB/s), 12 vCPU / 6 cores, CUDA 13.0.

| Run | Free at load | Expert path | Prompt | Decode | What plug and play set |
|---|---:|---|---:|---:|---|
| whole card, plug and play | 21.8 GiB | every expert in VRAM | 1,164.9 | 46.33 | `--threads 6 IK2_BATCH_PREFILL=1 IK2_Q8_UNROLL=1 IK2_KV=fp8` |
| whole card, `IK2_AUTO=0` | 21.6 GiB | cache | 1,120.1 | 30.26 | (none) |
| ~16 GB, plug and play | | cache | 1,143.3 | 41.05 | the cache-path set below |
| ~12 GB, plug and play | | cache | 757.6 | 36.29 | the cache-path set below |
| ~8 GB, plug and play | | cache | 755.0 | 25.38 | the cache-path set below |
| ~8 GB, plug and play, `IK2_CPU=0` | 7.0 GiB | cache | 758.8 | 19.02 | the same without the CPU lane |
| ~8 GB, the 13 hand-picked settings, `IK2_AUTO=0` | | cache | 201.1 | 16.85 | (none) |
| ~8 GB, `IK2_AUTO=0`, nothing set | 7.0 GiB | cache | | | out of memory at load |

The cache-path set: `--threads 6 IK2_BATCH_PREFILL=1 IK2_Q8_UNROLL=1 IK2_DENSE=q8 IK2_ROOM_MIB=auto IK2_GATE_TILE=64 IK2_KV=fp8 IK2_KV_GROW=1 --chunk 512 IK2_CPU=1 IK2_CPU_Q8=1 IK2_LAZY_CPU=1 IK2_LAZY_MAX=2 IK2_LAZY_PER=1 IK2_UP_MS=5`.

The hand-picked settings read the prompt at 201 tok/s on Linux because they don't include `IK2_KV_GROW`, which is on by default only on Windows: without it the whole 131K KV cache takes its memory at load, and the expert cache has nothing left to lend for big prompt chunks. Plug and play turns it on everywhere on the cache path.

The same notebook confirmed that Unsloth's two GGUF layouts (`inkling2`, before 2026-11-23, and `inkling2_loop`, after) produce the same 64 greedy tokens after the 5,500-token prompt.

## 4. Your own machine

Build `mantissa-ik2` as in the [quick start](../../docs/models/inkling-2-mini.md#build-from-source-linux-and-windows), then make a prompt file of token ids and run the engine directly. The tokenizer files come from the quick start's `strata_tokenizer.py` step:

```bash
python - <<'PY'
import sys; sys.path.insert(0, "tools")
import strata_tokenizer as ST
tok = ST.Tokenizer.from_dir("ik2/tokenizer")
ids = tok.encode(open("docs/SETTINGS.md", encoding="utf-8").read()[:40000])[:5500]
open("prompt-5500.txt", "w").write(",".join(map(str, ids)))
print(len(ids), "tokens")
PY
build/mantissa-ik2 --model models/Inkling-2-Mini-UD-Q4_K_XL.gguf --max-context 131072 --tokens @prompt-5500.txt --gen 512
```

The engine prints `prompt: N tokens in S s (X tok/s)` and `generation: N tokens in S s (Y tok/s)`, plus the `plug and play` line with what it chose. Close anything else that uses the GPU first, and on a laptop plug it in. To compare, run llama.cpp or another engine on the same GGUF with the same prompt and context.

If you post numbers, include the GPU and its VRAM, the CPU, the OS, the driver / CUDA version, the context, and the `plug and play` line. Issues and PRs with results from other cards are very welcome, 12 and 16 GB ones especially.
