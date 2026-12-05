# Tuning and settings

Everything on this page is optional: the setup writes a config for your PC and each engine sizes itself at start.
Back to the [README](../README.md).

A model's config (the JSON file the setup writes next to the engine) has three parts you can edit:

- `"args"`: the engine's command-line flags. A setup run again keeps the flags you changed.
- `"env"`: environment variables for the engine, set with `./mantissa.sh --setup --env NAME=value` or by hand.
- the server's chat defaults (`"thinking_budget"`, `"reasoning_effort"`, sampling), most of which the dashboard's
  Settings page also changes without a restart.

Each model runs on its own engine: Qwen4-35B-A3B on `mantissa` (`src/program`), the Inkling models on `mantissa-ik2`
(`src/ik2`). `build/mantissa --help` lists every flag of the first; the Inkling engine is tuned with `IK2_*` variables.

## Qwen4-35B-A3B

What the setup writes into the config's `"args"`, and why:

| Flag | Default | What it does |
| --- | --- | --- |
| `--max-context N` | by the VRAM | the context; the setup offers 16K to 256K and recommends 32K up to 6 GB of VRAM, 64K for 8-12 GB, 128K from 16 GB. Past 3% of the VRAM (20K tokens on an 8 GB card) the KV cache goes 4-bit and stays all in VRAM (`--kv q4_0 --kv-streaming off`) while that takes at most 12% of the VRAM (128K on 8 GB); a longer context keeps INT8 and streams the cells past 3% from pinned RAM (`--kv-resident`) |
| `--kv int8` | int8 | the KV cache in INT8 with an FP16 scale every 64 values: the attention runs as fast as with FP16 and leaves half that VRAM to experts |
| `--kv q4_0` | past 20K on 8 GB | the KV cache in 4 bits after a Hadamard rotation, all in VRAM. Measured on the 8 GB laptop at 120K against INT8 streamed: the same decode speed, prompts 9-13% slower (fewer expert slots), over 1 GB of RAM left free instead of under 100 MB, and the same needle-in-a-haystack score (12/12, needles at 5-95% of the context) |
| `--expert-cache auto` | auto | the experts kept in VRAM: the free VRAM less the reserve. The rest are computed on the CPU from RAM or copied over PCIe, split as the engine measures at start |
| `--vram-reserve-mib N` | 900 up to 6 GB, else 1200 | the VRAM left free beside the expert cache. On an 8 GB laptop 1200 decodes like 700, and a 128K prompt once ran the card out of memory with 700. On a 6 GB card 900 leaves ~160 more experts in VRAM (not measured yet). A new setup keeps a value set by hand, not the 1200 earlier setups wrote |
| `--expert-profile P` | the pack's `expert-profile.bin` | which experts start in VRAM; `tools/make_profile.py` writes one from your own routing traces (`--dump-routing`) |
| `--adapt-every 1 --adapt-swaps 24` | on | the adaptive tier moves the experts a conversation uses most into VRAM, a few at a time every round |
| `--spec 2`, `--mtp DIR` | on | the model's own MTP block drafts tokens in windows of 2 (its 256 experts in 2-bit Q2_0); every draft is checked by the model, so the answer is the same with or without it |
| `--prefill auto` | `auto` up to 12 GB; 2048 from 16 GB | `auto`: prompts read in the largest chunk the expert cache can lend its buffers (8192 down to 256; 4096 on 8 GB), so a small card's first prompt does not run out of memory; on 8 GB an 8192-token prompt read 27-31% faster than in chunks of 2048, the same decode. A number: chunks of that many tokens |
| `--experts-from-gguf auto` | auto | the experts read straight from the GGUF into RAM (18 GiB, which a 32 GB PC holds whole) |
| `--ple-io direct --ple-inflight 256` | on | the per-layer n-gram table (the second GGUF shard) read row by row, unbuffered, 256 rows in flight |
| `--cuda-loading lazy` | lazy | CUDA modules loaded on first use: eager loading also loads all of cuBLAS at the first prompt (+1.9 GB of RAM and ~240 MB of VRAM on the laptop) |
| `--vision` | when the picture encoder is installed | the server takes images; the encoder borrows VRAM from the expert cache only while it runs |

**Drafting or not** (`./mantissa.sh --calibrate`, also offered at the end of the setup) measures on this PC whether the
MTP drafter decodes faster than without it, and keeps the faster. `--drafting on|off` chooses without measuring.

**Tuning for your PC** (`python tools/calibrate.py <config>.json`, a server stopped first: it needs the GPU) measures
the decode speed with a few values of `--pcie-frac` (the share of the experts missing from VRAM that go over PCIe
instead of to the CPU), `--spec-min-p` (how sure the drafter must be to extend a window) and `--pool-workers` (the CPU
threads that compute experts), and prints a value only when it beats the engine's own choice by more than 3%. Put
what it prints into the config's `"args"`.

## Inkling 2 Mini

The Inkling engine picks its own settings at load (`IK2_AUTO`): it measures the free VRAM, the PCIe link and the CPU,
then sets the expert cache, the CPU lane, FP8 KV when the context needs it, Q8 dense weights, the chunk size and the
thread count, and prints one line saying what it chose. Anything you set by hand wins, and `IK2_AUTO=0` turns it all
off. The settings and the ready-made configs are in [INKLING2-MINI.md](INKLING2-MINI.md).

## Inkling-2-Small

thinkingmachines' [Inkling-2-Small](https://huggingface.co/thinkingmachines/Inkling-2-Small) (594B, ~17B active) on
its own engine, `mantissa-ik2` (`src/ik2`; CUDA on Linux, Ampere on), from unsloth's GGUFs
([unsloth/Inkling-2-Small-GGUF](https://huggingface.co/unsloth/Inkling-2-Small-GGUF): UD-Q4_K_XL, UD-Q3_K_XL) read in
place. The routed experts sit in pinned host memory (~323 GiB for UD-Q4_K_XL, ~260 GiB for UD-Q3_K_XL) with a cache of
them in VRAM; one request at a time, text only. `mantissa.py` does not set it up yet: docs/INKLING2.md section 6 has the
tokenizer folder and the run config, then `python serve/server.py --engine mantissa --config ik2.json`.

**Defaults**: temperature 1.0, top-p 1.0 (its card and files name none); the thinking level Auto, the template's own
(0.9 - "high"). The template is thinkingmachines' (`tools/ik2/chat_template.jinja`), which takes every level by name:
none, low (0.2), medium (0.7), high (0.9), xhigh and max (0.99); Off is none.

Engine flags: `--max-context N` (262144), `--parallel N` (1: up to 8 concurrent requests in `--serve`, single GPU, non-managed KV; global KV is shared in 256-token pages across slots while each slot keeps its own sliding-window ring), `--cache-gb N` (60: the expert cache's most, less if VRAM is short),
`--gpus 1|2`, `--threads N` (8: the loading and the CPU lane), `--eos a,b`. Environment:

| Variable | Default | What it does |
| --- | --- | --- |
| `IK2_KV` | `f16` | `fp8`: the KV cache in FP8 E4M3, half the bytes (the full layers' 32 KB a token -> 16 KB); against the reference it changed 5 of 48 top-1 tokens where FP16 changed none (docs/INKLING2.md 6.1) |
| `IK2_WARM` | off | a profile of how often each expert is picked (written by `IK2_POP_OUT=FILE` over some prompts): the cache filled with the most picked at load, and the prompts' prefetch seeded with the counts. The first requests then do not start from an empty cache (a 600-token first request 7.0 -> 4.2 s on an H200) |
| `IK2_EP` | off | `1` with `--gpus 2`: expert parallel - each layer's experts dealt to both GPUs by how often they are picked, each GPU its own cache and link; attention and the KV cache on GPU 0. Decode 22 -> 42 tok/s on two RTX PRO 6000s. Off, `--gpus 2` splits the layers |
| `IK2_EP_SPLIT` | `0.55` | GPU 1's share of the picks under `IK2_EP` (GPU 0 also holds the dense weights and the cache of the KV) |
| `IK2_TP` | off | `1` with `--gpus 2`: the experts tensor parallel instead (each GPU half of every expert): decode 42.8 vs EP's 41.3 tok/s, prompts slower |
| `IK2_CPU` | off | `1`: in decode, a missing NVFP4 expert computed on the CPU (AVX-512) when that is sooner than its copy over PCIe (H200 node, with `IK2_CPU_LAZY=0`: 34.5 -> 36.2 tok/s); one GPU only. `IK2_CPU_LAZY=0`: such an expert is not copied into the cache afterwards either (the link carries less) |
| `IK2_CPU_Q8` | off | `1`: with `IK2_CPU`, missing Q8_0 experts (UD-Q4_K_XL's layers 20 to 23) are computed on the CPU too, not only NVFP4 ones |
| `IK2_LAZY_CPU` | off | `1`: with `IK2_CPU`, an expert still arriving from a background (lazy) copy is computed on the CPU instead of the GPU waiting for it |
| `IK2_LAZY_MAX`, `IK2_LAZY_PER` | 0, 0 (no limit) | the background copies in flight (batches) and the copies started in one layer visit; past either, a miss is only computed on the CPU. For a narrow PCIe link (8 GB laptop config: 2 and 1) |
| `IK2_LAZY_STREAM` | off | `1`: the background copies on a stream of their own |
| `IK2_ROOM_MIB` | 2048 (256 when every expert stays in VRAM) | the VRAM left free beside the expert cache at load; `auto`: 256 when the cache follows the GPU's free memory (`IK2_VRAM_FOLLOW`), else `IK2_ROOM_DISPLAY_MIB` (384) when a monitor is on the GPU (NVML's display active), 256 when none is |
| `IK2_VRAM_FOLLOW` | on under Windows where it can be (NVML, one GPU, one sequence, CUDA 12.5+'s virtual memory management; not when every expert stays in VRAM); off elsewhere | `0`: the expert cache keeps the size it took at load (`1` turns it on outside Windows, where no driver moves a buffer to host memory). On, before each request and every 32 tokens, it gives back chunks of its VRAM when the GPU has under `IK2_FOLLOW_FREE_MIB` - 100 MiB free (NVML's count, what nvidia-smi shows) or when Windows has put some of the engine's device buffers in host memory (the GPU Process Memory counter's Non Local Usage past its value after the first request), and takes them again, up to its size at load, once 384 MiB more than that is free and a minute has passed. A slot keeps its address (the range stays reserved); its expert is dropped as an eviction would. A NOTE line says each change |
| `IK2_KV_GROW` | on where `IK2_VRAM_FOLLOW` is, past an 8K context | `0`: every full layer's KV rows get their memory at load, as before. On, each full visit's K and V is a reserved range of addresses with memory under its first 8,192 rows; the next rows get theirs as the conversation reaches them (4,096 at least, 1,024 ahead of the write; at a request's start for its whole prompt), the expert cache giving back what the GPU lacks for them. A short chat at 128K then reads its prompt as fast as at 64K (an RTX 5070 Laptop 8 GB: 5.6K tokens in 7–8 s instead of 15–19, 40K in 49 s instead of 112). Rows once backed stay backed until the engine ends. It replaces `IK2_KV_LEND` (the unused rows have no memory to lend) |
| `IK2_KV_GROW_FIRST` | 8192 | the rows `IK2_KV_GROW` backs at load (at least 256, rounded up to the driver's granularity) |
| `IK2_AUTO` | on | plug and play: where every expert, the dense weights and the K / V cache at the context fit in VRAM only with an FP8 K / V cache, the engine sets `IK2_KV=fp8` alone (NVIDIA L4, 24 GB, at 131K); where every expert fits, a looped model (Inkling-2-Mini) also gets `--chunk 4096` if its scratch fits beside them (a lent chunk would take resident experts' room: the L4 read 5,500 tokens at 1,138-1,424 tok/s in lent chunks, 1,783 at 4096); where they do not fit even so (Inkling-2-Mini on 8, 12 or 16 GB), it sets `IK2_DENSE=q8`, `IK2_ROOM_MIB=auto`, `IK2_GATE_TILE=64`, `--chunk 512`, `IK2_KV=fp8` where an FP16 K / V cache at the context would take over a quarter of the free VRAM, and `IK2_LEND_CHUNK=1024` where the GPU has less free than the dense weights and three layers of the biggest experts, `IK2_LEND_CHUNK=8192` where it has the dense weights and 5.8 such layers free or more (an NVIDIA L4 with 7.24 GiB free: 5,500 / 12,000 / 37,000 tokens at 1,392 / 1,502 / 1,199 tok/s instead of 921 / 1,332 / 1,182, decode 3-9% slower; with 6.24 GiB the bigger rings left too little to lend) (a 4 GB card: the sliding layers' rings sized for 4,096-token chunks took ~280 MiB of its cache; for 1,024, ~40 MiB more than for 512); where the CPU has the lane's kernels also the CPU lane: `IK2_CPU=1 IK2_CPU_Q8=1 IK2_LAZY_CPU=1 IK2_LAZY_MAX=2 IK2_LAZY_PER=1`, with `IK2_UP_MS=5` where the host -> GPU link measures under 40 GB/s (RTX 5070 Laptop: 21.6 tok/s without the lane, 34 with it), and off Windows `IK2_KV_GROW=1` with `IK2_VRAM_FOLLOW=1` and `IK2_FOLLOW_FREE_MIB=256` (Windows' defaults but 256 MiB kept free, not 400; the rows past 8K get their memory from the cache, so without the follower a 32K prompt died on an 8-16 GB card). Everywhere: `--threads` the physical cores where there are fewer than 8, `IK2_BATCH_PREFILL=1`, `IK2_Q8_UNROLL=1`. Each only where it was left unset (one set by hand wins); the start prints what it set. `0`: none of them |
| `IK2_RAM_CHECK` | on | where the experts go to pinned host memory (a card that cannot hold every expert: Inkling-2-Mini's 14.7 GiB on 8 to 16 GB), the start stops at once, saying what to do, where it could not work: a PC with less RAM in all than the experts, half a GiB and 2 GiB for the system, or less left to commit than the experts and half a GiB (Windows: RAM + page file left, past which the allocation fails minutes into the load; Linux: `MemAvailable` + `SwapFree`). Less RAM free than that right now is only a note: the system moves other programs' memory out to make room (an RTX 5070 Laptop with 31.4 GiB and 14.4 GiB free runs). `0`: no check |
| `IK2_LEND_CHUNK` | 4096 | a looped model's long prompt (Inkling-2-Mini) runs in chunks of up to this many tokens, their scratch lent by the expert cache for the prompt; the passes even (5,500 tokens: 2 of 2,750). Every expert not in VRAM streams in once a chunk, so fewer chunks copy less: on an RTX 5070 Laptop 8 GB at 131K, 522 tok/s at 2048, 700 at 4096 (52.7 GiB copied instead of 77.8). The sliding layers' rings are sized for it at load: 4096 takes 37 of the decode cache's 763 slots, 8192 took 112 and the chunk no longer fit. Plug and play sets 8192 where the GPU has the dense weights and 5.8 layers of the biggest experts free (`IK2_AUTO`). The pool that lends the biggest chunk lends it, keeping two layers' slots and 80 for the prefetch; where no pool can, one layer's and 16 (the prompt then without the prefetch, which such a pool runs without anyway): an NVIDIA L4 as a 6 GB card lent nothing before and read 5,500 tokens in 11 passes of 512 (259 GiB copied, 201 tok/s). `0`: off. Where the budget cannot give each pool a layer's experts even merged (a 4 GB card: Inkling-2-Mini's 128 experts of 8.1 MiB are 1,033 MiB), the pools go down to 32 slots and a prompt's layer runs its experts in groups that fit, a token's misses on the CPU lane: an RTX 5070 Laptop as a 4 GB card (3.62 GiB free, 96 + 32 slots) read 5,500 tokens at 255 tok/s and wrote 22 tok/s, where the engine stopped before ("--cache-gb too small") |
| `IK2_LEND_KEEP` | 26 | the slots a pool keeps when it lends a prompt's chunk where it is too small to keep anything the next pass would find again: tried after the two keeps above (two layers' slots and 32, one layer's and 16), taken only where it needs a quarter of the passes fewer or less. The pool's layers then run their experts in groups (`IK2_GROUP_PP`), as the original engine reads a prompt in big chunks whatever its cache. `0`: off |
| `IK2_GROUP_PP` | on | a prompt's layer whose experts do not fit in its pool at once runs them in two groups at a time of half the pool's slots: a group's misses never go in the slots of the group before, so the next group copies in while the one before computes (before: the link waited at every group's end for its GEMMs). `0`: one group at a time |
| `IK2_GROUP_ALWAYS` | on | a prompt's layer whose pool holds its experts but not two layers' (no prefetch: `prefetch_layer` needs two layers' slots and 16) also runs them in groups as `IK2_GROUP_PP` does, where that makes two groups of 8 or more. An NVIDIA L4 with 5.6 GiB free (181 slots kept beside a lent chunk) read 5,500 tokens at 772 tok/s in one group, 919 in groups (5.8 GiB: 781 -> 919), the same chunks and bytes copied, the logits equal to the bit. The same sums in the same order. `0`: one group where the pool holds the layer's experts |
| `IK2_TG_ZC` | 0 | the token graph (decode on the cache path): up to this many of a visit's misses the GPU runs itself, its expert kernels reading the blocks from host memory over PCIe, instead of the CPU lane (the staged misses excepted). Meant for CPUs with few cores, where the lane is a token's slowest part (an L4 as an 8 GB card: 24.5 tok/s on 6 cores, 20.1 on 4); the end of the run prints how many were read from host memory. Measured slower on the L4 at 7.0 GiB free (4 cores: 21.2 tok/s off, 19.6 at 1, 17.0 at 2; 12 vCPU: 26.1, 21.4, 17.4): the GPU's reads over PCIe hold up the visit more than the lane does, so it stays off. The GPU's sums of an expert are not the lane's to the bit. `0`: off |
| `IK2_FOLLOW_FREE_MIB` | 400 under Windows, 256 elsewhere | the GPU memory `IK2_VRAM_FOLLOW` keeps free (under Windows the desktop and other programs take VRAM, and WDDM moves buffers to host memory when it runs short; elsewhere no driver does: at 400 an NVIDIA L4 with 5.45 GiB free had 379 cache slots instead of 413) |
| `IK2_BLAS_WS_MIB` | 32 | cuBLAS's workspace, given at load so a long prompt never needs new VRAM mid-way |
| `MANTISSA_VISION_LEND_MB` | set by the server | the on-demand image encoder's need (what `mantissa-vision --measure` found, with a `"vision"` entry that has `"gpu": true` and no `"resident"`). With `IK2_VRAM_FOLLOW` on, mantissa-ik2 lends it: before the encoder starts (`VLEND`) the expert cache gives back what the GPU lacks for it plus 128 MiB, and does not grow while it runs; after it ends (`VRECLAIM`) the cache takes those chunks again. INFO's `vision_lend` is the need when the free VRAM and the cache can hold it, else 0 (the server then keeps the encoder on the CPU). A picture that finds the GPU short at that moment is read on the CPU that once |
| `MANTISSA_VISION_CPU_MAX_TOKENS` | 1024 | the server: the image tokens a picture gets at most when the image encoder runs on the CPU and the `"vision"` entry sets no `"max_tokens"` (mtmd scales the picture down to it, keeping its shape). Inkling 2's projector allows 4096, and a full-size screenshot took ~80 s on a laptop's CPU. `0`: the projector's own limit |
| `IK2_FOLLOW_CHUNK_MIB` | 64 | the pieces in which the cache's VRAM is given back and taken again |
| `IK2_VRAM_LOG` | off | `1`: the GPU's memory (used, free, this process's in host memory) on stderr at load, at each request's start, after its prompt, every 128 tokens and at its end |
| `MANTISSA_BALLAST_MIB` | 0 | tests only: `mantissa` (Qwen4) takes this many MiB of VRAM before it loads and holds them until it ends, so a card acts as a smaller one (an 8 GB one with 2048 as a 6 GB one). `tools/tier_bench.py` sets it for each row; the setup, given it in `--env`, writes the settings of the card it leaves |
| `IK2_SUP` | 16384 (4096 when VRAM is short) | the tokens of one layer-major prompt pass (each pass copies every expert it misses once); a pass's scratch (~280 KB a token) comes out of the expert cache |
| `IK2_PF_P` | `0.999` | the prompt prefetch: an expert is copied ahead when the chance that some token of the layer picks it is at least this |
| `IK2_WGMMA` | on | `0`: the mma.sync attention on Hopper too (the wgmma one needs a build with sm_90a) |
| `IK2_ALLOC` | mmap + register | `hostalloc`: the experts' host memory by `cudaHostAlloc`, which pins ~3 GiB/s (load 110-190 s instead of ~50-75 s) |
| `IK2_HOST` | pinned; `mmap` when every expert stays in VRAM | `mmap`: the experts read through the page cache instead of pinned (for a host without the RAM: unusably slow from network storage, 0.34 tok/s). With every expert in VRAM they are copied there straight from the mapped files and no pinned copy is kept (Inkling-2-Mini loads in 3 s from the page cache) |
| `IK2_FAST` | on when every expert fits in VRAM | the resident token path (docs/INKLING2.md 8): every expert in VRAM, a token's launches with nothing from the host between its embedding and its logits. `0`: tokens take the cache path |
| `IK2_GRAPH` | on | `0`: the resident path's launches one by one instead of a CUDA graph a token (for profiling: nsys does not see inside a graph) |
| `IK2_ATTN_MMA` | `1` | a token's attention on the tensor cores, a warp straight from the KV cache (65,536 tokens deep on an RTX 3090: 63 -> 77 tok/s with an FP16 cache, 53 -> 84 with FP8). `0`: the scalar kernels; `2`: the layers without a window only |
| `IK2_EXPERT_MMA`, `IK2_EXPERT_MMA_SPLIT`, `IK2_EXPERT_MMA_SPLIT_DOWN` | `1`, `8`, `4` | a token's NVFP4 experts on the tensor cores straight from their blocks (resident path): the gate / up input as two FP16 limbs in two columns, a code times its scale exact in FP16, FP32 sums. A group of 16 rows is a block of `SPLIT` warps, each a stride of the 64-value blocks (the weights in flight). One RTX 3090, Inkling-2-Mini: 121 -> 127 tok/s. `0`: the scalar kernels (also what Q8_0 experts take) |
| `IK2_DRAFT_WIDTH` | `5` | `--draft` on Inkling-2-Mini's resident path: the widest window a step verifies (the anchor and its drafts, 2 .. 8) |
| `IK2_DRAFT_ADAPT`, `IK2_DRAFT_PROBE`, `IK2_DRAFT_DECAY` | `1`, `8`, `0.85` | the controller: a window only when its expected tokens over its measured time beat a plain token's; after `PROBE` plain tokens one window to look at the acceptance again; `DECAY` how fast the acceptance is forgotten. `IK2_DRAFT_ADAPT=0`: always `IK2_DRAFT_WIDTH` wide |
| `IK2_DRAFT_CTX` | the context | the positions the drafter's layer without a window sees (the last ones; its cache FP16, 4 KB a position): `65536` keeps 262144 resident on a 24 GB card |
| `IK2_SLOT_KEEP` | `8` | `--serve` (one request at a time): a conversation another request would throw away (an agent's side call: a summary, a sub-task, a picture's description) is kept in host RAM first - the full layers' KV before its last prompt's end, that point's conv histories and sliding windows, the drafter's context - and a later request that goes on from it gets it back in a copy instead of reading its prompt again (one RTX 4090, Inkling-2-Mini with the drafter: 54.5k tokens are 1.15 GiB, parked in 0.1-0.4 s and back in 0.07 s against 12 s read again; the answers the same). Conversations of 2048 tokens or more; at most this many, the least recently used given up first. `0`: off |
| `IK2_SLOT_RAM_GB` | half the free RAM | the most `IK2_SLOT_KEEP` holds, GiB. Unset: half of the RAM free (Windows: and commit) over a reserve (`IK2_PARK_RESERVE_GIB`), counting what is held |
| `IK2_PARK_RESERVE_GIB` | 4 (1 with pinned experts) | the RAM `IK2_SLOT_KEEP` leaves free. With pinned experts most of the engine's memory is locked: on a 31 GB laptop running the 8 GB config 1.5-5 GB are available, and 4 refused every conversation (~0.2 GiB for 5.6K tokens). Only with `IK2_HOST=mmap` does the engine trim its working set to make room (the model file's pages, which there are the experts); with pinned experts it hands back the mapped file's pages once after the load and never trims the rest (the CPU lane's memory, the heap and the snapshots would go to the pagefile) |
| `IK2_BLOCK`, `IK2_BLOCK_CHECK` | `1`, `0` | `0`: a verify window through forward() instead of the block path; `n`: the first n windows through both, their logits compared |
| `IK2_SLOTS_CHECK` | `0` | with `--parallel` > 1 on the resident path, run the first `n` batched decode steps through both `fast_slots()` and solo `forward()` on identical state and log max `|dlogit|`, per-row KL, and argmax differences to stderr |
| `IK2_RG_SLOTS` | 96 tokens' picks | with every expert in VRAM, a prompt of up to this many slots (tokens x picks) has its experts read by groups - an expert's blocks once for up to 8 of its tokens - instead of decoded to FP16 for a GEMM (a chat turn of 12 new tokens 118 -> 56 ms). `0`: never |
| `IK2_CAND` | on | sampling takes the largest logits found on the device (a thousand and a few more) instead of the vocabulary's logits every token (100 -> 110 tok/s at temperature 1; the same tokens for the same seed). `0`: the logits |
| `IK2_FLASH`, `IK2_MV`, `IK2_GROUP`, `IK2_OVERLAP`, `IK2_PREFETCH`, `IK2_SCAN`, `IK2_RELB`, `IK2_BORROW` | on | A/B switches (`0`): the paths these replaced - the attention through logits in memory, few tokens' experts through the GEMMs, no grouping, copies on the compute stream, no prefetch, plain LRU in prompt passes, no relative-bias table, no scratch lent from the cache for long prompts |
| `IK2_DENSE` | FP16; `q8` when every expert stays in VRAM | `q8`: the dense weights kept as the GGUF's Q8_0 blocks (half an FP16 copy's bytes), a token's products straight over them, planar (`mv_q8p`); a prompt chunk decodes a matrix to FP16 for its GEMM. `f16`: the FP16 copy |
| `IK2_PROF`, `IK2_STATS` | off | each request's time by phase; where its experts came from (cached, prefetched, copied on a miss, the CPU) |
| `IK2_TRACE`, `IK2_POP_OUT`, `IK2_FORCE`, `IK2_LOGITS_OUT`, `IK2_MARGIN`, `IK2_VERIFY_CHECK`, `IK2_UP_MS`, `IK2_ALLOC_THREADS` | off | measurement: every layer's picks to a file; the pick counts (for `IK2_WARM`); fixed tokens fed (`--tokens` runs: two builds compared on the same text, and how often each one's pick agrees); every generated token's logits to a file (with `IK2_FORCE`: two builds' logits over the same tokens); the drafter's checks (`--draft`); the CPU lane's estimate of an expert's copy time; threads allocating host memory |

## The thinking level and the thinking budget

Two config settings shape the thinking, and only one of them counts tokens:

| Setting | What it is |
|---|---|
| `"thinking_budget"` | the cap on the thinking, in tokens (32768 by default; 0 = none). Past it the server closes the thinking at the next sentence or line end and the answer starts. Settings > Chat defaults > Thinking budget changes it without a restart |
| `"reasoning_effort"` | the thinking level a request gets when it names none: a word. Qwen4 takes `none`, `low`, `high` and `xhigh`; Inkling takes `none`, `low`, `medium`, `high` and `xhigh` |

A `reasoning_effort` the model does not take stops the start before the model loads, with a message that points to
`thinking_budget`.

## The loop guard

A quantized model, greedy above all, can fall into a loop: the same sentence, number sequence or block of code again
and again until `max_tokens`. The server watches every answer for one, in the thinking and in the answer, on both
models.

- **What counts as a loop:** the end of what was written is one block of 8-2048 tokens repeated exactly, back to back
  (4 times for a block under 32 tokens, 3 times for a longer one), over 96 tokens at least. In the thinking it takes
  more: 5 and 4 times, over 192 tokens at least (reasoning that drafts a plan again is not a loop). A table's rows,
  an array, a name used over and over or code lines alike are not exact copies of one block back to back, so they go
  on untouched. The check costs a few microseconds a token.
- **The first loop** (the first and second in the thinking): the repeats not sent yet are dropped and the model goes
  on from there with a mild repetition penalty (1.15 over the last 2 x the block's length, at least 128 tokens) for
  the next 2 x the block's length + 128 tokens; then the request's own sampling again.
- **A third loop in the thinking:** the thinking is closed (the model's own end-of-thinking token) and it answers,
  with the same short penalty at first. The thinking is never ended any other way: the answer always follows.
- **A second loop in the answer, or a fourth in all:** the answer ends there (`finish_reason` "stop"). When no answer
  text was written yet (a model without an end-of-thinking token, looping while it reasons), the answer says so in
  one line instead of ending empty.
- **Streaming:** the stream is at most 64 tokens behind the model. Tokens that repeat what came before them are held
  back only for that short tail; a block the model copies from earlier in its output (a draft written again, a
  restated plan) streams on as it is written. What was sent stays; a loop's repeats past the tail are cut from what
  follows.
- **Nothing changes without a loop:** the same engine calls with the same sampling, the same tokens.
- **Across turns (agents):** an agent can loop with every answer short and fine - the same tool call, the same result,
  the same call again. When a request ends with tool results and its last call (name, arguments and result all the
  same) is the 3rd of its kind among the last 12 calls since the user's last message, a short message follows that
  result, marked as the server's: the call gave nothing new, so use what is there, try a different approach or answer.
  Only that prompt changes; the model goes on. A command run again after an edit gives another result, so it does not
  count. The note is worded differently at the 3rd, 4th and 5th run; the last one says a block comes next. A call
  made again after those three notes is **blocked**: it never reaches the client, the server answers it in the prompt
  ("not run") with a firmer note and the model goes on in the same answer, its thinking started for it a step away from
  the call (worded differently each time). It is never stopped: if it writes the blocked call again, the same happens,
  a little hotter (temperature +0.15 a time from the 2nd, at most 1.5), until it does something else. A user's bare
  "continue" / "proceed" / "ok" does not start the count over, and the model is told at once which calls stay blocked.
  Within a row of the same call, a result that differs only in numbers or garbled bytes counts as the same (not for a
  wait with `sleep`). Blocks count in `/metrics`
  `loop_guard.tool_blocked` and `mantissa:loop_guard_tool_blocked_total`.
- **A conversation that repeats itself:** once one piece of the model's own text turns up in 3 of its messages (or
  one call with the same result has run 3 times), the prompt leaves out what the model already wrote: a sentence of
  its reasoning or a paragraph of its answer text that it wrote before, and a tool round whose calls and results all
  repeat earlier ones with nothing new said. The model then reads what it found once, not dozens of copies of the
  same thoughts to go on from (one long prompt held a sentence 543 times). Only the prompt changes, and each
  message depends only on the ones before it, so the next request's prompt starts the same and the cache holds.
  Counted in `loop_guard.collapsed` and `mantissa:loop_guard_collapsed_total`.
- **An answer that ends the turn with nothing new:** in a conversation that repeats itself a model can end its turn
  with its own words about the loop ("OK - the loop guard is right. Break out: use what I have") or with what it
  already said - and the agent stops there while the work is not done. Such an answer goes on: a short user message,
  marked as the server's, follows it ("do not stop here, the task is not done: take the next concrete step") and the
  model continues in the same answer. An answer with anything new in it - a finding, an answer to the user, one line
  of it - ends the turn as always, however short it is, and so does any answer after 3 such notes in one answer. An
  answer to the user is never kept going: when the request ends with a user message, not a tool result, the model is
  answering the user, and a sentence said again across user turns is the user asking the same kind of thing again,
  not a loop (#921). The reasoning is not re-opened: it was closed before the answer went out, so the model goes on
  in the answer's own channel (a client sees the answer continue, not its thinking rewritten, with a paragraph break
  before the continuation). Counted in `loop_guard.kept_going` and `mantissa:loop_guard_kept_going_total`.
- **A turn-end marker inside the thinking:** a model that quotes these markers, or writes about them, wrote them in its
  thinking - and there the server ended the turn (or the engine itself, at its EOS token): the thinking was cut off
  and the answer never came. Inside the thinking such a marker is the model's text, not the turn's end: the server
  skips the marker's token and the thinking goes on; at the engine's own end-of-sequence token it goes on from the
  quote with a short note as the server's (at most twice), and the thinking continues in its own channel. In the
  answer a marker other than the engine's own EOS token, written as text - quoted in inline code or a code fence, or
  inside a tool call's arguments - is text too; a marker spelled out of ordinary pieces in the answer's prose still
  ends it, and so does the engine's EOS token there (a call cut off by it is incomplete, not failed).

The server window gets a line for each loop broken (`[mantissa] loop guard: a 19-token block 5 times in the answer at
token 1,763: repeats dropped, a short repetition penalty`); the dashboard's Monitor marks that request (Loop guard,
on hover what it did) and counts the loops since the start, as do `/metrics` (`loop_guard`) and
`/metrics/prometheus` (`mantissa:loop_guard_*_total`; the notes across turns: `[mantissa] loop guard: `bash` 3 times with the
same arguments and result: a note after it`, `mantissa:loop_guard_tool_repeats_total`).

Off for the server: `MANTISSA_LOOP_GUARD=0`, or `"loop_guard": false` in the run config. A request can choose for itself
with `"loop_guard": false` (or `true`) beside its sampling fields (Chat Completions, Anthropic Messages).

## The Responses API

The `/v1/responses` cache, background queue and limits are server settings with their own page:
[RESPONSES.md](RESPONSES.md#settings-and-metrics).
