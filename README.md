<h1 align="center">Mantissa</h1>

<p align="center"><b>Big mixture-of-experts models on small GPUs.</b><br>
<b>Qwen4-35B-A3B at 54–62 tok/s and Inkling 2 Mini at 35–40 tok/s, each on one 8 GB laptop GPU: about twice llama.cpp, and faster than Unsloth Studio and Strata.</b></p>

<h3 align="center"><a href="https://github.com/Rccrd12/mantissa/releases/latest/download/Mantissa-Setup.exe">⬇ Download for Windows</a></h3>

<p align="center">One installer, nothing else to set up: an NVIDIA RTX 20 or newer with 8 GB of VRAM, 32 GB of RAM, about 40 GB of disk.<br>
Double-click <code>Mantissa-Setup.exe</code>, start Mantissa from the Start menu, and the chat opens in your browser.</p>

<p align="center">
<a href="docs/models/qwen4-35b-a3b.md"><b>Qwen4-35B-A3B: the full guide</b></a> ·
<a href="docs/models/inkling-2-mini.md"><b>Inkling 2 Mini: the full guide</b></a> ·
<a href="#quick-start"><b>Quick start</b></a> ·
<a href="https://github.com/Rccrd12/mantissa/releases"><b>Releases</b></a>
</p>

Mantissa runs models that don't fit on your GPU from the GGUF files as Unsloth publishes them, computed as they are: no pruning, no requantizing. The experts that don't fit on the card stay in RAM, the ones the conversation is using are kept in VRAM, and the CPU computes the rest at the same time. Each model gets an engine built around its own shape, and each is plug and play: give it the model and a context size, and it picks the rest.

## Qwen4-35B-A3B

[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B): 35B parameters, 3B active, on one 8 GB GPU and 32 GB of RAM.

| RTX 5070 Laptop 8 GB, the same GGUF, 64K context | Decode | Reading a 5,500-token prompt |
|---|---:|---:|
| **Mantissa** | **54–61 tok/s** | **1,204 tok/s** |
| Unsloth Studio, automatic settings | 34–42 tok/s | 305 tok/s |
| llama.cpp b12966, best settings found | 29–30 tok/s | 769 tok/s |
| llama.cpp b12966, defaults | 29–31 tok/s | 307 tok/s |

Against [Strata](https://github.com/Niko1221/Strata) and its own smaller Qwen4 pack, in turns on another day: 49–56 tok/s against 23–27, and 1,178 tok/s against 242 on the long prompt. With a 128K context Mantissa still decodes at 48–62 tok/s. [All the numbers →](docs/models/qwen4-35b-a3b.md#against-other-engines)

* **Drafts with its own MTP block.** Two tokens per step, all checked by the model.
* **Learns the conversation.** The experts the text keeps using move into VRAM as you chat.
* **Reads pictures** with the model's own vision tower.
* **One installer on Windows.** [Mantissa-Setup.exe](https://github.com/Rccrd12/mantissa/releases/latest/download/Mantissa-Setup.exe) comes with the engine compiled: it checks the PC, finds or downloads the model and opens the chat. On Linux, `./mantissa.sh` builds and starts it.

**[Qwen4-35B-A3B: the full guide →](docs/models/qwen4-35b-a3b.md)** Benchmarks, setup, how it fits in 8 GB, limits.

## Inkling 2 Mini

[Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) by Thinking Machines: a 26B looped MoE, 128K of context on an 8 GB card.

<p align="center"><img src="assets/inkling2-mini-8gb-bench.svg" alt="On an RTX 5070 Laptop 8 GB with a 128K context, Mantissa decodes Inkling 2 Mini at 34 to 40 tok/s after a 5,500-token prompt, against 19.9 and 18.3 for llama.cpp with the best expert offload found (Q3 and Q4), 14.1 for the original engine and 7 to 8 for Unsloth Studio automatic settings. It reads a 37K-token prompt in 33 to 37 s, against 38.5 and 42.1 s for tuned llama.cpp and 2 min 05 s for Unsloth Studio automatic settings." width="860"></p>

* **About twice llama.cpp's best** on the 8 GB laptop at 128K (35–40 tok/s against 17–20), and faster on long prompts too: 37K tokens in 33–37 s.
* **From 24 GB down to 4 GB.** The fastest engine measured on the same file from 16 GB down, about 20 tok/s on 4 GB, and every expert in VRAM on a 24 GB card.
* **Plug and play.** At load it measures the VRAM, the PCIe link and the CPU, and sets itself.

**[Inkling 2 Mini: the full guide →](docs/models/inkling-2-mini.md)** Benchmarks on the laptop and from 24 GB down to 4 GB, setup, how it works, limits.

## The engine

* **Experts in RAM, a VRAM cache of the ones in use.** The cache follows the conversation, and it gives VRAM back when the desktop needs it.
* **The CPU computes the experts that miss.** Copying an expert over PCIe costs more than computing it where it sits, so the GPU and the CPU work side by side.
* **Drafting that doesn't change the answer.** Qwen4's MTP block and Inkling's DSpark drafter propose tokens, and the model checks every one.
* **Long contexts on small cards.** INT8 / FP8 KV caches that take memory only as the conversation grows, with most of it in RAM when VRAM is short.
* **A server and a dashboard.** OpenAI, Anthropic and Responses APIs with streaming, tool calls, pictures and thinking levels, plus a chat dashboard in the browser.
* **Windows and Linux**, on NVIDIA GPUs.

## Quick start

### Windows: the app

You need an NVIDIA RTX 20, 30, 40 or 50 series GPU with 8 GB of VRAM or more, the NVIDIA driver 580 or newer, 32 GB of RAM and about 40 GB free on an SSD.

1. Download **[Mantissa-Setup.exe](https://github.com/Rccrd12/mantissa/releases/latest/download/Mantissa-Setup.exe)** and double-click it. It installs for your user only, with no admin rights, and brings everything it needs: no CUDA toolkit, Visual Studio or Python. The installer isn't signed yet, so Windows may say it protected your PC: click **More info**, then **Run anyway**.
2. Start **Mantissa** from the Start menu. The first time it checks the PC, asks how long your conversations may be, finds Qwen4-35B-A3B if it's already on the PC or downloads it (34.2 GB, after showing you the size and asking), and builds its index.
3. The chat, the monitor and the models open in your browser at http://127.0.0.1:8080. Other programs can use the same model at `http://127.0.0.1:8080/v1` (OpenAI) or `/v1/messages` (Anthropic).

Closing Mantissa's window stops it.

### Linux, or from the source

**Qwen4-35B-A3B** (NVIDIA from Volta on, 8 GB of VRAM, 32 GB of RAM):

```bash
git clone https://github.com/Rccrd12/mantissa && cd mantissa
./mantissa.sh          # Windows: START-MANTISSA.bat
```

The first run checks the PC, builds the engine, asks before downloading the model (34.2 GB) and opens the dashboard on http://127.0.0.1:8080. More in [the Qwen4 guide](docs/models/qwen4-35b-a3b.md#quick-start).

**Inkling 2 Mini** (NVIDIA RTX 30 or newer, 4 GB of VRAM or more, 24 GB of RAM): built from the source on Linux and Windows: [the Inkling guide](docs/models/inkling-2-mini.md#build-from-source-linux-and-windows).

Both answer as an OpenAI- and Anthropic-compatible server. Numbers from your own card are welcome as a [Speed report](https://github.com/Rccrd12/mantissa/issues/new?template=speed_report.yml). The rest of the docs: [models](docs/MODELS.md), [setup](docs/SETUP.md), [settings](docs/SETTINGS.md), [Windows](docs/WINDOWS.md).

## Credits

The Inkling engine is based on [alesha-pro/maya-inkling-mini](https://github.com/alesha-pro/maya-inkling-mini), which built the Inkling engine for Inkling 2 Mini: the loop, the path that keeps every expert in VRAM, the tensor-core kernels for NVFP4 experts and attention, FP8 KV, and speculative decoding with the official DSpark drafter. That work is part of [Project Maya](https://github.com/mw00/project-maya) by Peasant Smith ([@mw00](https://github.com/mw00)) and the Maya contributors, which grew out of [Strata](https://github.com/Niko1221/Strata) by Niko1221. Most of the core is offered back to Project Maya in [mw00/project-maya#1095](https://github.com/mw00/project-maya/pull/1095).

Contributions to the original Inkling project that this one builds on:
* [@ImagineNotChetng](https://github.com/ImagineNotChetng): the 8 GB cache and CPU miss path, and `ik2-mini-8gb.json` ([#4](https://github.com/alesha-pro/maya-inkling-mini/pull/4)), which is where this project started.
* [@cobra91](https://github.com/cobra91): the Windows / CUDA 13 port and two-GPU expert parallel.
* [@PrasoonPratham](https://github.com/PrasoonPratham): Windows MSVC hardening ([#3](https://github.com/alesha-pro/maya-inkling-mini/pull/3)).
* [@joeldeteves](https://github.com/joeldeteves): `--parallel` continuous batching with a paged KV pool ([#5](https://github.com/alesha-pro/maya-inkling-mini/pull/5)).
* [@mkultraware](https://github.com/mkultraware): the Windows `serve_multi` fix and host-RAM conversation caching ([#10](https://github.com/alesha-pro/maya-inkling-mini/pull/10), [#11](https://github.com/alesha-pro/maya-inkling-mini/pull/11)).

Weights: [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) and its drafter by Thinking Machines, [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) by the Qwen team, GGUFs by [Unsloth](https://huggingface.co/unsloth). Mantissa is the engine [Lumo](https://github.com/Rccrd12/Lumo) runs for Inkling 2 Mini.

## License

The code is MIT, like the projects it comes from ([LICENSE](LICENSE), which keeps their copyright notices). The Inkling 2 Mini and Qwen4-35B-A3B weights are Apache 2.0.
