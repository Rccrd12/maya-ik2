# Setting up

The setup in detail: what its first run does, starting again and updating, its options, and what to do if the build
fails. Back to the [README](../README.md).

## What the first run does

`./mantissa.sh` (`START-MANTISSA.bat` on Windows) sets up Qwen4-35B-A3B; Inkling 2 Mini has its own guide
([INKLING2-MINI.md](INKLING2-MINI.md)), and the Windows download in the releases runs it with no build. The first run
takes 20-40 minutes plus the download:

1. checks the PC (GPUs, driver, CUDA toolkit, compiler, RAM, CPU);
2. asks which GPUs to use (all of them by default, up to 16) and how much context (64K by default; 16K to 256K), and
   says where the KV cache will sit;
3. installs its Python packages into `.venv` and gets llama.cpp's source at a pinned commit (it lists both and asks);
4. compiles the engine for your GPU(s) (10-30 minutes, once);
5. **the model**: first it looks for the files on this PC, the way Lumo does - Hugging Face's cache (also Unsloth
   Studio's), LM Studio's models folders, then every drive (Downloads, Desktop, any folder) by the file's name or its
   exact size, leaving out Windows' and programs' folders, for at most 5 minutes (`--no-search` skips it). A file it
   finds is checked against its published sha256 and used where it is: hard-linked into the model folder (the same
   drive: one copy on the disk), linked to (another drive), or copied after a yes when Windows allows no link (that
   needs Developer Mode). A file of the same name that is another version (unsloth uploaded it again) is named and not
   used. What it does not find, it shows - the source, the size (28.7 to 36.2 GB in two files, by quant) and the exact `curl` commands -
   and downloads only when you answer `y` (or with `--download-model`); every file is checked against its published
   sha256. You can run the commands yourself instead, or use files you already have: `--model-dir DIR`, or
   `--import-model PATH` for files downloaded some other way (found by size and sha256, whatever their names);
6. builds the *pack* - the engine's index of the model files and the MTP drafter, about 1.5 GB, written into the
   model folder (a few minutes). The pack records the files, and a start refuses it if they change afterwards
   (`--repack` builds it again);
7. **pictures**: compiles the image encoder (10-20 minutes, once) and fetches the vision tower (0.9 GB, shown and
   asked first); `--no-vision` skips it;
8. writes `mantissa-<model>.json` and `run-mantissa-<model>.sh`, offers to measure whether the MTP drafter makes answers faster
   on this PC (10-40 minutes; `--drafting on|off` chooses without measuring), and starts the dashboard.

> **The start takes a minute or two**: the engine reads the experts into RAM and warms its caches.

**Linux: systemd-oomd.** Stock Ubuntu 22.04 and newer run `systemd-oomd`, which ends a desktop session's whole
terminal (Mantissa, and the setup's own tuning with it) when the session's memory pressure stays over 50% for 20 seconds.
Loading the experts into RAM reclaims the page cache and can cross that,
with RAM still free and nothing in `dmesg`; only the journal says `systemd-oomd killed ... process(es)` (issue #497).
`--check` and the setup warn when it runs. Stop it for the run with `sudo systemctl stop systemd-oomd` (it starts again
at the next boot), or exempt your user sessions for good with a drop-in, then log out and in:

```bash
sudo mkdir -p /etc/systemd/system/user@.service.d
printf '[Service]\nManagedOOMMemoryPressure=auto\n' | sudo tee /etc/systemd/system/user@.service.d/90-mantissa-oomd.conf
sudo systemctl daemon-reload
```

## Next time, and updating

**Next time**, just run `./mantissa.sh` again (or the model's `./run-mantissa-<model>.sh`): it starts right away, nothing is
downloaded twice, on the same screen - its dashboard shows the Monitor's numbers (the speed, where the experts live, the
GPUs, the requests), Tab its log. Ctrl+C stops it - and so does any other way of ending `mantissa.py`: `kill`, a
service manager, closing the terminal or the window, even a crash: the server and the engine end with it (the
engine keeps its conversation where there is time for that).

**Updating:** the dashboard's **About** says when a new version is out, and its **Update** button does it: Mantissa
downloads the new code (git), compiles only the engine files that changed and loads the same model again - the model
is not downloaded again, and your settings stay. By hand: `git pull`, then `./mantissa.sh`.
(The check asks GitHub for the latest release, at most every six hours; `MANTISSA_UPDATE_CHECK=0` turns it off.)

## Running Mantissa as a systemd service

Set the model up and start it by hand once first, then let a unit start it at boot. The unit runs the config the setup
wrote (`mantissa-<model>.json`, in the Mantissa folder):

```ini
[Unit]
Description=Mantissa
After=network-online.target
Wants=network-online.target

[Service]
User=you
WorkingDirectory=/path/to/mantissa
ExecStart=/path/to/mantissa/mantissa.sh --config /path/to/mantissa/mantissa-<model>.json
Restart=on-failure
RestartSec=30
TimeoutStartSec=3600
TimeoutStopSec=600

[Install]
WantedBy=multi-user.target
```

- **Time to start and stop.** A big model at a long context takes a long time to load (the engine pins its expert tier
  in RAM and warms its caches), and the more context you give it, the longer. systemd ends a unit that
  is not up inside `TimeoutStartSec` and starts it again, which then loads again, for ever. Set it well above the
  slowest start you have seen by hand (`TimeoutStartSec=infinity` turns it off). `TimeoutStopSec` is the time Mantissa has
  to save its conversations and free the GPUs after the stop signal; give a big model several minutes.
- **Run the calibration once, by hand, first.** A start measures nothing when nobody is there to wait (a service, a
  pipe, `--yes`): it prints one line naming what it skipped and starts with the engine's defaults. Run the
  calibration yourself in a terminal while the service is stopped (`./mantissa.sh --config mantissa-<model>.json
  --calibrate --no-start`). It loads the model a few times and keeps the answer in the config, so the service starts straight from it afterwards. A terminal start of the same config
  still measures what is missing, as before.
- **Logs.** The server's output (the same lines a terminal shows) goes to the journal: `journalctl -u mantissa -f`. The
  engine writes its own log to the file named by `"log"` in the config, `mantissa-<model>.log` beside it by default.
- The model needs the whole machine: stop the service before a calibration, a setup or `--check`, and do not start two
  units on the same GPUs.

## Options

`./mantissa.sh --help` lists them all. The ones used most:

| Option | What it does |
| --- | --- |
| `--setup` | set up again instead of starting the installed model |
| `--check` | only check this PC and exit |
| `--yes` | take the recommended answers (the model download still needs `--download-model`) |
| `--no-start` | set up, but do not start the dashboard |
| `--qwen-quant KEY` | which of unsloth's Q3 / Q4 GGUFs of Qwen4-35B-A3B, without asking: `qwen4-35b-iq3_xxs` (the least RAM) to `qwen4-35b-q4_k_xl`, `qwen4-35b` = UD-Q4_K_S ([MODELS.md](MODELS.md#qwen4-35b-a3b)) |
| `--model-dir DIR` | use the model's files you already have: their folder (it must be writable: the pack is written there) |
| `--import-model PATH ...` | use files downloaded some other way, in these folders or these files: found by size and sha256 (Inkling 2 Mini by its name and header) and linked into the models folder, nothing moved (`--copy` copies the ones no link can be made to) |
| `--no-search` | do not look for the model's files on this PC before downloading them |
| `--models-dir DIR` | where downloaded models go, each in a folder named after it |
| `--context N` | context length in tokens (default 65536) |
| `--gpu N` / `--gpus 0,1` | run on this one GPU, or split the layers across these GPUs (up to 16) |
| `--vram-reserve-mib N` | the VRAM left free beside the expert cache (default 1200) |
| `--env KEY=VALUE` | an engine setting kept in the config ([SETTINGS.md](SETTINGS.md)) |
| `--no-vision` | text only: no image encoder |
| `--calibrate` | measure whether the MTP drafter decodes faster on this PC and keep the faster (`--drafting on\|off` chooses without measuring) |
| `--port N`, `--host ADDR`, `--api-key KEY` | where the dashboard and the API listen (default `127.0.0.1:8080`), and the key they require |
| `--nvcc PATH`, `--host-compiler g++-12`, `--llama-dir DIR` | the CUDA toolkit, the C++ compiler and the llama.cpp checkout to build with |
| `--rebuild`, `--repack` | compile the engine, or build the pack, again |
| `--bench` | a standard speed test of the installed model |
| `--report` | write `mantissa-report.txt`: this PC, the setup and the engine's log, for a bug report |
| `--config FILE` | the installed config to start (`run-mantissa-<model>.sh` does this) |

## Web pages on another address

A browser stops a web page served from another address (a local chat client on `http://127.0.0.1:8090`, say) from
calling Mantissa's API unless Mantissa allows that page. List the pages in the config, `mantissa-<model>.json`:

```json
"cors_origins": ["http://127.0.0.1:8090"]
```

Exact addresses (scheme, host and port, no path); `["*"]` lets every page in - set an `api_key` with it, or any page
you open could use your model. It opens `/v1/*` and nothing else: the settings and the tools stay for Mantissa's own page.
Without it nothing changes. A new `--setup` writes the config again: add the line back after it.


## Giving the GPU back when idle

To share the PC with other GPU programs (another model server, games), let Mantissa unload the model after a while without
requests. In the config, `mantissa-<model>.json`:

```json
"idle_unload_s": 900
```

(`--idle-unload 900` on the server's command line does the same.) After that many seconds with no request running or
waiting, the engine ends: its GPU memory and the RAM it holds are given back. The dashboard and `/health` say
`unloaded`, and `/v1/models` still lists the model with the status `unloaded`. The next request loads the model again
- about a minute before its first token - and the experts in VRAM warm up again over the next answers. `0` (the
default): never. A new `--setup` writes the config again: add the line back after it.

## If the build fails

- **"nvcc ... cannot build for these GPUs":** Volta needs CUDA 12.x, Blackwell 12.8 or newer (Inkling needs Ampere or newer). The setup takes the
  newest installed toolkit that fits.
- **"unsupported GNU version":** `./mantissa.sh --setup --host-compiler g++-12` (install `g++-12` first).
- **`cuda_profiler_api.h` or `nvtx3/nvToolsExt.h` is missing:** Mantissa's CUDA build needs the profiler API and NVTX
  headers as well as `nvcc` and the runtime. Install those development components for your toolkit. With a split
  CUDA 13 toolkit, NVIDIA's official header wheels can also stay in a project-local folder:

  ```sh
  python3 -m pip install --target .cuda-headers \
    nvidia-cuda-profiler-api==13.3.27 nvidia-nvtx==13.3.29
  CPATH="$PWD/.cuda-headers/nvidia/cu13/include${CPATH:+:$CPATH}" ./mantissa.sh --setup
  ```

  Select wheel versions that match your toolkit. This include layout was checked with CUDA 13.3,
  `nvidia-cuda-profiler-api==13.3.27` and `nvidia-nvtx==13.3.29`; other CUDA major versions can use a different
  layout. Use the same `CPATH` when rebuilding after an update. No shared toolkit files need changing.
