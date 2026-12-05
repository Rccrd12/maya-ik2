#!/usr/bin/env python3
"""tools/tier_bench.py - Qwen4-35B-A3B on smaller cards, measured on this one: the installed config run with the
settings the setup writes for a smaller card (mantissa.qwen4_tier), the VRAM above that held by the engine itself
(MANTISSA_BALLAST_MIB), then --bench.  An 8 GB laptop so measures the 8 and 6 GB rows of docs/MODELS.md without
other cards.  With --ram-gib the RAM is limited too (tools/ram_hog.py holds the rest), so a 32 GB PC acts as a 16 GB one.

    python tools/tier_bench.py                          # the 8 and 6 GB rows on this GPU
    python tools/tier_bench.py --cards 6 --ram-gib 16   # a 6 GB card in a 16 GB PC
    python tools/tier_bench.py --list                   # only print the settings each row would run with
    python tools/tier_bench.py --env MANTISSA_HC_NATIVE=1 --tag hc  # an arm: each row with that setting too
    python tools/tier_bench.py --prefill auto --tag auto            # an arm: each row with that prompt chunk

The installed config is not changed: each row's config is written to tier-bench/ (not among the installed models), its
--bench output kept as tier-bench/bench-<card>gb[-<ram>gb].txt, and a table of the rows printed and written to
tier-bench/summary.md.  Stop the server first (--bench refuses while it runs).  A row takes a few minutes.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import mantissa as M  # noqa: E402
import setup as S  # noqa: E402

OUT = ROOT / "tier-bench"


def set_arg(args: list, flag: str, value: str | None) -> list:
    """args with `flag` set to `value` (added when missing), or removed with its value when `value` is None."""
    args = list(args)
    if flag in args[:-1]:
        i = args.index(flag)
        del args[i:i + 2]
    if value is not None:
        args += [flag, value]
    return args


def tier_config(cfg: dict, card_gib: float, vram_gib: float) -> dict:
    """The installed config as the setup would write it for a card of `card_gib`, on a GPU of `vram_gib`: the tier's
    context, reserve and prompt chunk, the KV cache chosen for that context and card, and the ballast that leaves the
    engine that card's VRAM.  A card as big as this one or bigger: the config as it is."""
    out = json.loads(json.dumps(cfg))
    env = dict(out.get("env") or {})
    env.pop("MANTISSA_BALLAST_MIB", None)
    if card_gib < vram_gib - 0.25:
        t = M.qwen4_tier(card_gib)
        kv, resident = M.qwen4_kv(t["context"], card_gib)
        args = out.get("args") or []
        for flag, value in (("--max-context", str(t["context"])), ("--vram-reserve-mib", str(t["reserve_mib"])),
                            ("--prefill", t["prefill"]), ("--kv", kv),
                            ("--kv-resident", str(resident) if resident else None),
                            ("--kv-streaming", "off" if kv == "q4_0" else None)):
            args = set_arg(args, flag, value)
        out["args"] = args
        env["MANTISSA_BALLAST_MIB"] = str(int((vram_gib - card_gib) * 1024))
    out["env"] = env
    return out


def bench_row(cfg_path: Path) -> tuple[str, str]:
    """Runs --bench on `cfg_path`; (its summary lines, the whole output)."""
    r = subprocess.run([sys.executable, str(ROOT / "mantissa.py"), "--bench", "--plain", "--config", str(cfg_path)],
                       capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=str(ROOT))
    text = r.stdout + r.stderr
    keep = [x.strip() for x in text.splitlines() if re.search(r"decode|prefill|loaded in|\[X\]|ERR|stopped", x)]
    return "\n".join(keep[-12:]), text


def first_float(pattern: str, text: str) -> str:
    m = re.search(pattern, text)
    return m.group(1) if m else "-"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, help="the installed Qwen4 config (default: the most recently used)")
    ap.add_argument("--cards", default="8,6", help="the cards to act as, in GB (default 8,6; a 4 GB one does not start)")
    ap.add_argument("--ram-gib", type=float, help="limit the RAM to this many GiB in all (tools/ram_hog.py holds the "
                                                 "rest while the rows run), e.g. 16")
    ap.add_argument("--env", action="append", default=[], metavar="KEY=VALUE",
                    help="an engine setting added to every row (an arm of a test; repeat for more)")
    ap.add_argument("--prefill", help="every row's prompt chunk instead of its tier's (auto, 2048, 4096...)")
    ap.add_argument("--tag", default="", help="added to the rows' file names, so an arm keeps its own")
    ap.add_argument("--list", action="store_true", help="print each row's settings and exit")
    a = ap.parse_args()

    cfg_path = a.config or next((c for c in M.configs() if M.config_family(M.read_json(c)) == "qwen"), None)
    if cfg_path is None or not Path(cfg_path).is_file():
        print("no installed Qwen4 config: set it up first (./mantissa.sh --setup)")
        return 2
    cfg = M.read_json(Path(cfg_path))
    gpus = S.gpus()
    want = (cfg.get("gpu") or [0])[0]
    gpu = next((g for g in gpus if g["index"] == want), gpus[0] if gpus else None)
    if gpu is None:
        print("no NVIDIA GPU found (nvidia-smi)")
        return 2
    vram = float(gpu["vram_gb"])
    # a card's VRAM as nvidia-smi reports it: an 8 GB one ~7.96 GiB, so a "6 GB" row is 6 GiB less the same 0.04
    cards = [(float(c), min(vram, float(c) - max(0.0, round(vram) - vram))) for c in a.cards.split(",") if c.strip()]
    OUT.mkdir(exist_ok=True)
    rows = []
    hog = None
    if a.ram_gib:
        total, _ = M.mem_gb()
        take = total - a.ram_gib
        if take > 0.5:
            hog = subprocess.Popen([sys.executable, str(ROOT / "tools" / "ram_hog.py"), f"{take:.1f}"])
            print(f"tools/ram_hog.py holds {take:.1f} GiB: this PC acts as a {a.ram_gib:.0f} GB one")
            time.sleep(20)                              # (until it has written every page)
    try:
        for card, gib in cards:
            tcfg = tier_config(cfg, gib, vram)
            for kv in a.env:
                k, _, v = kv.partition("=")
                tcfg["env"][k.strip()] = v.strip()
            if a.prefill:
                tcfg["args"] = set_arg(tcfg["args"], "--prefill", a.prefill)
            args = tcfg["args"]
            val = lambda k: args[args.index(k) + 1] if k in args[:-1] else "-"   # noqa: E731
            name = f"{card:.0f}gb" + (f"-{a.ram_gib:.0f}gb" if a.ram_gib else "") + (f"-{a.tag}" if a.tag else "")
            what = (f"{card:.0f} GB: context {val('--max-context')}, reserve {val('--vram-reserve-mib')} MiB, prompt "
                    f"chunk {val('--prefill')}, KV {val('--kv')}, ballast "
                    f"{tcfg['env'].get('MANTISSA_BALLAST_MIB', '0')} MiB" + "".join(f", {x}" for x in a.env))
            print(what)
            if a.list:
                continue
            p = OUT / f"mantissa-qwen4-35b-{name}.json"
            p.write_text(json.dumps(tcfg, indent=1), encoding="utf-8")
            summary, text = bench_row(p)
            (OUT / f"bench-{name}.txt").write_text(text, encoding="utf-8")
            print(summary)
            rows.append((name, what, first_float(r"decode[^\n]*mean ([0-9.]+)", text),
                         first_float(r"prefill[^\n]*?: ([0-9]+) tokens/s", text)))
    finally:
        if hog is not None:
            hog.terminate()
    if rows:
        md = ["| Row | Settings | Decode, mean tok/s | Prefill, tok/s (first length) |", "| --- | --- | ---: | ---: |"]
        md += [f"| {n} | {w} | {d} | {pf} |" for n, w, d, pf in rows]
        (OUT / f"summary{'-' + a.tag if a.tag else ''}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
        print("\n".join(md))
        print(f"written: {OUT / ('summary' + ('-' + a.tag if a.tag else '') + '.md')} and each row's bench-*.txt")
    return 0


if __name__ == "__main__":
    sys.exit(main())
