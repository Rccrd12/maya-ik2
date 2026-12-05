"""tools/mantissa_names.py - Mantissa's settings are MANTISSA_*; the names from before the rename (MAYA_*, and the older
STRATA_*) still work as fallbacks for now: the environment and a config's "env" take any of them, the code reads
MANTISSA_*, on disk and on screen they are MANTISSA_*.

    alias_env(os.environ)    every MAYA_X / STRATA_X that has no MANTISSA_X also sets MANTISSA_X (MANTISSA_X wins), so
                             what a program reads and what it starts (the engines) find the setting under the name they read
    env_in(cfg)              a config as read from disk: its "env" under the names the code reads
    env_out(cfg)             a config about to be written: its "env" under the names users see
"""
from __future__ import annotations

import os

NEW = "MANTISSA_"
OLD = ("MAYA_", "STRATA_")   # (the newer old name first: it wins over the older one)


def shown(name: str) -> str:
    """A setting's name as users see it."""
    for o in OLD:
        if name.startswith(o):
            return NEW + name[len(o):]
    return name


def read_as(name: str) -> str:
    """A setting's name as the code reads it (MANTISSA_*; the older names are the fallback)."""
    return shown(name)


def alias_env(env) -> None:
    """In place (os.environ too): every MAYA_X / STRATA_X that has no MANTISSA_X sets MANTISSA_X (the new name counts
    when more than one is set; MAYA_X over STRATA_X)."""
    for o in OLD:
        for k, v in list(env.items()):
            if k.startswith(o) and shown(k) not in env:
                env[shown(k)] = v


def all_names(name: str) -> tuple[str, ...]:
    """(MANTISSA_X, MAYA_X, STRATA_X) for a setting under any of its names; a name with none of the prefixes is its own."""
    m = shown(name)
    if not m.startswith(NEW):
        return (m,)
    return (m, *(o + m[len(NEW):] for o in OLD))


def lookup(env, name: str, default=None):
    """A setting from a dict/environment by any of its names (the MANTISSA_ one first).  A config in memory has its
    settings under the names the code reads (env_in), the shell and the dashboard under the names users see - code
    that reads a setting from either must not care which."""
    for k in all_names(name):
        v = env.get(k)
        if v is not None:
            return v
    return default


def export_env(target, env) -> None:
    """Put a config's "env" into `target` (a child's environment, os.environ) under every name, so a program that reads
    a setting as getenv("MANTISSA_X") and an older build that reads getenv("MAYA_X") each find it."""
    for k, v in sorted((env or {}).items(), key=lambda kv: str(kv[0]).startswith(NEW)):   # (a MANTISSA_ key last: it wins)
        for name in {str(k), *all_names(str(k))}:
            target[name] = str(v)


def own_models_dirs(root) -> list:
    """The setup's own download folders beside the project: Mantissa-data/models, and Maya-data/models from before the
    rename (the first is where a download goes, unless only the old one is there)."""
    from pathlib import Path
    new, old = Path(root).parent / "Mantissa-data" / "models", Path(root).parent / "Maya-data" / "models"
    return [old, new] if old.is_dir() and not new.is_dir() else [new, old]


OLD_EXES = {"maya": "mantissa", "maya-ik2": "mantissa-ik2", "maya-vision": "mantissa-vision"}


def renamed_exe(exe):
    """A program a config names by its name from before the rename (build/maya-ik2.exe) -> the renamed one beside it
    (build/mantissa-ik2.exe) when that one is there; anything else as it is."""
    if not isinstance(exe, str) or not exe:
        return exe
    from pathlib import Path
    p = Path(exe)
    stem, ext = (p.name[:-4], p.name[-4:]) if p.name.lower().endswith(".exe") else (p.name, "")
    new = OLD_EXES.get(stem)
    if new is None:
        return exe
    q = p.with_name(new + ext)
    return str(q) if q.exists() else exe


def resolve_exe(exe, root=None, windows=None):
    """The program a config names -> a path that runs, on this OS, from any working folder.  When it isn't there as
    written, the first of these that is: its name from after the rename (maya-ik2 -> mantissa-ik2), the name with .exe
    on Windows ("build/mantissa-ik2" in the docs' configs), the path under the repo root instead of the working
    folder, a Visual Studio build's Release folder.  None there: the name as written (the start says it's missing)."""
    if not isinstance(exe, str) or not exe:
        return exe
    import os
    from pathlib import Path
    win = os.name == "nt" if windows is None else windows
    p = Path(exe)
    stem, ext = (p.name[:-4], p.name[-4:]) if p.name.lower().endswith(".exe") else (p.name, "")
    stems = [OLD_EXES[stem], stem] if stem in OLD_EXES else [stem]
    exts = [ext] if ext else ([".exe", ""] if win else [""])
    root = Path(root) if root else Path(__file__).resolve().parents[1]
    dirs = [p.parent] if p.is_absolute() else [p.parent, root / p.parent]
    for d in dirs:
        for sub in ("", "Release"):
            for st in stems:
                for e in exts:
                    q = d / sub / (st + e) if sub else d / (st + e)
                    if q.is_file():
                        return str(q)
    return exe


def env_in(cfg):
    """A config as read from disk -> its "env" under the names the code reads (in place; returned).  Where a config
    has a setting under more than one name, the MANTISSA_ one counts (then MAYA_, then STRATA_).  A program it names
    by its name from before the rename runs as the renamed one when that is built, and a path written without .exe
    or relative to the repo runs on Windows and from any folder (resolve_exe)."""
    if isinstance(cfg, dict):
        if "exe" in cfg:
            cfg["exe"] = resolve_exe(cfg["exe"])
        if isinstance(cfg.get("vision"), dict) and "exe" in cfg["vision"]:
            cfg["vision"]["exe"] = resolve_exe(cfg["vision"]["exe"])
    e = cfg.get("env") if isinstance(cfg, dict) else None
    if isinstance(e, dict):
        out = {}
        for o in reversed(OLD):
            out.update({shown(k): v for k, v in e.items() if k.startswith(o)})
        out.update({k: v for k, v in e.items() if not any(k.startswith(o) for o in OLD)})
        cfg["env"] = out
    return cfg


def env_out(cfg):
    """A config about to be written -> a copy with its "env" under the names users see."""
    e = cfg.get("env") if isinstance(cfg, dict) else None
    if not isinstance(e, dict):
        return cfg
    return {**cfg, "env": env_in({"env": dict(e)})["env"]}


# ------------------------------------------------------------------ configs: mantissa-<model>.json (maya-<model>.json before)
CONFIG_PREFIXES = ("mantissa-", "maya-")


def bare_config_name(stem: str) -> str:
    """A config's name without its prefix (mantissa-qwen4-35b, or the older maya-qwen4-35b -> qwen4-35b)."""
    for p in CONFIG_PREFIXES:
        if stem.startswith(p):
            return stem[len(p):]
    return stem


def config_files(root) -> list:
    """The models' configs in a folder (not the <config>.shared-settings.json beside each): mantissa-*.json, and a
    maya-*.json from before the rename where no mantissa- config of that name is there."""
    from pathlib import Path
    found, seen = [], set()
    for prefix in CONFIG_PREFIXES:
        for p in sorted(Path(root).glob(prefix + "*.json")):
            if p.name.endswith(".shared-settings.json"):
                continue
            bare = bare_config_name(p.stem)
            if bare not in seen:
                seen.add(bare)
                found.append(p)
    return found


alias_env(os.environ)   # (importing this module is enough: an older MAYA_X / STRATA_X in the environment counts as MANTISSA_X)
