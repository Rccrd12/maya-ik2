"""mantissa.py --import-model <folder>: model files downloaded some other way (a download manager, a browser, a copy from
another PC, a Hugging Face cache) are found by what they are, not by what they are called.

A file matches a published file when its size is the published size (files whose size is not listed: a GGUF) and its
sha256 is the published one - whatever its name or folder; Inkling's, whose revision Mantissa does not pin, by their
names and their GGUF headers.  Matched files are used where they are: hard-linked into the folder layout the setup uses
(the same drive: one copy on the disk), or linked to (another drive), or copied (--copy) when no link can be made, and
recorded as verified.  Nothing is moved or deleted: the app or folder they came from keeps them.

The catalog is a list of dicts: {"label": the model's folder (relative to the models folder), "rel": the file's place
(relative to the models folder), "size": bytes or None, "sha": [lowercase sha256, ...]}.  No GPU, no network.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path

VERIFIED = ".mantissa-verified.json"          # the same record mantissa.py keeps: a file whose sha256 matched, by size and time
MIN_UNLISTED = 1 << 20                     # a GGUF the table lists by sha256 only is read from this size on
SHARED_SMALL = 16 << 20                    # a file below this that several models share is only placed beside a model


def sha256_of(path: Path, progress=None) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(64 << 20), b""):
            h.update(b)
            if progress:
                progress(len(b))
    return h.hexdigest()


def is_gguf(path: Path) -> bool:
    try:
        with open(path, "rb") as f:
            return f.read(4) == b"GGUF"
    except OSError:
        return False


def files_under(folder: Path) -> list:
    """Every file under folder (links followed), each real file once: (the path it was found by, its real path).  A
    link (a Hugging Face cache's snapshot -> blob) is found by its link's name; Mantissa's own bookkeeping is skipped."""
    seen, out = {}, []
    for root, dirs, names in os.walk(folder, followlinks=True):
        dirs.sort()
        for n in sorted(names):
            p = Path(root) / n
            if n == VERIFIED or n.endswith((".mantissa-import", ".incomplete", ".part", ".aria2", ".td", ".xltd", ".!ut")):
                continue                       # (a download that is not finished is not a file yet)
            try:
                st = p.stat()
            except OSError:
                continue
            key = (st.st_dev, st.st_ino) if st.st_ino else (str(p.resolve()),)
            if not p.is_file():
                continue
            real = p.resolve()
            via_link = os.path.normcase(os.path.abspath(p)) != os.path.normcase(str(real))
            if key in seen:                    # (the same file twice: a link and its target - the link is kept, so the
                i = seen[key]                  #  file is copied, never moved out from under a Hugging Face cache)
                if via_link and out[i][0] == out[i][1]:
                    out[i] = (p, real, st.st_size)
                continue
            seen[key] = len(out)
            out.append((p, real, st.st_size))
    return out


def by_name(entry: dict, real: Path) -> bool:
    """A catalog entry recognised by its name, not a sha256 (Inkling's files: Mantissa pins no revision of them), and
    the file there is it: a whole GGUF of its architecture ("check"), at least "least" bytes."""
    return whole_gguf(real, entry.get("check", ""), entry.get("least", 0)) is None


def find(folder: Path, catalog: list, progress=None, hashing=None, files=None) -> dict:
    """Match the folder's files (or `files`: [(path, real path, size)]) to the catalog: {"found": [(found path, real
    path, size, [entries])], "unmatched": [(path, size)]}.  progress(text): a line before a big file is read.  An entry
    with "names" is recognised by its name (by_name); one with "beside" only next to a file of that entry."""
    named = {n.lower(): e for e in catalog if e.get("names") for n in e["names"]}
    by_size, sha_only = {}, []
    for e in catalog:
        if e.get("names"):
            continue
        (by_size.setdefault(e["size"], []) if e["size"] is not None else sha_only).append(e)
    by_sha = {}
    for e in catalog:
        for s in e["sha"]:
            by_sha.setdefault(s, []).append(e)
    found, unmatched, beside = [], [], []
    for path, real, size in (files_under(folder) if files is None else files):
        if size == 0:
            continue
        e = named.get(path.name.lower())
        if e is not None:
            if e.get("beside"):
                beside.append((path, real, size, e))
            elif by_name(e, real):
                found.append((path, real, size, [e]))
            else:
                unmatched.append((path, size))
            continue
        candidates = size in by_size or (sha_only and size >= MIN_UNLISTED and is_gguf(real))
        if not candidates:
            unmatched.append((path, size))
            continue
        if progress and size >= (256 << 20):
            progress(f"  reading {path.name} ({size / 1e9:.1f} GB) ...")
        digest = sha256_of(real, hashing)
        hits = [e for e in by_sha.get(digest, []) if e["size"] in (None, size)]
        if hits:
            found.append((path, real, size, hits))
        else:
            unmatched.append((path, size))
    for path, real, size, e in beside:                 # (a generic name - mmproj-BF16.gguf - only beside its model)
        if any(f.parent == path.parent and h["rel"] == e["beside"] for f, _, _, hs in found for h in hs) \
                and by_name(e, real):
            found.append((path, real, size, [e]))
        else:
            unmatched.append((path, size))
    return {"found": found, "unmatched": unmatched}


def choose(found: list) -> tuple:
    """Where each found file goes: ([(found path, real path, size, [entries to place])], [(path, [labels])] for the
    files shared by several models that no model of the folder claims).  A hash several models list (a shared vision
    file) goes to the models the folder holds other files of; with none it is only placed when exactly one lists it."""
    labels_with_big = {e["label"] for _, _, size, hits in found if size >= SHARED_SMALL and len(hits) == 1
                       for e in hits}
    placed, shared, taken = [], [], set()
    for path, real, size, hits in found:
        every = hits
        if len({e["label"] for e in hits}) > 1:
            hits = [e for e in hits if e["label"] in labels_with_big]
        if not hits:
            shared.append((path, sorted({e["label"] for e in every})))
            continue
        key = tuple(sorted(e["rel"] for e in hits))
        if key in taken:                       # (a second copy of the same file in the folder)
            continue
        taken.add(key)
        placed.append((path, real, size, hits))
    return placed, shared


def same_drive(a: Path, b: Path) -> bool:
    try:
        return a.stat().st_dev == b.stat().st_dev
    except OSError:
        return False


def record(dest: Path) -> None:
    """dest's sha256 matched: remember it as mantissa.py does (its size and modification time), so it is not read again."""
    book_path = dest.parent / VERIFIED
    try:
        book = json.loads(book_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        book = {}
    st = dest.stat()
    book[dest.name] = {"size": st.st_size, "mtime_ns": st.st_mtime_ns}
    book_path.write_text(json.dumps(book, indent=1), encoding="utf-8")


def place(path: Path, real: Path, size: int, entries: list, models: Path, copy: bool, say=None) -> dict:
    """Put one found file at its place(s) in the models folder without moving it (its other app, or its folder, keeps
    it): link_or_copy - a hard link on the same drive, a link to it on another, a copy only when copy says so.
    Returns {"linked": n, "copied": n, "skipped": [text], "unlinked": [entries not placed: no link, no copy]}."""
    out = {"linked": 0, "copied": 0, "skipped": [], "unlinked": []}
    for e in entries:
        dest = models / e["rel"]
        if dest.exists():
            try:
                same = dest.samefile(real)
            except OSError:
                same = False
            if same:
                record(dest)
                continue
            out["skipped"].append(f"{e['rel']} is there already ({dest.stat().st_size:,} bytes); not replaced "
                                  f"(move it away to use {path.name})")
            continue
        done = link_or_copy(real, dest, size, copy)
        if done is None:
            out["unlinked"].append(e)
            continue
        out["copied" if done == "copied" else "linked"] += 1
        record(dest)
    return out


def report_lines(catalog: list, placed: list, models: Path) -> tuple:
    """(have, missing): per model the files found in this run or there before -> [(label, [present names], [missing
    names])] for the models at least one file of which was found."""
    got = {}
    for _, _, _, hits in placed:
        for e in hits:
            got.setdefault(e["label"], set()).add(e["rel"])
    have, missing = [], []
    for label in sorted(got):
        names = {e["rel"]: e for e in catalog if e["label"] == label}
        absent = sorted(Path(r).name for r in names if r not in got[label] and not (models / r).exists())
        have.append((label, sorted(Path(r).name for r in got[label])))
        missing.append((label, absent))
    return have, missing


# ------------------------------------------------------------------------------------ the search of the PC
# A model's files already on this PC, downloaded by another app or by hand, are looked for as Lumo looks for Inkling's
# (Lumo's windows/src-tauri/src/mantissa.rs: find_model_file, elsewhere, scan): the same places in the same order and
# the same folders left out, so both find the same files.
#   1. Mantissa's own models folders (mantissa.py: link_published, the other setups here);
#   2. where other apps keep the same file (`elsewhere`): the Hugging Face cache (HF_HUB_CACHE, HF_HOME/hub,
#      ~/.cache/huggingface/hub: huggingface_hub's, Unsloth Studio's), the repository's snapshots; LM Studio's models
#      folders, by publisher and repository;
#   3. every drive (`drives`, `scan`), by the file's name - and here also by its exact published size, so a file the
#      browser saved as "x (1).gguf" is found too - within SCAN_BUDGET, SCAN_DEPTH folders deep, leaving SKIP out.
# What is found is checked before it is used (its published size, then its sha256: never assumed), and used where it
# is: hard-linked into the model's folder (the same drive), or linked to (another drive), or copied after a yes.

SKIP = frozenset({"windows", "program files", "program files (x86)", "$recycle.bin", "system volume information",
                  "recovery", "$windows.~bt", "$windows.~ws", "node_modules", ".git", "winsxs", "temp"})
# (Linux and WSL: the system's own folders at the top of /; and, by `away_mounts`, what is mounted from elsewhere - the
# network, memory, and the Windows drives WSL mounts: slow to read through WSL, and Windows' side searches them itself)
SKIP_ROOT_POSIX = frozenset({"proc", "sys", "dev", "run", "boot", "snap", "usr", "lib", "lib32", "lib64", "libx32",
                             "bin", "sbin", "etc", "var", "tmp", "lost+found"})
AWAY_FS = frozenset({"9p", "drvfs", "nfs", "nfs4", "cifs", "smb3", "smbfs", "fuse.sshfs", "fuse.rclone", "davfs",
                     "proc", "sysfs", "tmpfs", "devtmpfs", "overlay", "squashfs", "autofs", "cgroup", "cgroup2"})
SCAN_DEPTH = 14
SCAN_BUDGET = 300.0                                    # seconds


def hubs(env=None, home: Path | None = None) -> list:
    """The Hugging Face caches, in Lumo's order: HF_HUB_CACHE, HF_HOME/hub, ~/.cache/huggingface/hub."""
    env = os.environ if env is None else env
    home = Path.home() if home is None else home
    out = []
    if env.get("HF_HUB_CACHE"):
        out.append(Path(env["HF_HUB_CACHE"]))
    if env.get("HF_HOME"):
        out.append(Path(env["HF_HOME"]) / "hub")
    out.append(home / ".cache" / "huggingface" / "hub")
    return list(dict.fromkeys(out))


def lm_studio_dirs(home: Path | None = None) -> list:
    home = Path.home() if home is None else home
    return [home / ".lmstudio" / "models", home / ".cache" / "lm-studio" / "models", home / "lm-studio" / "models"]


def elsewhere(name: str, repo: str, folder: str = "", env=None, home: Path | None = None) -> list:
    """Where other apps keep the file `name` of the Hugging Face repository `repo` (its `folder` in it): the paths to
    look at, in order - each Hugging Face cache's snapshots of the repo, then LM Studio's <publisher>/<repo> and
    lmstudio-community/<repo name> (with and without the repo's folder)."""
    sub = f"{folder}/{name}" if folder else name
    places = []
    for hub in hubs(env, home):
        snaps = hub / f"models--{repo.replace('/', '--')}" / "snapshots"
        try:
            places += [s / sub for s in sorted(snaps.iterdir())]
        except OSError:
            pass
    short = repo.rsplit("/", 1)[-1]
    for lm in lm_studio_dirs(home):
        for base in (lm / repo, lm / "lmstudio-community" / short):
            places += [base / sub] + ([base / name] if folder else [])
    return places


def drives() -> list:
    """Where the search of every drive starts: Windows' drives C: to Z:; elsewhere the home folder, then /."""
    if os.name == "nt":
        return [Path(f"{c}:\\") for c in "CDEFGHIJKLMNOPQRSTUVWXYZ" if os.path.isdir(f"{c}:\\")]
    return list(dict.fromkeys([Path.home(), Path("/")]))


def away_mounts(mounts: str = "/proc/mounts") -> set:
    """Linux: the folders where AWAY_FS file systems are mounted (none elsewhere)."""
    try:
        lines = Path(mounts).read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return set()
    out = set()
    for line in lines:
        parts = line.split()
        if len(parts) >= 3 and parts[2] in AWAY_FS and parts[1] != "/":
            out.add(parts[1].replace("\\040", " "))
    return out


def scan(roots: list, want, budget: float = SCAN_BUDGET, depth: int = SCAN_DEPTH, enough=None, progress=None,
         skip=SKIP, away=None) -> list:
    """Every file under roots that want(name, size) takes, as [(path, size)]: folders SKIP names are left out (any
    case, at any depth), so are links and junctions to folders (they lead to folders searched anyway, or in circles);
    no deeper than `depth`, no longer than `budget` seconds.  enough(found): stop early.  progress(folders, path):
    now and then."""
    import time
    started = last = time.monotonic()
    found, folders = [], 0
    seen = {os.path.normcase(os.path.abspath(m))       # (a folder in `seen` is not read: what is mounted from away)
            for m in (away_mounts() if away is None and os.name != "nt" else (away or ()))}
    stack = [(Path(r), 0) for r in reversed(roots)]
    while stack:
        now = time.monotonic()
        if now - started > budget or (enough and enough(found)):
            break
        here, level = stack.pop()
        key = os.path.normcase(os.path.abspath(here))
        if key in seen:
            continue
        seen.add(key)
        folders += 1
        if progress and now - last > 2:
            last = now
            progress(folders, here)
        try:
            entries = list(os.scandir(here))
        except OSError:
            continue
        for e in entries:
            try:
                if e.is_dir(follow_symlinks=False):
                    lower = e.name.lower()
                    if (level < depth and lower not in skip and not e.is_symlink()
                            and not getattr(e, "is_junction", lambda: False)()
                            and not (level == 0 and os.name != "nt" and here == Path("/") and lower in SKIP_ROOT_POSIX)):
                        stack.append((Path(e.path), level + 1))
                    continue
                size = e.stat().st_size if e.is_file() else None   # (a link to a file: the file's size)
            except OSError:
                continue
            if size is not None and want(e.name, size):
                found.append((Path(e.path), size))
    return found


def whole_gguf(path: Path, arch_prefix: str = "", least: int = 0) -> str | None:
    """Why `path` is not a whole GGUF file (of an architecture starting with arch_prefix), or None when it is: its own
    tensor directory says how long it must be (a download cut short is shorter)."""
    try:
        size = path.stat().st_size
        if size < least:
            return f"{size:,} bytes, too small"
        from gguf_reader import GGUFFile
        g = GGUFFile(path)
    except Exception as e:                             # noqa: BLE001 - a partial header raises anything
        return f"not a whole GGUF file ({e})"
    arch = str(g.metadata.get("general.architecture") or "")
    if arch_prefix and not arch.startswith(arch_prefix):
        return f"a GGUF of {arch or 'another model'}"
    need = (g.data_start + max(t.offset + (t.expected_bytes() or 0) for t in g.tensors) if g.tensors
            else g.header_end)
    return None if size >= need else f"short: {size:,} of {need:,} bytes"


def link_or_copy(src: Path, dest: Path, size: int, may_copy: bool) -> str | None:
    """Put the file src at dest without moving it (its other app keeps it): a hard link on the same drive (one copy on
    the disk), else a link to it (another drive: the file stays used where it is), else - may_copy - a copy.  What
    was done ("linked", "linked to", "copied"), or None.  A file already at dest (a download cut short) is replaced
    only once the new one is in place."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".mantissa-import")
    tmp.unlink(missing_ok=True)
    done = None
    try:
        os.link(src, tmp)
        done = "linked"
    except OSError:
        try:
            os.symlink(src, tmp)                       # (Windows: only with Developer Mode, or as an administrator)
            done = "linked to"
        except (OSError, NotImplementedError):
            if may_copy:
                try:
                    shutil.copyfile(src, tmp)
                    if tmp.stat().st_size != size:
                        raise OSError("the copy is not as big as the original")
                    done = "copied"
                except OSError:
                    tmp.unlink(missing_ok=True)
                    return None
    if done is None:
        return None
    os.replace(tmp, dest)
    return done


def search(wanted: list, verify, roots=None, budget: float = SCAN_BUDGET, progress=None, env=None,
           home: Path | None = None, exclude=(), away=None) -> tuple:
    """Look for the files `wanted` on this PC, Lumo's way (above): each a dict {"key", "names": [its file names],
    "size": its published size or None, "repo", "folder"}; verify(key, path) -> None when the file there is the one
    wanted, else why not.  Returns ({key: path found}, [(path, key, why)]: files of a wanted name that are not it -
    another version, a download cut short).  roots: where the search of every drive starts (default `drives()`);
    exclude: paths never taken (where the files go: a download of them cut short)."""
    found, other = {}, []
    tried = {(w["key"], os.path.normcase(os.path.abspath(x))) for w in wanted for x in exclude}   # (its own place)

    def check(key, path: Path) -> bool:
        real = os.path.normcase(os.path.abspath(path))
        if (key, real) in tried:
            return False
        tried.add((key, real))
        why = verify(key, path)
        if why is None:
            found[key] = path
            return True
        other.append((path, key, why))
        return False

    for w in wanted:                                   # 2. where other apps keep it
        for name in w["names"]:
            if w["key"] in found:
                break
            for p in elsewhere(name, w["repo"], w.get("folder", ""), env, home) if w.get("repo") else []:
                if p.is_file() and check(w["key"], p):
                    break
    left = [w for w in wanted if w["key"] not in found]
    if not left:
        return found, other
    by_name = {n.lower(): w for w in left for n in w["names"]}
    by_size = {w["size"]: w for w in left if w.get("size")}
    picked = set()                                     # (the files that have a candidate of their size)

    def want(name: str, size: int) -> bool:
        w = by_name.get(name.lower()) or by_size.get(size)
        if w is None:
            return False
        if not w.get("size") or size == w["size"]:
            picked.add(w["key"])
        return True

    def enough(_) -> bool:                             # (Lumo's: stop once every file has been seen)
        return all(w["key"] in picked for w in left)

    hits = scan(drives() if roots is None else roots, want, budget, enough=enough, progress=progress, away=away)
    for w in left:                                     # 3. every drive: by name first, then by size
        named = [p for p, _ in hits if p.name.lower() in {n.lower() for n in w["names"]}]
        sized = [p for p, s in hits if w.get("size") and s == w["size"] and p not in named]
        for p in named + sized:
            if check(w["key"], p):
                break
    return found, other
