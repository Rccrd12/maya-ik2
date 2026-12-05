"""--import-model (#666): files downloaded some other way are found by size + sha256, whatever their names, and used
where they are (linked into the models folder's layout).  The search of the PC (Lumo's way): the apps' folders, then
every drive by name and size.  Fake small files and a patched catalog; no GPU, no network."""
import argparse
import hashlib
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mantissa
import mantissa_import as MI


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


BIG = b"A" * 5000
BIG2 = b"B" * 7000
SMALL = b'{"a": 1}'
SHARED = b"GGUF" + b"v" * 2000
SHAPE = b"GGUF" + b"x" * 3000          # a GGUF whose size the table does not list


class ImportTests(unittest.TestCase):
    def setUp(self):
        patcher = patch.object(MI, "SHARED_SMALL", 1000)     # (the fake files are small)
        patcher.start()
        self.addCleanup(patcher.stop)
        patcher = patch.object(MI, "MIN_UNLISTED", 1000)
        patcher.start()
        self.addCleanup(patcher.stop)
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.models = self.root / "models"
        self.src = self.root / "downloads"
        self.src.mkdir()
        self.cat = [
            {"label": "Model-A", "rel": "Model-A/a-00001.safetensors", "size": len(BIG), "sha": [sha(BIG)]},
            {"label": "Model-A", "rel": "Model-A/a-00002.safetensors", "size": len(BIG2), "sha": [sha(BIG2)]},
            {"label": "Model-A", "rel": "Model-A/config.json", "size": len(SMALL), "sha": [sha(SMALL)]},
            {"label": "Model-B", "rel": "Model-B/shard-00001.gguf", "size": None, "sha": [sha(SHAPE)]},
            {"label": "Model-A", "rel": "Model-A/vision/mm.gguf", "size": None, "sha": [sha(SHARED)]},
            {"label": "Model-B", "rel": "Model-B/vision/mm.gguf", "size": None, "sha": [sha(SHARED)]},
        ]

    def tearDown(self):
        self._tmp.cleanup()

    def put(self, rel, data):
        p = self.src / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
        return p

    def run_import(self, copy=True, yes=True):
        a = argparse.Namespace(models_dir=str(self.models), copy=copy, yes=yes)
        with patch.object(mantissa, "import_catalog", return_value=self.cat), patch.object(mantissa, "configs", return_value=[]), \
                patch.object(mantissa, "say"), patch.object(mantissa, "ok"), patch.object(mantissa, "warn") as warn:
            code = mantissa.import_model(a, str(self.src))
        return code, warn

    def test_found_by_content_not_name_linked_and_recorded(self):
        a = self.put("xl/new folder/IMG_0001.bin", BIG)
        b = self.put("x2.tmp.zip", BIG2)
        self.put("any/cfg (1).json", SMALL)
        self.put("other/same-size-wrong.bin", b"C" * len(BIG))     # the right size, other bytes
        self.put("other/notes.txt", b"hello")
        code, _ = self.run_import()
        self.assertEqual(code, 0)
        self.assertEqual((self.models / "Model-A/a-00001.safetensors").read_bytes(), BIG)
        self.assertEqual((self.models / "Model-A/a-00002.safetensors").read_bytes(), BIG2)
        self.assertEqual((self.models / "Model-A/config.json").read_bytes(), SMALL)
        self.assertTrue(a.exists() and b.exists())                 # same drive: hard-linked, nothing moved or copied
        self.assertTrue((self.models / "Model-A/a-00001.safetensors").samefile(a))
        self.assertEqual((self.src / "other/same-size-wrong.bin").read_bytes(), b"C" * len(BIG))
        self.assertTrue((self.src / "other/notes.txt").exists())   # what did not match is untouched
        # recorded as verified: Mantissa's own check does not read the file again
        with patch.object(mantissa, "sha256_ok", side_effect=AssertionError("read again")), patch.object(mantissa, "say"):
            self.assertTrue(mantissa.sha256_checked(self.models / "Model-A/a-00001.safetensors", sha(BIG)))

    def test_unlisted_size_gguf_matched_by_hash_and_shared_file_follows_its_model(self):
        self.put("dl/1.part1", SHAPE)
        self.put("dl/2.dat", SHARED)
        self.run_import()
        self.assertEqual((self.models / "Model-B/shard-00001.gguf").read_bytes(), SHAPE)
        self.assertTrue((self.models / "Model-B/vision/mm.gguf").exists())    # B's file is there: B gets it
        self.assertFalse((self.models / "Model-A/vision/mm.gguf").exists())

    def test_shared_file_alone_is_not_guessed_into_a_model(self):
        self.put("dl/2.dat", SHARED)
        code, _ = self.run_import()
        self.assertFalse(self.models.exists() and any(self.models.rglob("mm.gguf")))
        self.assertTrue((self.src / "dl/2.dat").exists())

    def test_no_link_possible_is_copied_only_with_copy_and_the_original_stays(self):
        a = self.put("a.bin", BIG)
        with patch.object(MI.os, "link", side_effect=OSError("another drive")), \
                patch.object(MI.os, "symlink", side_effect=OSError("no Developer Mode")):
            code, warn = self.run_import(copy=False)               # --yes, no --copy: nothing is copied
            self.assertFalse((self.models / "Model-A/a-00001.safetensors").exists())
            self.assertTrue(a.exists())
            self.assertTrue(any("--copy" in str(c) for c in warn.call_args_list))
            self.run_import(copy=True)
        self.assertEqual((self.models / "Model-A/a-00001.safetensors").read_bytes(), BIG)
        self.assertTrue(a.exists())                                # the original is never deleted by a copy
        self.assertFalse(list(self.models.rglob("*.mantissa-import")))

    def test_existing_destination_is_not_replaced(self):
        dest = self.models / "Model-A/a-00001.safetensors"
        dest.parent.mkdir(parents=True)
        dest.write_bytes(b"partial")
        a = self.put("a.bin", BIG)
        _, warn = self.run_import()
        self.assertEqual(dest.read_bytes(), b"partial")
        self.assertTrue(a.exists())
        self.assertTrue(warn.called)

    def test_a_hugging_face_cache_is_copied_and_left_whole(self):
        blob = self.put("hub/models--x--y/blobs/" + sha(BIG)[:20], BIG)
        snap = self.src / "hub/models--x--y/snapshots/abc/a-00001.safetensors"
        snap.parent.mkdir(parents=True)
        try:
            os.symlink(blob, snap)
        except (OSError, NotImplementedError):
            self.skipTest("no symlinks here")
        self.run_import()
        self.assertEqual((self.models / "Model-A/a-00001.safetensors").read_bytes(), BIG)
        self.assertTrue(blob.exists() and snap.is_symlink())       # the cache still works

    def test_report_names_what_is_missing(self):
        self.put("a.bin", BIG)
        got = MI.find(self.src, self.cat)
        placed, _ = MI.choose(got["found"])
        _, missing = MI.report_lines(self.cat, placed, self.models)
        self.assertEqual(missing, [("Model-A", ["a-00002.safetensors", "config.json", "mm.gguf"])])


def gguf(arch: str, pad: int = 0) -> bytes:
    """A whole GGUF v3 with no tensors: its header, general.architecture = arch (and `pad` bytes past it)."""
    import struct
    key, val = b"general.architecture", arch.encode()
    return (b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + struct.pack("<Q", len(key)) + key + struct.pack("<I", 8)
            + struct.pack("<Q", len(val)) + val + b"\0" * pad)


INK = gguf("inkling2", 3000)


class InklingAndFilesTests(ImportTests):
    def setUp(self):
        super().setUp()
        self.cat += [
            {"label": "Inkling-2-Mini", "rel": "Inkling-2-Mini/Inkling-2-Mini-UD-Q4_K_XL.gguf", "size": None, "sha": [],
             "names": ["Inkling-2-Mini-UD-Q4_K_XL.gguf"], "check": "inkling2", "least": 100},
            {"label": "Inkling-2-Mini", "rel": "Inkling-2-Mini/mmproj-BF16.gguf", "size": None, "sha": [],
             "names": ["mmproj-BF16.gguf"], "check": "", "least": 10,
             "beside": "Inkling-2-Mini/Inkling-2-Mini-UD-Q4_K_XL.gguf"},
        ]

    def test_inkling_by_name_and_header_with_its_vision_beside_it(self):
        w = self.put("lm/unsloth/Inkling-2-Mini-UD-Q4_K_XL.gguf", INK)
        self.put("lm/unsloth/mmproj-BF16.gguf", gguf("clip", 50))
        self.put("other/mmproj-BF16.gguf", gguf("clip", 60))              # (another model's: not beside it)
        self.put("x/Inkling-2-Mini-UD-Q4_K_XL.gguf", INK[:-10] + b"")     # (whole too: the header says no tensors)
        code, _ = self.run_import()
        self.assertEqual(code, 0)
        dest = self.models / "Inkling-2-Mini/Inkling-2-Mini-UD-Q4_K_XL.gguf"
        self.assertTrue(dest.samefile(w) or dest.read_bytes()[:40] == INK[:40])
        self.assertEqual((self.models / "Inkling-2-Mini/mmproj-BF16.gguf").stat().st_size, len(gguf("clip", 50)))

    def test_inkling_name_on_another_model_or_a_cut_download_is_not_taken(self):
        self.put("a/Inkling-2-Mini-UD-Q4_K_XL.gguf", gguf("qwen4exp", 3000))
        self.put("b/Inkling-2-Mini-UD-Q4_K_XL.gguf", b"GGUF\3\0")
        code, _ = self.run_import()
        self.assertEqual(code, 1)
        self.assertFalse(self.models.exists() and any(self.models.rglob("*.gguf")))

    def test_files_named_one_by_one_as_lumo_passes_them(self):
        a = self.put("x/a.bin", BIG)
        b = self.put("y/b.bin", BIG2)
        args = argparse.Namespace(models_dir=str(self.models), copy=False, yes=True)
        with patch.object(mantissa, "import_catalog", return_value=self.cat), \
                patch.object(mantissa, "configs", return_value=[]), patch.object(mantissa, "say"), \
                patch.object(mantissa, "ok"), patch.object(mantissa, "warn"):
            self.assertEqual(mantissa.import_model(args, [str(a), str(b)]), 0)
        self.assertTrue((self.models / "Model-A/a-00001.safetensors").samefile(a))
        self.assertTrue((self.models / "Model-A/a-00002.safetensors").samefile(b))

    def test_a_hugging_face_snapshot_link_passed_alone_is_known_by_its_name(self):
        blob = self.put("hub/models--unsloth--Inkling-2-Mini-GGUF/blobs/" + sha(INK), INK)
        snap = self.src / "hub/models--unsloth--Inkling-2-Mini-GGUF/snapshots/r/Inkling-2-Mini-UD-Q4_K_XL.gguf"
        snap.parent.mkdir(parents=True)
        try:
            os.symlink(blob, snap)
        except (OSError, NotImplementedError):
            self.skipTest("no symlinks here")
        args = argparse.Namespace(models_dir=str(self.models), copy=False, yes=True)
        with patch.object(mantissa, "import_catalog", return_value=self.cat), \
                patch.object(mantissa, "configs", return_value=[]), patch.object(mantissa, "say"), \
                patch.object(mantissa, "ok"), patch.object(mantissa, "warn"):
            self.assertEqual(mantissa.import_model(args, [str(snap)]), 0)
        self.assertTrue((self.models / "Inkling-2-Mini/Inkling-2-Mini-UD-Q4_K_XL.gguf").samefile(blob))
        self.assertTrue(snap.is_symlink() and blob.exists())       # the cache still works

    def test_another_drive_is_linked_to_when_a_link_can_be_made(self):
        a = self.put("a.bin", BIG)
        with patch.object(MI.os, "link", side_effect=OSError("another drive")):
            try:
                self.run_import(copy=False)
            except NotImplementedError:
                self.skipTest("no symlinks here")
        dest = self.models / "Model-A/a-00001.safetensors"
        if not dest.is_symlink():
            self.skipTest("no symlinks here")
        self.assertEqual(Path(os.readlink(dest)), a.resolve())
        self.assertEqual(dest.read_bytes(), BIG)


class SearchTests(unittest.TestCase):
    """The search of the PC, Lumo's way: the apps' folders first, then every drive by name or exact size."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.home = self.root / "home"
        self.drive = self.root / "drive"
        self.home.mkdir()
        self.drive.mkdir()
        self.env = {}
        self.wanted = [{"key": "w1", "names": ["model-00001.gguf"], "size": len(BIG), "repo": "org/Model-GGUF",
                        "folder": "Q4"},
                       {"key": "w2", "names": ["model-00002.gguf"], "size": len(BIG2), "repo": "org/Model-GGUF",
                        "folder": "Q4"}]
        self.want_sha = {"w1": sha(BIG), "w2": sha(BIG2)}

    def tearDown(self):
        self._tmp.cleanup()

    def verify(self, key, path):
        size = {"w1": len(BIG), "w2": len(BIG2)}[key]
        if path.stat().st_size != size:
            return "size"
        return None if MI.sha256_of(path) == self.want_sha[key] else "sha"

    def put(self, path: Path, data: bytes) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return path

    def search(self, **kw):
        return MI.search(self.wanted, self.verify, roots=[self.drive], env=self.env, home=self.home, away=(), **kw)

    def test_hugging_face_cache_and_lm_studio_first(self):
        hf = self.put(self.home / ".cache/huggingface/hub/models--org--Model-GGUF/snapshots/abc/Q4/model-00001.gguf",
                      BIG)
        lm = self.put(self.home / ".lmstudio/models/org/Model-GGUF/model-00002.gguf", BIG2)
        self.put(self.drive / "Downloads/model-00001.gguf", BIG)
        with patch.object(MI, "scan", side_effect=AssertionError("no drive searched")):
            found, other = self.search()
        self.assertEqual(found, {"w1": hf, "w2": lm})
        self.assertEqual(other, [])

    def test_hf_home_is_looked_at(self):
        self.env = {"HF_HOME": str(self.root / "hf")}
        p = self.put(self.root / "hf/hub/models--org--Model-GGUF/snapshots/x/Q4/model-00001.gguf", BIG)
        found, _ = self.search()
        self.assertEqual(found.get("w1"), p)

    def test_every_drive_by_name_or_size_and_windows_folders_left_out(self):
        self.put(self.drive / "Windows/Temp/model-00001.gguf", BIG)                # (left out)
        self.put(self.drive / "Program Files/x/model-00001.gguf", BIG)             # (left out)
        a = self.put(self.drive / "Users/me/Downloads/model-00001.gguf", BIG)
        b = self.put(self.drive / "D/stuff/model-00002 (1).gguf", BIG2)            # renamed: by its exact size
        found, other = self.search()
        self.assertEqual(found, {"w1": a, "w2": b})

    def test_another_version_of_the_same_name_is_said_and_not_taken(self):
        old = self.put(self.drive / "Downloads/model-00001.gguf", b"Z" * len(BIG))   # re-uploaded: same size
        cut = self.put(self.drive / "x/model-00002.gguf", BIG2[:100])                 # a download cut short
        found, other = self.search()
        self.assertEqual(found, {})
        self.assertEqual(sorted((p, k, w) for p, k, w in other), sorted([(old, "w1", "sha"), (cut, "w2", "size")]))

    def test_its_own_place_is_never_taken(self):
        mine = self.put(self.drive / "models/model-00001.gguf", BIG[:10])
        found, other = self.search(exclude=[mine])
        self.assertEqual(found, {})
        self.assertEqual(other, [])

    def test_links_to_folders_are_not_followed_and_the_depth_is_bounded(self):
        deep = self.drive
        for i in range(MI.SCAN_DEPTH + 2):
            deep = deep / f"d{i}"
        self.put(deep / "model-00001.gguf", BIG)
        try:
            os.symlink(self.drive, self.drive / "loop", target_is_directory=True)
        except (OSError, NotImplementedError):
            pass
        found, _ = self.search()
        self.assertEqual(found, {})

    def test_the_search_stops_once_every_file_is_seen(self):
        self.put(self.drive / "model-00001.gguf", BIG)
        self.put(self.drive / "model-00002.gguf", BIG2)
        seen = []
        real = MI.os.scandir

        def counting(p):
            seen.append(p)
            return real(p)
        for i in range(50):
            (self.drive / f"z{i}").mkdir()
        with patch.object(MI.os, "scandir", side_effect=counting):
            found, _ = self.search()
        self.assertEqual(set(found), {"w1", "w2"})
        drive = [p for p in seen if str(p).startswith(str(self.drive))]
        self.assertEqual(len(drive), 1)                             # (the 50 folders beside them: not read)


class SetupFindsTests(unittest.TestCase):
    """The setup's step 5: the model's files already on the PC are linked into place, not downloaded."""

    def test_found_files_are_linked_recorded_and_other_versions_said(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            d = root / "models/Qwen4"
            dl = root / "drive/Users/me/Downloads"
            dl.mkdir(parents=True)
            (dl / "Qwen4-35B-A3B-x-00001-of-00002.gguf").write_bytes(BIG)
            (dl / "Qwen4-35B-A3B-x-00002-of-00002.gguf").write_bytes(b"Q" * len(BIG2))   # another version
            m = {"repo": "unsloth/Qwen4-35B-A3B-GGUF", "revision": "r", "folder": "UD",
                 "files": {"Qwen4-35B-A3B-x-00001-of-00002.gguf": len(BIG),
                           "Qwen4-35B-A3B-x-00002-of-00002.gguf": len(BIG2)},
                 "sha256": {"Qwen4-35B-A3B-x-00001-of-00002.gguf": sha(BIG),
                            "Qwen4-35B-A3B-x-00002-of-00002.gguf": sha(BIG2)}}
            files = [d / n for n in m["files"]]
            a = argparse.Namespace(no_search=False, yes=True)
            with patch.object(MI, "drives", return_value=[root / "drive"]), \
                    patch.object(MI, "away_mounts", return_value=set()), \
                    patch.dict(os.environ, {"HOME": str(root / "home"), "USERPROFILE": str(root / "home")}), \
                    patch.object(mantissa, "say"), patch.object(mantissa, "ok") as ok, \
                    patch.object(mantissa, "warn") as warn, patch.object(mantissa.S, "progress"):
                os.environ.pop("HF_HOME", None)
                os.environ.pop("HF_HUB_CACHE", None)
                mantissa.find_on_pc(a, [(f, m) for f in files])
            self.assertTrue(files[0].samefile(dl / files[0].name))
            self.assertFalse(files[1].exists())
            self.assertTrue(any("linked" in str(c) for c in ok.call_args_list))
            self.assertTrue(any("not used" in str(c) and "00002" in str(c) for c in warn.call_args_list))
            with patch.object(mantissa, "sha256_ok", side_effect=AssertionError("read again")), \
                    patch.object(mantissa, "say"):
                self.assertTrue(mantissa.sha256_checked(files[0], sha(BIG)))

    def test_no_search_does_nothing(self):
        a = argparse.Namespace(no_search=True, yes=True)
        with patch.object(MI, "search", side_effect=AssertionError("searched")):
            mantissa.find_on_pc(a, [(Path("/nonexistent/x.gguf"), {"files": {"x.gguf": 1}})])

    def test_the_catalog_has_inkling_and_qwen_s_vision(self):
        cat = mantissa.import_catalog(Path("/m"))
        rels = {e["rel"] for e in cat}
        self.assertIn("Inkling-2-Mini/Inkling-2-Mini-UD-Q4_K_XL.gguf", rels)
        self.assertTrue(any(r.endswith("/vision/mmproj-F16.gguf") for r in rels))


class WindowsReleaseFindsInklingTests(unittest.TestCase):
    """START-MANTISSA-IK2.bat (packaging/windows/mantissa_start.py): Inkling found on the PC, used where it is, remembered."""

    def test_found_on_a_drive_remembered_and_lumo_s_finding_read(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "packaging" / "windows"))
        import mantissa_start as MS
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            app, drive, lumo = root / "app", root / "drive", root / "lumo" / "model-files.json"
            app.mkdir()
            model = drive / "Users/me/Downloads/x/Inkling-2-Mini-UD-Q4_K_XL.gguf"
            model.parent.mkdir(parents=True)
            model.write_bytes(INK)
            with patch.object(MS, "ROOT", app), patch.object(MS, "FOUND", app / "model-files.json"), \
                    patch.object(MS, "LUMO_FOUND", lumo), patch.object(MS, "whole", lambda p: p.is_file()), \
                    patch.object(MI, "drives", return_value=[drive]), patch.object(MI, "away_mounts", return_value=set()), \
                    patch.object(MI, "elsewhere", return_value=[]), patch.object(MS, "say"), patch("builtins.print"):
                self.assertIsNone(MS.find_model(False))                 # (the usual places only: not there)
                self.assertEqual(MS.find_model(True), model)
                with patch.object(MI, "search", side_effect=AssertionError("searched again")):
                    self.assertEqual(MS.find_model(True), model)        # remembered
                (app / "model-files.json").unlink()
                lumo.parent.mkdir()
                lumo.write_text('{"Inkling-2-Mini-UD-Q4_K_XL.gguf": "%s"}' % str(model).replace("\\", "/"))
                with patch.object(MI, "search", side_effect=AssertionError("searched again")):
                    self.assertEqual(MS.find_model(True).resolve(), model.resolve())   # where Lumo found it


if __name__ == "__main__":
    unittest.main()
