"""tools/test_mantissa_names.py - the settings' names: MANTISSA_* on disk and on screen, the older MAYA_* and STRATA_*
still read.

    python -m unittest tools.test_mantissa_names -v
"""
from pathlib import Path
import json
import os
import re
import sys
import tempfile
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import mantissa  # noqa: E402
import mantissa_names as N  # noqa: E402


class Names(unittest.TestCase):
    def test_environment(self):
        env = {"MANTISSA_QWEN_CPU_LANE": "8", "STRATA_QWEN_SPLIT": "0", "STRATA_QWEN_PREFILL_MB": "1", "MANTISSA_QWEN_PREFILL_MB": "2",
               "MAYA_QWEN_RESERVE_MB": "3", "STRATA_QWEN_RESERVE_MB": "4", "MAYA_KV_GB": "5", "PATH": "/bin"}
        N.alias_env(env)
        self.assertEqual(env["MANTISSA_QWEN_RESERVE_MB"], "3")      # MAYA_ over STRATA_
        self.assertEqual(env["MANTISSA_KV_GB"], "5")
        self.assertEqual(env["MANTISSA_QWEN_CPU_LANE"], "8")         # the name the code reads
        self.assertEqual(env["MANTISSA_QWEN_SPLIT"], "0")            # an older name alone still counts
        self.assertEqual(env["MANTISSA_QWEN_PREFILL_MB"], "2")       # both: the MANTISSA_ one wins
        self.assertEqual(env["PATH"], "/bin")

    def test_config_round_trip(self):
        disk = {"exe": "x", "env": {"MANTISSA_QWEN_CPU_LANE": "8", "STRATA_QWEN_SPLIT": "0", "MAYA_KV_GB": "9",
                                    "MAYA_QWEN_CPU_LANE": "old", "CUDA_VISIBLE_DEVICES": "0"}}
        cfg = N.env_in(json.loads(json.dumps(disk)))
        want = {"MANTISSA_QWEN_CPU_LANE": "8", "MANTISSA_QWEN_SPLIT": "0", "MANTISSA_KV_GB": "9", "CUDA_VISIBLE_DEVICES": "0"}
        self.assertEqual(cfg["env"], want)
        out = N.env_out(cfg)
        self.assertEqual(out["env"], want)
        self.assertEqual(cfg["env"]["MANTISSA_QWEN_SPLIT"], "0")     # (the copy written; the config in memory unchanged)
        self.assertEqual(N.env_out({"exe": "x"}), {"exe": "x"})

    def test_setup_reads_and_writes_configs_so(self):
        p = Path(tempfile.mkdtemp()) / "mantissa-x.json"
        p.write_text(json.dumps({"env": {"MANTISSA_QWEN_RESERVE_MB": "3072"}}))
        self.assertEqual(mantissa.read_json(p)["env"], {"MANTISSA_QWEN_RESERVE_MB": "3072"})
        self.assertEqual(N.shown("STRATA_QWEN_RESERVE_MB"), "MANTISSA_QWEN_RESERVE_MB")

    def test_all_names_and_lookup(self):
        three = ("MANTISSA_DECODE_TIMING", "MAYA_DECODE_TIMING", "STRATA_DECODE_TIMING")
        for n in three:
            self.assertEqual(N.all_names(n), three)
        self.assertEqual(N.all_names("PATH"), ("PATH",))
        env = {"STRATA_A": "1", "MANTISSA_B": "2", "STRATA_C": "old", "MANTISSA_C": "new", "MAYA_D": "m"}
        self.assertEqual([N.lookup(env, n) for n in ("MANTISSA_A", "STRATA_A", "MANTISSA_B", "STRATA_B", "MANTISSA_C",
                                                     "MANTISSA_D")],
                         ["1", "1", "2", "2", "new", "m"])
        self.assertIsNone(N.lookup(env, "MANTISSA_NONE"))
        self.assertEqual(N.lookup(env, "MANTISSA_NONE", "d"), "d")

    def test_export_env_gives_every_name(self):
        out = {"STRATA_X": "stale", "MANTISSA_Y": "shell"}
        N.export_env(out, {"STRATA_X": "1", "MANTISSA_Y": "2", "CUDA_VISIBLE_DEVICES": "0", "N": 3})
        self.assertEqual(out, {"STRATA_X": "1", "MAYA_X": "1", "MANTISSA_X": "1", "STRATA_Y": "2", "MAYA_Y": "2",
                               "MANTISSA_Y": "2", "CUDA_VISIBLE_DEVICES": "0", "N": "3"})
        both = {}                                                  # (a config naming one setting twice: MANTISSA_ wins)
        N.export_env(both, {"MANTISSA_Z": "new", "STRATA_Z": "old"})
        self.assertEqual(both, {"MANTISSA_Z": "new", "MAYA_Z": "new", "STRATA_Z": "new"})


class EngineSeesMantissaOnlySettings(unittest.TestCase):
    """Issue #686: a setting the engine reads as getenv("MANTISSA_...") alone must reach it when it is in a config's "env"."""

    @staticmethod
    def engine_mantissa_names():
        """Every MANTISSA_* name the engines' sources read (getenv / env_count / env_int), so a new one is covered too."""
        src = Path(__file__).resolve().parents[1]
        names = set()
        for top in ("src", "include"):
            for f in (src / top).rglob("*"):
                if f.suffix in (".cpp", ".cu", ".cuh", ".h", ".hpp"):
                    names.update(re.findall(r'(?:getenv|env_count|env_int|env)\("(MANTISSA_[A-Z0-9_]+)"',
                                            f.read_text(encoding="utf-8", errors="replace")))
        return sorted(names)

    def test_config_env_reaches_the_engine_under_the_mantissa_name(self):
        from serve.server import child_env
        names = self.engine_mantissa_names()
        self.assertIn("MANTISSA_DECODE_TIMING", names)               # (the audit finds a setting the engine reads)
        self.assertGreater(len(names), 30)
        for backend in ("cuda",):
            with self.subTest(backend=backend):
                disk = {"exe": "x", "backend": backend, "gpu": [0], "env": {n: "7" for n in names}}
                cfg = N.env_in(json.loads(json.dumps(disk)))      # as read from a config on disk
                self.assertTrue(all(k.startswith("MANTISSA_") for k in cfg["env"]))
                env = child_env(cfg)
                for n in names:
                    self.assertEqual(env.get(n), "7", n)           # what getenv("MANTISSA_...") reads
                    self.assertEqual(env.get("MAYA_" + n[len("MANTISSA_"):]), "7", n)   # and the older name

    def test_a_started_engine_reads_the_setting(self):
        """The real thing: a child started with the server's environment prints what getenv would give it."""
        import subprocess
        import sys as _sys
        from serve.server import child_env
        p = Path(tempfile.mkdtemp()) / "mantissa-x.json"
        p.write_text(json.dumps({"exe": "x", "env": {"MANTISSA_DECODE_TIMING": "arrival", "MANTISSA_EXPERT_STAGERS": "3"}}))
        cfg = mantissa.read_json(p)
        out = subprocess.run([_sys.executable, "-c", "import os;print(os.environ.get('MANTISSA_DECODE_TIMING'),"
                              "os.environ.get('MANTISSA_EXPERT_STAGERS'),os.environ.get('STRATA_DECODE_TIMING'))"],
                             env=child_env(cfg), capture_output=True, text=True, timeout=60).stdout.split()
        self.assertEqual(out, ["arrival", "3", "arrival"])

    def test_the_server_applies_its_own_settings_under_every_name(self):
        from unittest import mock
        from serve import server as S
        with mock.patch.dict(os.environ):
            S.apply_server_env(N.env_in({"env": {"MANTISSA_QUEUE_PING_S": "0.5", "MANTISSA_UPDATE_CHECK": "0"}}))
            self.assertEqual(S.queue_ping_seconds(), 0.5)
            self.assertEqual(os.environ["MANTISSA_UPDATE_CHECK"], "0")




class ResolveExe(unittest.TestCase):
    """A config's program: "build/mantissa-ik2" as the docs' configs write it runs on Windows (.exe), from any folder
    (under the repo root), by its old name, and from a Visual Studio build's Release folder."""

    def setUp(self):
        import tempfile
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / "build").mkdir()

    def tearDown(self):
        self.tmp.cleanup()

    def touch(self, rel):
        f = self.root / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text("")
        return str(f)

    def test_windows_adds_exe_under_the_repo_root(self):
        want = self.touch("build/mantissa-ik2.exe")
        self.assertEqual(N.resolve_exe("build/mantissa-ik2", root=self.root, windows=True), want)
        self.assertEqual(N.resolve_exe("build/mantissa-ik2", root=self.root, windows=False), "build/mantissa-ik2")

    def test_the_old_name_runs_the_new_program(self):
        want = self.touch("build/mantissa-ik2.exe")
        self.assertEqual(N.resolve_exe("build/maya-ik2", root=self.root, windows=True), want)
        self.assertEqual(N.resolve_exe("build/maya-ik2.exe", root=self.root, windows=True), want)

    def test_linux_and_release_folder(self):
        want = self.touch("build/mantissa-ik2")
        self.assertEqual(N.resolve_exe("build/mantissa-ik2", root=self.root, windows=False), want)
        rel = self.touch("build-vision/bin/Release/mantissa-vision.exe")
        self.assertEqual(N.resolve_exe("build-vision/bin/mantissa-vision", root=self.root, windows=True), rel)

    def test_missing_and_absolute(self):
        self.assertEqual(N.resolve_exe("build/nothing", root=self.root, windows=True), "build/nothing")
        want = self.touch("build/mantissa.exe")
        self.assertEqual(N.resolve_exe(want, root=self.root, windows=True), want)
        self.assertEqual(N.resolve_exe("", root=self.root), "")

if __name__ == "__main__":
    unittest.main()
