"""tools/test_mantissa_prebuilt.py - Mantissa for Windows (Mantissa-Setup.exe): the setup with the engine that came
compiled (build/MANTISSA-BUILD.json says "prebuilt").  The PC check asks for no CUDA toolkit, compiler or CMake, only
a GPU the engine was compiled for and the driver; nothing is compiled, at the setup or at a start; the bundled Python's
packages are not installed again; llama.cpp's gguf-py alone is enough.  No GPU, no network.

    python -m unittest tools.test_mantissa_prebuilt -v
"""
from pathlib import Path
import json
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import mantissa  # noqa: E402
import setup as S  # noqa: E402

META = {"prebuilt": "v1.2.0", "archs": [75, 80, 86, 89, 120], "ptx": 120, "cuda": "13.5.0", "driver_min": 580,
        "targets": ["mantissa"]}


def gpu(cc: str, vram: float = 8.0, driver: str = "581.57", index: int = 0) -> dict:
    return {"index": index, "name": "NVIDIA GeForce RTX", "vram_gb": vram, "arch": cc, "driver": driver,
            "pci": f"00000000:0{index}:00.0", "unified_memory": False}


def args(**kw) -> types.SimpleNamespace:
    base = dict(gpu=None, gpus=None, yes=True, check=False, nvcc=None, host_compiler=None, rebuild=False,
                llama_dir=None)
    base.update(kw)
    return types.SimpleNamespace(**base)


class Prebuilt(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        build = Path(self.tmp.name) / "build"
        build.mkdir()
        self.exe = build / "mantissa.exe"
        self.exe.write_bytes(b"MZ")
        self.stamp = build / "MANTISSA-BUILD.json"
        self.stamp.write_text(json.dumps(META))
        for name, value in (("BUILD", build), ("EXE", self.exe), ("STAMP", self.stamp)):
            p = patch.object(mantissa, name, value)
            p.start()
            self.addCleanup(p.stop)
        self.addCleanup(self.tmp.cleanup)

    def check(self, gpus, **kw):
        """check_pc on these GPUs: what it returns, and whether it looked for a toolkit, a compiler or CMake."""
        looked = []
        with patch.object(S, "gpus", return_value=gpus), patch.object(S, "is_wsl", return_value=False), \
                patch.object(mantissa, "mem_gb", return_value=(32.0, 24.0)), \
                patch.object(S, "page_file_gb", return_value=None), \
                patch.object(S, "cpu_info", return_value=("x86", True, False)), \
                patch.object(mantissa, "find_nvcc", side_effect=lambda *a: looked.append("nvcc") or (None, None)), \
                patch.object(S, "find_vcvars", side_effect=lambda **k: looked.append("vs")), \
                patch.object(mantissa, "pick_cmake", side_effect=lambda: looked.append("cmake")), \
                patch.object(mantissa, "WIN", True):
            return mantissa.check_pc(args(**kw)), looked

    def test_prebuilt_read(self):
        pre = mantissa.prebuilt()
        self.assertEqual(pre["prebuilt"], "v1.2.0")
        self.assertEqual(pre["lib_dirs"], [str(self.exe.parent)])   # (cuBLAS beside the engine)
        self.exe.unlink()
        self.assertEqual(mantissa.prebuilt(), {})                  # (no engine: a source checkout's stamp)

    def test_a_source_checkout_is_not_prebuilt(self):
        self.stamp.write_text(json.dumps({"src": "abc", "archs": [86], "nvcc": "/usr/bin/nvcc"}))
        self.assertEqual(mantissa.prebuilt(), {})

    def test_which_gpus_it_runs_on(self):
        runs = lambda cc: mantissa.prebuilt_runs(cc, META)   # noqa: E731
        for cc in (75, 80, 86, 87, 89, 120, 121):
            self.assertTrue(runs(cc), cc)
        for cc in (70, 72, 90, 100, 110):                    # (Volta: not CUDA 13; H100 / B200: not compiled for)
            self.assertFalse(runs(cc), cc)
        self.assertFalse(mantissa.prebuilt_runs(130, {"archs": [86]}))   # (no PTX: nothing newer)

    def test_check_needs_no_toolkit(self):
        pc, looked = self.check([gpu("86")])
        self.assertEqual(looked, [])
        self.assertEqual(pc["archs"], [86])
        self.assertIsNone(pc["nvcc"])

    def test_a_gpu_it_was_not_compiled_for(self):
        with self.assertRaises(SystemExit):
            self.check([gpu("90", vram=80.0)])

    def test_an_old_driver(self):
        with self.assertRaises(SystemExit):
            self.check([gpu("89", driver="566.36")])

    def test_volta_is_left_out(self):
        with self.assertRaises(SystemExit):                   # (CUDA 13 runs nothing on a V100)
            self.check([gpu("70", vram=32.0)])

    def test_nothing_is_compiled(self):
        with patch.object(mantissa, "compile_engine", side_effect=AssertionError("compiled")):
            meta = mantissa.build_step(args(), {"archs": [86], "gpus": [gpu("86")]}, Path("llama"))
            self.assertEqual(meta["lib_dirs"], [str(self.exe.parent)])
            mantissa.refresh_engine({"exe": str(self.exe)})

    def test_bundled_packages_and_gguf_py(self):
        llama = Path(self.tmp.name) / "third_party" / "llama.cpp"
        (llama / "gguf-py").mkdir(parents=True)               # (no ggml/: nothing is compiled)
        installed = []
        with patch.object(mantissa, "ROOT", Path(self.tmp.name)), \
                patch.object(S, "pip_install", side_effect=lambda pk, what: installed.extend(pk)), \
                patch.object(S, "get_llama_cpp", side_effect=AssertionError("downloaded llama.cpp")):
            self.assertEqual(mantissa.tools_step(args()), llama)
        self.assertNotIn("cmake", installed)
        self.assertNotIn("ninja", installed)
        self.assertIn("numpy", installed)

    def test_vision_encoder(self):
        vbuild = Path(self.tmp.name) / "build-vision"
        vexe = vbuild / "bin" / "mantissa-vision.exe"
        with patch.object(mantissa, "VEXE", vexe), patch.object(mantissa, "VSTAMP", vbuild / "MANTISSA-BUILD.json"), \
                patch.object(mantissa, "compile_vision", side_effect=AssertionError("compiled")):
            self.assertFalse(mantissa.vision_encoder_ready(args(), {}, META, Path("llama")))   # (not in this one)
            vexe.parent.mkdir(parents=True)
            vexe.write_bytes(b"MZ")
            (vbuild / "MANTISSA-BUILD.json").write_text(json.dumps({"prebuilt": "v1.2.0", "archs": [86]}))
            self.assertTrue(mantissa.vision_encoder_ready(args(), {}, META, Path("llama")))


if __name__ == "__main__":
    unittest.main()


class AppUpdate(unittest.TestCase):
    """The dashboard's update of the Windows app: mantissa.py hands it to mantissa_app.py, which runs the installer."""

    def test_mantissa_py_hands_the_update_over(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            (root / mantissa.APP_UPDATE).write_text('{"installer": "x.exe"}')
            a = args(port=None, host=None, api_key=None, config=None)
            with patch.object(mantissa, "ROOT", root), patch.object(mantissa, "prebuilt", return_value=META), \
                    patch.object(mantissa.subprocess, "call", side_effect=AssertionError("started again")):
                self.assertEqual(mantissa.after_server(mantissa.UPDATE_EXIT, a), mantissa.UPDATE_EXIT)
            with patch.object(mantissa, "ROOT", root), patch.object(mantissa, "prebuilt", return_value={}), \
                    patch.object(mantissa, "WIN", True), patch.object(mantissa.subprocess, "call", return_value=0) as c:
                self.assertEqual(mantissa.after_server(mantissa.UPDATE_EXIT, a), 0)   # (a git checkout: as before)
                c.assert_called_once()

    def test_the_starter(self):
        sys.path.insert(0, str(ROOT / "packaging" / "windows"))
        import mantissa_app as A
        with tempfile.TemporaryDirectory() as t:
            note = Path(t) / ".mantissa-update.json"
            with patch.object(A, "APP_UPDATE", note):
                self.assertFalse(A.install_update())            # (no update)
                note.write_text(json.dumps({"installer": str(Path(t) / "missing.exe"), "tag": "v1.0.1"}))
                with patch.object(A.subprocess, "Popen", side_effect=AssertionError("ran")):
                    self.assertFalse(A.install_update())        # (its installer gone, or not Windows: nothing runs)
                self.assertFalse(note.exists())                 # (and it is not tried again at the next start)
        self.assertIn("/VERYSILENT", A.INSTALL_PS)
        self.assertIn("START-MANTISSA.bat", A.INSTALL_PS)
        self.assertIn("--after-update", A.INSTALL_PS)
