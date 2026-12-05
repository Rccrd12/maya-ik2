"""tools/test_setup_qwen.py - Qwen4-35B-A3B in the setup and the dashboard: its name everywhere ("Qwen4-35B-A3B ·
unsloth UD-Q4_K_S"), the setup ids, its configs recognised, the pinned download manifest, the drafting choice written
into the config, the Models page's settings, pictures, and its template's thinking (thinking off closes the block as
Qwen writes it).  No GPU, no network.

    python -m unittest tools.test_setup_qwen -v
"""
from pathlib import Path
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import mantissa  # noqa: E402
import mantissa_quants as Q  # noqa: E402

TEMPLATE = ("{%- set enable_thinking = true %}{%- for m in messages %}"
            "{{- '<|im_start|>' + m.role + '\\n' + m.content + '<|im_end|>\\n' }}{%- endfor %}"
            "{%- if add_generation_prompt %}{{- '<|im_start|>assistant\\n' }}"
            "{%- if enable_thinking is defined and enable_thinking is false %}{{- '<think>\\n\\n</think>\\n\\n' }}"
            "{%- else %}{{- '<think>\\n' }}{%- endif %}{%- endif %}")
Q4 = "qwen4-35b"
Q4_SHARDS = [f"Qwen4-35B-A3B-UD-Q4_K_S-0000{i}-of-00002.gguf" for i in (1, 2)]
Q4_REV = "85a51187d937d87d799be9a10fa30732ee31432c"


def qwen_cfg(d: Path, mtp: bool = True) -> dict:
    pack = d / "Qwen4-35B-A3B-UD-Q4_K_S" / "pack"
    (pack / "tokenizer").mkdir(parents=True, exist_ok=True)
    if mtp:
        (pack / "mtp").mkdir()
        (pack / "mtp" / "dense.txt").write_text("x")
    g1, g2 = (str(pack.parent / n) for n in Q4_SHARDS)
    return {"exe": "/b/mantissa", "args": ["--pack", str(pack), "--native", g1, "--ple-gguf", g2, "--spec", "2",
                                       "--prefill", "2048", "--max-context", "65536"],
            "model_name": "qwen4-35b-a3b", "gpu": [0], "tokenizer": str(pack / "tokenizer"),
            "installer": {"family": "qwen", "quant": "Qwen4-35B-A3B-UD-Q4_K_S", "qwen_quant": Q4}}


class Names(unittest.TestCase):
    def test_shown(self):
        self.assertEqual(Q.shown("qwen", Q4, 34.18), "Qwen4-35B-A3B · unsloth UD-Q4_K_S (34 GB)")
        self.assertEqual(Q.config_stem("qwen", Q4), "mantissa-qwen4-35b")
        self.assertEqual(mantissa.QWEN_SHOWN, Q.SHOWN["qwen"])

    def test_ids(self):
        for name in ("qwen4-35b", "Qwen4-35B-A3B", "qwen4-35b-a3b-ud-q4_k_s", "qwen4"):
            self.assertEqual(Q.resolve(name), ("qwen", Q4), name)
        a = type("A", (), {"model": "qwen4-35b-a3b", "qwen_quant": None})()
        self.assertIsNone(mantissa.model_option(a))
        self.assertEqual(a.qwen_quant, Q4)

    def test_family(self):
        with tempfile.TemporaryDirectory() as t:
            cfg = qwen_cfg(Path(t))
            self.assertEqual(Q.family_of(cfg), "qwen")
            cfg.pop("installer")                       # (a hand-written config of the `mantissa` engine: Qwen's too)
            self.assertEqual(Q.family_of(cfg), "qwen")
            self.assertEqual(Q.config_label(qwen_cfg(Path(t) / "b")), "Qwen4-35B-A3B · unsloth UD-Q4_K_S")


class Setup(unittest.TestCase):
    def test_drafting_chosen(self):
        with tempfile.TemporaryDirectory() as t:
            p = Path(t) / "mantissa-qwen4-35b.json"
            p.write_text(json.dumps(qwen_cfg(Path(t))))
            with patch.object(mantissa, "ok"), patch.object(mantissa, "say"):
                mantissa.keep_drafting(p, True)
                args = json.loads(p.read_text())["args"]
                self.assertEqual(Path(args[args.index("--mtp") + 1]).name, "mtp")
                self.assertNotIn("--mtp-max-t", args)
                mantissa.keep_drafting(p, False)
            cfg = json.loads(p.read_text())
            self.assertIn("--mtp", cfg["args"])            # (the server always loads the drafter)
            self.assertEqual(cfg["args"][cfg["args"].index("--mtp-max-t") + 1], "1")
            self.assertEqual(cfg["installer"]["mtp_calibration"]["kept"], "none")

class Dashboard(unittest.TestCase):
    @unittest.skipUnless(shutil.which("node"), "node is not installed")
    def test_the_web_apps_names(self):
        """serve/web/lib.js's modelName: the model's id as people write it, the same short."""
        js = ("import {modelName} from './serve/web/lib.js';"
              "const ids = ['qwen4-35b-a3b', 'inkling-2'];"
              "console.log(JSON.stringify(ids.map((i) => [modelName(i), modelName(i, true)])));")
        out = subprocess.run(["node", "--input-type=module", "-e", js], cwd=str(ROOT), capture_output=True,
                             text=True, timeout=60)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertEqual(json.loads(out.stdout), [["Qwen4 35B A3B", "Qwen4 35B A3B"], ["Inkling 2", "Inkling 2"]])
        head = (ROOT / "serve/web/chat-view.js").read_text(encoding="utf-8")
        self.assertIn("const name = modelName(S.health.model, true);", head)   # (the header's button: the short form)

    def test_models_page(self):
        from serve import models as M
        with tempfile.TemporaryDirectory() as t:
            cfg = qwen_cfg(Path(t))
            self.assertEqual(M.choices(cfg), {"draft": ["mtp", "none"], "images": False})
            s = M.settings_of(cfg)
            self.assertEqual((s["draft"], s["expert_cache"]), ("none", None))
            out = M.apply(cfg, {"draft": "mtp", "kv": "int8", "ram_gb": 40, "context": 131072})
            self.assertEqual(out["args"][out["args"].index("--kv") + 1], "int8")
            self.assertTrue(out["args"][out["args"].index("--mtp") + 1].endswith("mtp"))
            self.assertNotIn("--mtp-max-t", out["args"])
            off = M.apply(out, {"draft": "none"})
            self.assertIn("--mtp", off["args"])
            self.assertEqual(off["args"][off["args"].index("--mtp-max-t") + 1], "1")
            self.assertEqual(M.settings_of(off)["draft"], "none")
            self.assertEqual(out["env"], {"MANTISSA_EXPERT_RAM_GB": "40"})
            with self.assertRaises(ValueError):             # (a config set up without the encoder)
                M.apply(cfg, {"images": True})
            with self.assertRaises(ValueError):
                M.apply(qwen_cfg(Path(t) / "b", mtp=False), {"draft": "mtp"})

    def test_models_page_images(self):
        """Images on a config with the setup's encoder: on, off (kept as vision_off, the engine's --vision dropped) and
        on again."""
        from serve import models as M
        with tempfile.TemporaryDirectory() as t:
            cfg = qwen_cfg(Path(t))
            cfg["args"].append("--vision")
            cfg["vision"] = {"exe": "/b/mantissa-vision", "mmproj": "/m/vision/mmproj-F16.gguf", "model": "/m/x.gguf",
                             "gpu": True}
            self.assertEqual(M.choices(cfg)["images"], True)
            self.assertTrue(M.settings_of(cfg)["images"])
            off = M.apply(cfg, {"images": False})
            self.assertNotIn("--vision", off["args"])
            self.assertEqual((off.get("vision"), off["vision_off"]), (None, cfg["vision"]))
            self.assertFalse(M.settings_of(off)["images"])
            self.assertTrue(M.choices(off)["images"])          # (it can be switched on again)
            on = M.apply(off, {"images": True})
            self.assertEqual((on["vision"], on.get("vision_off")), (cfg["vision"], None))
            self.assertEqual(on["args"].count("--vision"), 1)

    def test_thinking_always_on_and_off_form(self):
        from serve.frontend import ChatTemplate
        with tempfile.TemporaryDirectory() as t:
            p = Path(t) / "chat_template.jinja"
            p.write_text(TEMPLATE, encoding="utf-8")
            tpl = ChatTemplate(p)
            self.assertTrue(tpl.forced_thinking)
            msgs = [{"role": "user", "content": "hi"}]
            self.assertTrue(tpl.render(msgs, reasoning_effort="max").endswith("<|im_start|>assistant\n<think>\n"))
            self.assertTrue(tpl.render(msgs, enable_thinking=False).endswith("<think>\n\n</think>\n\n"))




class Vision(unittest.TestCase):
    """Pictures: the model's vision tower as a pinned mmproj, on by default."""

    def setUp(self):
        self.d = Path(tempfile.mkdtemp())
        self.patches = [patch.object(mantissa, n, lambda *a, **k: None) for n in ("say", "ok", "warn", "step")]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in self.patches:
            p.stop()
        shutil.rmtree(self.d, ignore_errors=True)

    def a(self, **kw):
        return type("A", (), dict(dict(no_vision=False, rebuild=False, download_model=False, yes=False), **kw))()

    def test_manifest_pinned(self):
        m = mantissa.qwen_vision_model()
        self.assertEqual((m["repo"], m["revision"], list(m["files"])),
                         ("unsloth/Qwen4-35B-A3B-GGUF", Q4_REV, ["mmproj-F16.gguf"]))
        self.assertEqual(m["sha256"]["mmproj-F16.gguf"],
                         "3805de49141d2695d7d399ec67766b9f9d9b5f7b00050c1f3e78b3793be77ac6")
        self.assertEqual(mantissa.file_url(m, "mmproj-F16.gguf"), "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/"
                         f"resolve/{Q4_REV}/mmproj-F16.gguf")

    def test_no_vision(self):
        self.assertIsNone(mantissa.qwen_vision_step(self.a(no_vision=True), {}, {}, self.d, self.d, self.d / "m.gguf"))

    def test_download_declined(self):
        with patch.object(mantissa, "offer_download", lambda *a, **k: False):
            self.assertIsNone(mantissa.qwen_vision_step(self.a(), {}, {}, self.d, self.d, self.d / "m.gguf"))

    def test_on_by_default(self):
        mm = self.d / "vision" / "mmproj-F16.gguf"
        with patch.object(mantissa, "file_incomplete", lambda *a: None), patch.object(mantissa, "sha256_checked", lambda *a: True), \
                patch.object(mantissa, "vision_encoder_ready", lambda *a: True):
            v = mantissa.qwen_vision_step(self.a(), {}, {}, self.d, self.d, self.d / "m.gguf")
        self.assertEqual(v, {"exe": str(mantissa.VEXE), "mmproj": str(mm), "model": str(self.d / "m.gguf"), "gpu": True})
        with patch.object(mantissa, "file_incomplete", lambda *a: None), patch.object(mantissa, "sha256_checked", lambda *a: True), \
                patch.object(mantissa, "vision_encoder_ready", lambda *a: False):   # (the encoder did not compile: said)
            self.assertIsNone(mantissa.qwen_vision_step(self.a(), {}, {}, self.d, self.d, self.d / "m.gguf"))

    def test_config(self):
        """The config: "vision" and the engine's --vision with the encoder, neither without; a setup again writes them
        from this setup's step 7 (an earlier text-only config turns pictures on)."""
        pack = self.d / "pack"
        (pack / "tokenizer").mkdir(parents=True)
        v = {"exe": "/b/mantissa-vision", "mmproj": "/m/vision/mmproj-F16.gguf", "model": "/m/x.gguf", "gpu": True}
        a = type("A", (), dict(port=None, env=[], host=None, api_key=None))()
        with patch.object(mantissa, "ROOT", self.d), patch.object(mantissa, "write_run_script", lambda *x: self.d / "run"):
            old = self.d / (mantissa.Q.config_stem("qwen", Q4) + ".json")
            old.write_text(json.dumps({"args": ["--pack", str(pack)], "vision_off": v}))
            for vision in (v, None):
                p = mantissa.write_config_qwen(a, {"gpus": [{"index": 0}]}, {}, pack, self.d / "x.gguf", 65536,
                                           self.d, self.d, vision, Q4, self.d / "y.gguf")
                c = json.loads(p.read_text())
                self.assertEqual((c.get("vision"), "--vision" in c["args"]), (vision, vision is not None))

    def test_shared_file_one_copy(self):
        """A file another setup has (the same mmproj in another models folder) is hard-linked by its size and
        sha256 - never by its name alone - with its sha256 record."""
        import hashlib
        body = b"mmproj" * 1000
        sha = hashlib.sha256(body).hexdigest()
        src = self.d / "Qwen4-35B-A3B-old" / "vision" / "mmproj-F16.gguf"
        src.parent.mkdir(parents=True)
        src.write_bytes(body)
        dst = self.d / "Qwen4-35B-A3B-UD-Q4_K_S" / "vision" / "mmproj-F16.gguf"
        other = self.d / "mantissa-other.json"                # (another Qwen config, its model in another folder)
        other.write_text(json.dumps({"exe": "/b/mantissa", "args": ["--pack", "/p"],
                                     "installer": {"family": "qwen", "model_dir": str(src.parent.parent)}}))
        with patch.object(mantissa, "configs", lambda: [other]):
            places = mantissa.qwen_places(self.d, "vision/mmproj-F16.gguf")
            self.assertIsNone(mantissa.link_published(dst, len(body), "0" * 64, places))   # (another file: not linked)
            self.assertFalse(dst.exists())
            self.assertEqual(mantissa.link_published(dst, len(body), sha, places), src)
        self.assertTrue(dst.exists())
        self.assertTrue(os.path.samefile(src, dst))
        self.assertIn("mmproj-F16.gguf", json.loads((dst.parent / mantissa.VERIFIED).read_text()))


class Qwen4(unittest.TestCase):
    """Qwen4-35B-A3B in unsloth's UD-Q4_K_S: its names and ids, the pinned manifest (two shards: the weights with the
    MTP block, the n-gram table), its config's measured settings and the KV cells kept in VRAM."""

    def setUp(self):
        self.d = Path(tempfile.mkdtemp())
        self.patches = [patch.object(mantissa, n, lambda *a, **k: None) for n in ("say", "ok", "warn", "step")]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in self.patches:
            p.stop()
        shutil.rmtree(self.d, ignore_errors=True)

    def test_names_and_ids(self):
        self.assertEqual(Q.shown("qwen", Q4, 34.18), "Qwen4-35B-A3B · unsloth UD-Q4_K_S (34 GB)")
        self.assertEqual(Q.config_stem("qwen", Q4), "mantissa-qwen4-35b")
        for name in ("qwen4-35b", "Qwen4-35B-A3B", "qwen4-35b-a3b-ud-q4_k_s", "qwen4"):
            self.assertEqual(Q.resolve(name), ("qwen", Q4), name)

    def test_manifest_pinned(self):
        m = mantissa.qwen_entry(Q4)
        self.assertEqual((m["repo"], m["revision"], m["folder"]), ("unsloth/Qwen4-35B-A3B-GGUF", Q4_REV, "UD-Q4_K_S"))
        self.assertEqual(list(m["files"]), Q4_SHARDS)
        for name, sha in m["sha256"].items():
            self.assertRegex(sha, r"^[0-9a-f]{64}$", name)
        self.assertEqual((m["ngram"], m["mtp"]), (Q4_SHARDS[1], None))   # (the MTP block: inside shard 1)
        self.assertEqual(m["files"][Q4_SHARDS[1]], 11520258240)
        self.assertAlmostEqual(m["download_gb"], 34.18, delta=0.01)
        u = "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/" + Q4_REV
        self.assertEqual(mantissa.file_url(m, Q4_SHARDS[0]), f"{u}/UD-Q4_K_S/{Q4_SHARDS[0]}")
        self.assertEqual(mantissa.qwen_dir(type("A", (), {"model_dir": None})(), self.d, {}, Q4),
                         self.d / "Qwen4-35B-A3B-UD-Q4_K_S")
        v = mantissa.qwen_vision_model(Q4)
        self.assertEqual((v["repo"], v["revision"], list(v["files"])),
                         ("unsloth/Qwen4-35B-A3B-GGUF", Q4_REV, ["mmproj-F16.gguf"]))
        self.assertEqual(v["sha256"]["mmproj-F16.gguf"],
                         "3805de49141d2695d7d399ec67766b9f9d9b5f7b00050c1f3e78b3793be77ac6")

    def test_kv_resident(self):
        """An 8 GB GPU keeps 20480 cells a layer in VRAM (measured: 64K decodes as fast as 16K), a 16 GB one 40960;
        a context that fits needs none."""
        self.assertEqual(mantissa.qwen4_kv_resident(65536, 8.0), 20480)
        self.assertEqual(mantissa.qwen4_kv_resident(65536, 16.0), 40960)
        self.assertIsNone(mantissa.qwen4_kv_resident(16384, 8.0))
        self.assertIsNone(mantissa.qwen4_kv_resident(65536, 32.0))

    def test_kv_choice(self):
        """INT8 in VRAM up to the resident window; past it 4-bit all in VRAM while that fits 12% of the VRAM (8 GB: up
        to 128K, measured at 120K); past that INT8 streamed (8 GB at 256K, 6 GB at 128K)."""
        vram = 8151 / 1024                                 # (the laptop's RTX 5070 as nvidia-smi reports it)
        self.assertEqual(mantissa.qwen4_kv(16384, vram), ("int8", None))
        for ctx in (32768, 65536, 131072):
            self.assertEqual(mantissa.qwen4_kv(ctx, vram), ("q4_0", None))
        self.assertEqual(mantissa.qwen4_kv(262144, vram), ("int8", 20480))
        self.assertEqual(mantissa.qwen4_kv(131072, 6.0), ("int8", 12288))
        self.assertEqual(mantissa.qwen4_kv(262144, 16.0), ("q4_0", None))
        self.assertAlmostEqual(mantissa.qwen_kv_gb(131072, kv="q4_0"), 0.86, places=2)

    def test_config(self):
        """Its measured settings: windows of 2 with the MTP drafter, prompts in the chunks the cache lends, the n-gram table read
        unbuffered with 256 rows in flight, the experts all in RAM when they fit, INT8 KV with the resident cells; the
        card's thinking-mode sampling and its template's default effort, high."""
        d = self.d / "Qwen4-35B-A3B-UD-Q4_K_S"
        pack = d / "pack"
        (pack / "tokenizer").mkdir(parents=True)
        (pack / "mtp").mkdir()
        (pack / "mtp" / "dense.txt").write_text("x")
        a = type("A", (), dict(port=None, env=[], host=None, api_key=None))()
        with patch.object(mantissa, "ROOT", self.d), patch.object(mantissa, "write_run_script", lambda *x: self.d / "run"):
            p = mantissa.write_config_qwen(a, {"gpus": [{"index": 0}]}, {}, pack, d / Q4_SHARDS[0], 65536, self.d, d,
                                       None, Q4, d / Q4_SHARDS[1], 20480)
        self.assertEqual(p.name, "mantissa-qwen4-35b.json")
        c = json.loads(p.read_text())
        args = c["args"]
        val = lambda k: args[args.index(k) + 1]   # noqa: E731
        self.assertEqual((val("--native"), val("--ple-gguf")), (str(d / Q4_SHARDS[0]), str(d / Q4_SHARDS[1])))
        self.assertEqual([val(k) for k in ("--spec", "--prefill", "--ple-io", "--ple-inflight", "--experts-from-gguf",
                                           "--kv", "--kv-resident", "--max-context", "--mtp", "--vram-reserve-mib",
                                           "--adapt-every", "--adapt-swaps", "--cuda-loading")],
                         ["2", "auto", "direct", "256", "auto", "int8", "20480", "65536", str(pack / "mtp"), "1200",
                          "1", "24", "lazy"])
        self.assertEqual(args.count("--vram-reserve-mib"), 1)
        self.assertEqual(args.count("--spec"), 1)
        self.assertEqual(c["sampling"], {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0})
        self.assertEqual((c["reasoning_effort"], c["model_name"]), ("high", "qwen4-35b-a3b"))
        self.assertEqual((c["installer"]["qwen_quant"], c["installer"]["quant"]), (Q4, "Qwen4-35B-A3B-UD-Q4_K_S"))
        self.assertEqual(Q.config_label(c), "Qwen4-35B-A3B · unsloth UD-Q4_K_S")
        # no --kv-resident when the context fits
        with patch.object(mantissa, "ROOT", self.d), patch.object(mantissa, "write_run_script", lambda *x: self.d / "run"):
            p = mantissa.write_config_qwen(a, {"gpus": [{"index": 0}]}, {}, pack, d / Q4_SHARDS[0], 16384, self.d, d,
                                       None, Q4, d / Q4_SHARDS[1])
        self.assertNotIn("--kv-resident", json.loads(p.read_text())["args"])
        self.assertNotIn("--kv-streaming", json.loads(p.read_text())["args"])
        # 4-bit all in VRAM: --kv q4_0 with streaming off, whatever --kv the config before had
        old = json.loads(p.read_text())
        old["args"][old["args"].index("--kv") + 1] = "int8"
        p.write_text(json.dumps(old))
        with patch.object(mantissa, "ROOT", self.d), patch.object(mantissa, "write_run_script", lambda *x: self.d / "run"):
            p = mantissa.write_config_qwen(a, {"gpus": [{"index": 0}]}, {}, pack, d / Q4_SHARDS[0], 131072, self.d, d,
                                       None, Q4, d / Q4_SHARDS[1], None, "q4_0")
        args = json.loads(p.read_text())["args"]
        self.assertEqual((val("--kv"), val("--kv-streaming"), args.count("--kv")), ("q4_0", "off", 1))
        self.assertNotIn("--kv-resident", args)


class Tiers(unittest.TestCase):
    """The settings by the card's VRAM (qwen4_tier): 6 GB a 32K context, 900 MiB of reserve and the prompt chunk
    the cache can lend; 8-12 GB 64K, also with that chunk (measured on the 8 GB laptop); 16 GB and more 128K in chunks
    of 2048; under 5.5 GiB the setup stops."""

    def test_rows(self):
        row = lambda v: (lambda t: (t["context"], t["reserve_mib"], t["prefill"], t["small"]))(mantissa.qwen4_tier(v))  # noqa: E731
        self.assertEqual(row(4.0), (32768, 900, "auto", True))
        self.assertEqual(row(6.0), (32768, 900, "auto", False))
        self.assertEqual(row(8151 / 1024), (65536, 1200, "auto", False))
        self.assertEqual(row(12.0), (65536, 1200, "auto", False))
        self.assertEqual(row(16.0), (131072, 1200, "2048", False))
        self.assertEqual(row(24.0), (131072, 1200, "2048", False))
        self.assertEqual(row(0.0), (65536, 1200, "auto", False))      # (not known: the measured row)

    def test_vram(self):
        self.assertEqual(mantissa.qwen4_vram_gib([{"vram_gb": 8.0}, {"vram_gb": 6.0}]), 14.0)
        self.assertEqual(mantissa.qwen4_vram_gib([{"vram_gb": 64.0, "unified_memory": True}]), 0.0)

    def test_ballast(self):
        """MANTISSA_BALLAST_MIB (a test: the engine holds that much VRAM) counts as a smaller card, from --env or the
        environment."""
        a = type("A", (), dict(env=["MANTISSA_BALLAST_MIB=2048"]))()
        self.assertEqual(mantissa.ballast_gib(a), 2.0)
        with patch.dict(os.environ, {"MANTISSA_BALLAST_MIB": "4096"}):
            self.assertEqual(mantissa.ballast_gib(type("A", (), dict(env=[]))()), 4.0)
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("MANTISSA_BALLAST_MIB", None)
            self.assertEqual(mantissa.ballast_gib(type("A", (), dict(env=[]))()), 0.0)

    def test_small_gpu(self):
        """A 6 GB card goes on; under QWEN4_MIN_VRAM_GIB (a 4 GB card, where the engine does not start) it stops."""
        with patch.object(mantissa, "fail", side_effect=SystemExit):
            mantissa.check_small_gpu(None, 6.0)
            mantissa.check_small_gpu(None, 0.0)                         # (unknown: not stopped)
            with self.assertRaises(SystemExit):
                mantissa.check_small_gpu(None, 3.96)

    def test_config(self):
        """A 6 GB card's config: --prefill auto and 900 MiB; a config before with the old default 1200 does not hold
        it there, a reserve set by hand is kept, --vram-reserve-mib on the command line wins."""
        d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, d, True)
        pack = d / "m" / "pack"
        (pack / "tokenizer").mkdir(parents=True)
        A = lambda r=None: type("A", (), dict(port=None, env=[], host=None, api_key=None, vram_reserve_mib=r))()  # noqa: E731
        pc = {"gpus": [{"index": 0, "vram_gb": 6.0}]}

        def write(a):
            with patch.object(mantissa, "ROOT", d), patch.object(mantissa, "write_run_script", lambda *x: d / "run"), \
                    patch.object(mantissa, "ok"):
                p = mantissa.write_config_qwen(a, pc, {}, pack, d / "x.gguf", 32768, d, d / "m", None, Q4, d / "y.gguf")
            args = json.loads(p.read_text())["args"]
            return p, args[args.index("--prefill") + 1], args[args.index("--vram-reserve-mib") + 1]

        p, prefill, reserve = write(A())
        self.assertEqual((prefill, reserve), ("auto", "900"))
        c = json.loads(p.read_text())
        c["args"][c["args"].index("--vram-reserve-mib") + 1] = "1200"     # (an older setup's default)
        p.write_text(json.dumps(c))
        self.assertEqual(write(A())[2], "900")
        c["args"][c["args"].index("--vram-reserve-mib") + 1] = "1500"     # (set by hand)
        p.write_text(json.dumps(c))
        self.assertEqual(write(A())[2], "1500")
        self.assertEqual(write(A(700))[2], "700")


class TierBench(unittest.TestCase):
    def test_tier_config(self):
        """tools/tier_bench.py: an 8 GB card's config acting as a 6 and a 4 GB one - the tier's settings, the KV for
        that card and the ballast that holds the rest; as itself, the config as it is (an old ballast dropped)."""
        import tier_bench
        cfg = {"args": ["--native", "x", "--max-context", "65536", "--vram-reserve-mib", "1200", "--prefill", "2048",
                        "--kv", "int8", "--kv-resident", "20480"], "env": {"MANTISSA_BALLAST_MIB": "512", "A": "1"}}
        six = tier_bench.tier_config(cfg, 5.96, 7.96)
        a = six["args"]
        val = lambda k: a[a.index(k) + 1] if k in a[:-1] else None  # noqa: E731
        t = mantissa.qwen4_tier(5.96)
        kv, resident = mantissa.qwen4_kv(t["context"], 5.96)
        self.assertEqual((val("--max-context"), val("--vram-reserve-mib"), val("--prefill"), val("--kv")),
                         (str(t["context"]), str(t["reserve_mib"]), t["prefill"], kv))
        self.assertEqual(val("--kv-resident"), str(resident) if resident else None)
        self.assertEqual(a.count("--max-context"), 1)
        self.assertEqual(six["env"], {"A": "1", "MANTISSA_BALLAST_MIB": "2048"})
        same = tier_bench.tier_config(cfg, 7.96, 7.96)
        self.assertEqual(same["args"], cfg["args"])
        self.assertEqual(same["env"], {"A": "1"})
        self.assertEqual(cfg["env"]["MANTISSA_BALLAST_MIB"], "512")     # (the installed config untouched)


if __name__ == "__main__":
    unittest.main()
