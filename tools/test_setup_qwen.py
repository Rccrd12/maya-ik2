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


NGRAM_SHA = "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4"
# unsloth's Q3 / Q4 GGUFs of Qwen4-35B-A3B: key -> (quant, shard 1's size, its sha256, experts GiB), from the files'
# headers and the Hugging Face API at Q4_REV (bench/qwen4-quants.md)
QUANTS = {
    "qwen4-35b-iq3_xxs": ("UD-IQ3_XXS", 17214963808, "5dd9d1b30830d9573649aa1d2d2e5a6533e2f6c8eba27bd6e042c6a2adb50ecb", 13.2),
    "qwen4-35b-iq3_s": ("UD-IQ3_S", 18288935008, "63ad2e3c3a7c34cc35d68f94e57a9de3b809831f869510fc2a31663874f21f74", 14.5),
    "qwen4-35b-q3_k_xl": ("UD-Q3_K_XL", 19360743520, "3ecae346a732f093669d01389afa4f2c3a2cf5cc0642a4fc58e4cc2733050967", 15.0),
    "qwen4-35b-iq4_xs": ("UD-IQ4_XS", 20516282464, "513d029c8c267ee07c9d6742dd9958629bb73d4046604524ce3a6734b813120c", 16.2),
    "qwen4-35b-iq4_nl": ("UD-IQ4_NL", 21581766752, "0a424f33976fab7bd827b2234482eb53e1b330bda3fc8a9c2d0fdb0c8c67c71b", 17.0),
    Q4: ("UD-Q4_K_S", 22655508576, "2c7ff82385a3c49321cc38c45f9f69b637d896237ee9d8111c3dbe7b6c5e79df", 18.0),
    "qwen4-35b-q4_k_m": ("UD-Q4_K_M", 23664328800, "e726deb276e49404c7f4c9f9b095755f658504fc7a2debd81c23f50be45f7d76", 18.8),
    "qwen4-35b-q4_k_xl": ("UD-Q4_K_XL", 24719106144, "c70ce391c1a6bb464837e52c5c5648292cb48b7ab38fb01b2238ed0676b97cb8", 19.9),
}


class Qwen4Quants(unittest.TestCase):
    """unsloth's eight Q3 / Q4 GGUFs of Qwen4-35B-A3B: one pinned manifest each, smallest first, the n-gram shard one
    file under eight names (linked, not downloaded again), the ids, the quant the RAM recommends and the choice."""

    def setUp(self):
        self.d = Path(tempfile.mkdtemp())
        self.patches = [patch.object(mantissa, n, lambda *a, **k: None) for n in ("say", "ok", "warn", "step")]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in self.patches:
            p.stop()
        shutil.rmtree(self.d, ignore_errors=True)

    def test_manifests(self):
        self.assertEqual(mantissa.QWEN_QUANTS, tuple(QUANTS))   # (smallest first: the setup's menu order)
        for key, (quant, size, sha, gib) in QUANTS.items():
            m = mantissa.qwen_entry(key)
            s1, s2 = (f"Qwen4-35B-A3B-{quant}-0000{i}-of-00002.gguf" for i in (1, 2))
            self.assertEqual((m["repo"], m["revision"], m["folder"]), ("unsloth/Qwen4-35B-A3B-GGUF", Q4_REV, quant))
            self.assertEqual(list(m["files"]), [s1, s2], key)
            self.assertEqual((m["files"][s1], m["sha256"][s1]), (size, sha), key)
            self.assertEqual((m["files"][s2], m["sha256"][s2], m["ngram"]), (11520258240, NGRAM_SHA, s2), key)
            self.assertEqual((m["experts_gib"], m["memory_gb"]), (gib, round(size / 1e9)), key)
            self.assertEqual(mantissa.QWEN_UNSLOTH[key][0], f"Qwen4-35B-A3B-{quant}")
            self.assertEqual(mantissa.QWEN_UNSLOTH[key][2], "qwen4-35b-a3b")   # (one served name: clients unchanged)
            self.assertEqual(mantissa.qwen_vision_model(key)["sha256"], mantissa.qwen_vision_model(Q4)["sha256"])
            self.assertEqual(Q.shown("qwen", key), f"Qwen4-35B-A3B · unsloth {quant}")
            self.assertEqual(Q.config_stem("qwen", key), "mantissa-qwen4-35b")

    def test_ids(self):
        for key, (quant, *_r) in QUANTS.items():
            for name in (key, f"qwen4-35b-a3b-{quant.lower()}", f"Qwen4-35B-{quant}"):
                self.assertEqual(Q.resolve(name), ("qwen", key), name)
                a = type("A", (), {"model": name, "qwen_quant": None})()
                self.assertIsNone(mantissa.model_option(a))
                self.assertEqual(a.qwen_quant, key)
        a = type("A", (), {"model": "qwen4-35b-iq3_xxs", "qwen_quant": "qwen4-35b-q4_k_xl"})()
        self.assertIn("give one of them", mantissa.model_option(a))

    def test_ngram_shard_one_file(self):
        """The n-gram shard of any quant is found, by its sha256, under another quant's name in that quant's folder."""
        names = mantissa.qwen_same_file(NGRAM_SHA, "Qwen4-35B-A3B-UD-IQ3_XXS-00002-of-00002.gguf")
        self.assertEqual(names[0], "Qwen4-35B-A3B-UD-IQ3_XXS-00002-of-00002.gguf")
        self.assertEqual(len(names), len(QUANTS))
        self.assertEqual(mantissa.qwen_same_file(QUANTS[Q4][2], "x.gguf"), ["x.gguf", Q4_SHARDS[0]])

    def test_ngram_shard_linked(self):
        """A second quant's set-up links the n-gram shard from the first one's folder (same size and sha256, another
        name) and downloads only its own first shard.  (The search of the PC is off: this one is about the setups here.)"""
        import hashlib
        body = b"ngram" * 1000
        sha = hashlib.sha256(body).hexdigest()
        q4 = self.d / "Qwen4-35B-A3B-UD-Q4_K_S"
        q4.mkdir()
        (q4 / Q4_SHARDS[1]).write_bytes(body)
        iq3 = self.d / "Qwen4-35B-A3B-UD-IQ3_XXS"
        s1, s2 = (f"Qwen4-35B-A3B-UD-IQ3_XXS-0000{i}-of-00002.gguf" for i in (1, 2))
        entry = {"files": {s1: 10, s2: len(body)}, "sha256": {s1: "0" * 64, s2: sha}, "download_gb": 1.0}
        same = lambda h, n: [n, Q4_SHARDS[1]] if h == sha else [n]   # noqa: E731
        asked = []

        def offer(a, label, d, files, m):
            asked.append([f.name for f in files if mantissa.file_incomplete(m, f)])
            return False
        with patch.object(mantissa, "qwen_entry", lambda k: entry), patch.object(mantissa, "qwen_same_file", same), \
                patch.object(mantissa, "configs", lambda: []), patch.object(mantissa, "offer_download", offer):
            self.assertIsNone(mantissa.qwen_model_step(type("A", (), {"no_search": True})(), iq3, "qwen4-35b-iq3_xxs", self.d))
        self.assertTrue(os.path.samefile(q4 / Q4_SHARDS[1], iq3 / s2))
        self.assertEqual(asked, [[s1]])

    def test_recommended(self):
        """The largest quant whose experts, less the VRAM cache beyond an 8 GB GPU's, leave QWEN4_RAM_HEADROOM_GIB of
        the RAM: 8 GB + 32 GB UD-Q4_K_S (as before), less RAM the smallest, more VRAM or RAM larger ones."""
        rec = mantissa.recommended_qwen_quant
        self.assertEqual(rec(31.6), Q4)
        self.assertEqual(rec(31.6, 7.96), Q4)
        self.assertEqual(rec(23.6), "qwen4-35b-iq3_xxs")
        self.assertEqual(rec(15.6), "qwen4-35b-iq3_xxs")
        self.assertEqual(rec(28.0), "qwen4-35b-q3_k_xl")
        self.assertEqual(rec(63.0), "qwen4-35b-q4_k_xl")
        self.assertEqual(rec(31.6, 6.0), "qwen4-35b-iq4_xs")
        self.assertEqual(rec(31.6, 4.0), "qwen4-35b-q3_k_xl")
        self.assertEqual(rec(31.6, 16.0), "qwen4-35b-q4_k_xl")
        self.assertEqual(rec(15.6, 16.0), "qwen4-35b-iq3_xxs")
        self.assertEqual(rec(23.6, 16.0), Q4)
        self.assertEqual(mantissa.qwen4_cache_gib(3.0), 0.0)

    def test_choice(self):
        """--qwen-quant wins; --yes takes the recommended one on a first setup and the one set up before otherwise;
        no RAM reading (an older caller): the one before, else UD-Q4_K_S."""
        pick = mantissa.choose_qwen_quant
        yes = lambda q=None: type("A", (), {"qwen_quant": q, "yes": True})()   # noqa: E731
        before = {"installer": {"qwen_quant": "qwen4-35b-iq4_xs"}}
        self.assertEqual(pick(yes("qwen4-35b-q4_k_m"), before, 31.6), "qwen4-35b-q4_k_m")
        with patch.object(mantissa, "ask", lambda q, opts, default, y: default):
            self.assertEqual(pick(yes(), {}, 31.6), Q4)
            self.assertEqual(pick(yes(), {}, 23.6), "qwen4-35b-iq3_xxs")
            self.assertEqual(pick(yes(), {}, 31.6, 16.0), "qwen4-35b-q4_k_xl")
            self.assertEqual(pick(yes(), before, 31.6), "qwen4-35b-iq4_xs")
        self.assertEqual(pick(yes(), before), "qwen4-35b-iq4_xs")
        self.assertEqual(pick(yes(), {}), Q4)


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
        """Its measured settings: windows of 2 with the MTP drafter, prompts in chunks of 2048, the n-gram table read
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
                         ["2", "2048", "direct", "256", "auto", "int8", "20480", "65536", str(pack / "mtp"), "1200",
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


if __name__ == "__main__":
    unittest.main()
