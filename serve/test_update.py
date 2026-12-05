"""serve/test_update.py - About > Updates: the version compare, the release summary, which folders may update themselves,
and the update itself (a fast-forward to the release's tag, then the server's exit for mantissa.py) - against a throwaway
git "origin" with two releases, nothing from the network.

    python -m unittest serve.test_update -v
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import update as U  # noqa: E402

HAVE_GIT = shutil.which("git") is not None


def sh(cwd, *args):
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "init.defaultBranch=main", *args],
                   cwd=cwd, check=True, capture_output=True)


class Pieces(unittest.TestCase):
    def test_versions(self):
        self.assertEqual(U.vtuple("v1.0.18"), (1, 0, 18))
        self.assertEqual(U.vtuple("1.0.9"), (1, 0, 9))
        self.assertGreater(U.vtuple("v1.0.10"), U.vtuple("1.0.9"))     # numbers, not text
        self.assertIsNone(U.vtuple("--upload-pack=x"))                  # never handed to git
        self.assertIsNone(U.vtuple(None))

    def test_summary_is_the_first_sentence(self):
        notes = "**Qwen4 is out: the closest to FP8.**\nUpdate: `git pull`\n\n## What's new\n- a"
        self.assertEqual(U.summary(notes), "Qwen4 is out: the closest to FP8.")
        self.assertEqual(U.summary("## What's new\n- only a list"), "- only a list")

    def test_newer(self):
        u = U.Updater("1.0.17")
        u.latest = {"version": "1.0.18", "tag": "v1.0.18"}
        self.assertTrue(u.newer())
        u.latest = {"version": "1.0.17", "tag": "v1.0.17"}
        self.assertFalse(u.newer())

    def test_github_unreachable_is_said_and_retried_later(self):
        u = U.Updater("1.0.17")
        with mock.patch.object(U.urllib.request, "urlopen", side_effect=OSError("offline")):
            info = u.check()
        self.assertIn("GitHub could not be reached", info["error"])
        self.assertFalse(info["newer"])
        with mock.patch.object(U.urllib.request, "urlopen") as again:
            u.check()                                   # within the retry pause: not asked again
            again.assert_not_called()

    def test_check_off(self):
        with mock.patch.dict(os.environ, {"MANTISSA_UPDATE_CHECK": "0"}), \
                mock.patch.object(U.urllib.request, "urlopen") as net:
            self.assertFalse(U.Updater("1.0.17").check(force=True)["enabled"])
            net.assert_not_called()


@unittest.skipUnless(HAVE_GIT, "git is not installed")
class Updating(unittest.TestCase):
    """An origin with v1.0.0 and v1.0.1, a clone at v1.0.0, and the server's side of the update."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        src = self.tmp / "src"
        src.mkdir()
        sh(src, "init")
        (src / "VERSION").write_text("1.0.0\n")
        sh(src, "add", "VERSION")
        sh(src, "commit", "-m", "1.0.0")
        sh(src, "tag", "-a", "v1.0.0", "-m", "v1.0.0")
        sh(self.tmp, "clone", "-q", str(src), "clone")
        (src / "VERSION").write_text("1.0.1\n")
        sh(src, "commit", "-am", "1.0.1")
        sh(src, "tag", "-a", "v1.0.1", "-m", "v1.0.1")
        self.clone = self.tmp / "clone"
        self.u = U.Updater("1.0.0", root=self.clone)
        self.u.latest = {"version": "1.0.1", "tag": "v1.0.1", "url": None, "summary": ""}
        self.env = mock.patch.dict(os.environ, {U.SUPERVISED: "1"})
        self.env.start()

    def tearDown(self):
        self.env.stop()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def svc(self):
        s = mock.Mock()
        s.fifo = threading.Lock()
        return s

    def run_update(self):
        svc = self.svc()
        with mock.patch.object(U.os, "_exit") as ex:
            self.u.start(svc)
            self.u.thread.join(60)
        return svc, ex

    def test_update_moves_to_the_tag_and_ends_for_mantissa_py(self):
        info = self.u.info()
        self.assertTrue(info["can_update"], info["blocker"])
        svc, ex = self.run_update()
        self.assertEqual((self.clone / "VERSION").read_text().strip(), "1.0.1")
        svc.close_for_restart.assert_called_once()
        ex.assert_called_once_with(U.UPDATE_EXIT)

    def test_local_changes_block_it(self):
        (self.clone / "VERSION").write_text("mine\n")
        info = self.u.info()
        self.assertFalse(info["can_update"])
        self.assertIn("changed by hand", info["blocker"])
        with self.assertRaises(ValueError):
            self.u.start(self.svc())

    def test_not_started_by_mantissa_sh(self):
        del os.environ[U.SUPERVISED]
        self.assertIn("setup.sh", self.u.info()["blocker"])

    def test_not_a_checkout(self):
        shutil.rmtree(self.clone / ".git", onerror=lambda f, p, e: (os.chmod(p, 0o700), f(p)))
        self.assertIn("not a git checkout", self.u.info()["blocker"])
        self.assertIn("download", self.u.info()["by_hand"])
        self.assertIn("new folder", self.u.info()["by_hand"])

    def test_the_windows_app_updates_from_its_installer(self):
        shutil.rmtree(self.clone / ".git", onerror=lambda f, p, e: (os.chmod(p, 0o700), f(p)))
        (self.clone / "build").mkdir(exist_ok=True)
        (self.clone / "build" / "MANTISSA-BUILD.json").write_text('{"prebuilt": "v1.0.1", "archs": [86]}')
        self.assertIn("Mantissa-Setup.exe", self.u.info()["by_hand"])

    def test_a_diverged_folder_fails_and_keeps_serving(self):
        sh(self.clone, "commit", "--allow-empty", "-m", "a commit of my own")
        svc, ex = self.run_update()
        ex.assert_not_called()
        svc.close_for_restart.assert_not_called()
        self.assertEqual(self.u.state["state"], "failed")
        self.assertIn("git pull", self.u.state["error"])
        self.assertEqual((self.clone / "VERSION").read_text().strip(), "1.0.0")


if __name__ == "__main__":
    unittest.main()


class WindowsApp(unittest.TestCase):
    """Mantissa for Windows (build/MANTISSA-BUILD.json says "prebuilt"): the update is the release's
    Mantissa-Setup.exe, downloaded and checked here, then left for mantissa_app.py to install - no git."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.root = self.tmp / "Mantissa"
        (self.root / "build").mkdir(parents=True)
        (self.root / "build" / "MANTISSA-BUILD.json").write_text('{"prebuilt": "v1.0.0", "archs": [86]}')
        self.u = U.Updater("1.0.0", root=self.root)
        self.u.latest = {"version": "1.0.1", "tag": "v1.0.1", "repo": "Rccrd12/mantissa"}
        env = mock.patch.dict(os.environ, {U.SUPERVISED: "1", "MANTISSA_UPDATE_DIR": str(self.tmp / "dl")})
        env.start()
        self.addCleanup(env.stop)
        self.svc = mock.Mock()
        self.svc.fifo = threading.Lock()

    def run_update(self, payload: bytes, sha: str):
        def download(url, dest, progress=None):
            progress(len(payload) // 2, len(payload))
            dest.write_bytes(payload)
            import hashlib
            return hashlib.sha256(payload).hexdigest()
        exits = []
        with mock.patch.object(U, "fetch_text", return_value=f"{sha}  Mantissa-Setup.exe\n") as ft, \
                mock.patch.object(U, "download", side_effect=download), \
                mock.patch.object(U.os, "_exit", side_effect=exits.append), \
                mock.patch.object(U, "on_windows", return_value=True):
            self.assertTrue(self.u.info()["can_update"])
            self.u.start(self.svc)
            self.u.thread.join(10)
        return ft, exits

    def test_it_can_update_itself_on_windows_only(self):
        info = self.u.info()
        self.assertTrue(info["app"])
        with mock.patch.object(U, "on_windows", return_value=True):
            self.assertIsNone(self.u.blocker())
        with mock.patch.object(U, "on_windows", return_value=False):
            self.assertIn("Windows", self.u.blocker())

    def test_the_installer_is_downloaded_checked_and_left_for_the_app(self):
        import hashlib
        payload = b"MZ installer"
        ft, exits = self.run_update(payload, hashlib.sha256(payload).hexdigest())
        ft.assert_called_once_with("https://github.com/Rccrd12/mantissa/releases/download/v1.0.1/Mantissa-Setup.exe.sha256")
        self.assertEqual(exits, [U.UPDATE_EXIT])
        self.svc.close_for_restart.assert_called_once()
        note = __import__("json").loads((self.root / U.APP_UPDATE).read_text())
        self.assertEqual(note["tag"], "v1.0.1")
        self.assertEqual(Path(note["installer"]).read_bytes(), payload)
        self.assertEqual(self.u.state["phase"], "installing")

    def test_a_download_that_does_not_match_is_not_installed(self):
        ft, exits = self.run_update(b"MZ tampered", "0" * 64)
        self.assertEqual(exits, [])
        self.assertEqual(self.u.state["state"], "failed")
        self.assertIn("sha256", self.u.state["error"])
        self.assertFalse((self.root / U.APP_UPDATE).exists())
        self.svc.close_for_restart.assert_not_called()

    def test_a_release_without_the_installer(self):
        err = U.urllib.error.HTTPError("u", 404, "Not Found", {}, None)
        with mock.patch.object(U, "fetch_text", side_effect=err), mock.patch.object(U.os, "_exit") as ex, \
                mock.patch.object(U, "on_windows", return_value=True):
            self.u.start(self.svc)
            self.u.thread.join(10)
            ex.assert_not_called()
        self.assertIn("no Mantissa-Setup.exe", self.u.state["error"])

    def test_download_is_whole_or_nothing(self):
        class R:
            headers = {"Content-Length": "10"}
            def __init__(self): self.chunks = [b"12345", b""]
            def read(self, n): return self.chunks.pop(0)
            def __enter__(self): return self
            def __exit__(self, *a): return False
        dest = self.tmp / "x.exe"
        with mock.patch.object(U.urllib.request, "urlopen", return_value=R()):
            with self.assertRaises(RuntimeError):
                U.download("https://example.invalid/x", dest)
        self.assertFalse(dest.exists())
        self.assertFalse(dest.with_name("x.exe.part").exists())
