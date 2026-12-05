"""serve/test_access.py - Settings > Use on your phone (serve/access.py and the server's gate): where a request comes from
(a proxy on this PC is not this PC, a rebinding Host is not local), the sign-in with a PIN or a password and its cookie,
the lockout, what the internet may never use (a PIN, no protection), the API key as before, no hash ever sent, and the
listen switch moving the server without a restart.  Against the mock engine; another device is simulated as
`tailscale serve` brings it: from 127.0.0.1 with X-Forwarded-For.

    python -m unittest serve.test_access -v
"""
from __future__ import annotations

import json
import os
import socket
import sys
import tempfile
import unittest
import urllib.error
import urllib.request
from email.message import Message
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import access  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import ByteTokenizer, MockEngine, Service, serve  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
HOME, TAILNET, PUBLIC = "192.168.1.20", "100.101.102.103", "8.8.8.8"


def hdrs(d: dict) -> Message:
    m = Message()
    for k, v in d.items():
        m[k] = v
    return m


def own_address():
    """This machine's address on its default route (None without a network)."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.255.255.255", 1))
            ip = s.getsockname()[0]
        return None if ip.startswith("127.") else ip
    except OSError:
        return None


class Classes(unittest.TestCase):
    def test_ip_classes(self):
        for ip, cls in [("127.0.0.1", "loopback"), ("::1", "loopback"), ("::ffff:127.0.0.1", "loopback"),
                        ("192.168.0.5", "home"), ("10.1.2.3", "home"), ("172.20.0.1", "home"), ("169.254.3.4", "home"),
                        ("fe80::1%eth0", "home"), ("fd12:3456::1", "home"), ("::ffff:192.168.1.9", "home"),
                        ("100.64.0.1", "tailscale"), ("100.127.255.254", "tailscale"), ("fd7a:115c:a1e0::5", "tailscale"),
                        ("100.128.0.1", "public"), ("8.8.8.8", "public"), ("2001:db8::1", "public"),
                        ("172.32.0.1", "public"), ("", "public"), ("nonsense", "public")]:
            self.assertEqual(access.ip_class(ip), cls, ip)

    def test_proxy_on_this_pc_is_not_this_pc(self):
        """`tailscale serve` connects from 127.0.0.1: its requests are classed by the address it appended (the LAST
        X-Forwarded-For entry - a client can put anything before it), never as loopback."""
        c = access.client("127.0.0.1", hdrs({"Host": "pc.tail1.ts.net", "X-Forwarded-For": TAILNET}))
        self.assertEqual((c.cls, c.ip, c.proxied), ("tailscale", TAILNET, True))
        c = access.client("127.0.0.1", hdrs({"Host": "x.ts.net", "X-Forwarded-For": f"192.168.1.5, {PUBLIC}"}))
        self.assertEqual(c.cls, "public")                         # (Funnel: the forged home address before it is ignored)
        c = access.client("127.0.0.1", hdrs({"Host": "127.0.0.1:8080", "X-Forwarded-For": "127.0.0.1"}))
        self.assertEqual(c.cls, "public")                         # (a proxy saying "this PC": who is behind it is unknown)
        c = access.client("127.0.0.1", hdrs({"Host": "127.0.0.1", "Tailscale-User-Login": "me@example.com"}))
        self.assertEqual(c.cls, "public")                         # (a proxy header without an address)
        c = access.client("127.0.0.1", hdrs({"Host": "h", "Forwarded": 'for=192.0.2.1, for="[fd7a:115c:a1e0::9]:443"'}))
        self.assertEqual(c.cls, "tailscale")
        c = access.client("::1", hdrs({"Host": "[::1]:8080", "X-Real-IP": HOME}))
        self.assertEqual(c.cls, "home")
        self.assertEqual(access.client("127.0.0.1", hdrs({"Host": "127.0.0.1:8080"})).cls, "loopback")
        self.assertEqual(access.client("127.0.0.1", hdrs({"Host": "localhost:8080"})).cls, "loopback")
        # (a LAN client sending X-Forwarded-For is not believed: only a proxy on this PC is)
        self.assertEqual(access.client(PUBLIC, hdrs({"Host": "1.2.3.4", "X-Forwarded-For": HOME})).cls, "public")

    def test_https_only_when_the_proxy_says_so(self):
        c = access.client("127.0.0.1", hdrs({"Host": "pc.t.ts.net", "X-Forwarded-For": TAILNET, "X-Forwarded-Proto": "https"}))
        self.assertTrue(c.https)
        c = access.client(HOME, hdrs({"Host": HOME, "X-Forwarded-Proto": "https"}))
        self.assertFalse(c.https)                                 # (not from a proxy on this PC)

    def test_rebinding_host_is_public(self):
        """DNS rebinding: evil.example resolved to this PC - the Host header still names it."""
        for peer in ("127.0.0.1", HOME, TAILNET):
            self.assertEqual(access.client(peer, hdrs({"Host": "evil.example:8080"})).cls, "public", peer)
        for host in ("192.168.1.2:80", "[fe80::1]:8080", "mypc", "mypc.local", "pc.tail1.ts.net", "box.home.arpa", "localhost"):
            self.assertTrue(access.plain_host(host), host)
        for host in ("", "evil.example", "evil.example:8080", "127.0.0.1.nip.io"):
            self.assertFalse(access.plain_host(host), host)

    def test_modes_by_class(self):
        self.assertTrue(access.mode_allowed("pin", "home") and access.mode_allowed("none", "tailscale"))
        self.assertFalse(access.mode_allowed("pin", "public") or access.mode_allowed("none", "public"))
        self.assertTrue(access.mode_allowed("password", "public") and access.mode_allowed("apikey", "public"))

    def test_ipv6_lockout_counts_the_64(self):
        self.assertEqual(access.Client("public", "2001:db8:1:2:aaaa::1").key, access.Client("public", "2001:db8:1:2:bbbb::9").key)

    def test_serve_status(self):
        st = {"TCP": {"443": {"HTTPS": True}}, "Web": {"pc.tail1.ts.net:443": {"Handlers": {"/": {"Proxy": "http://127.0.0.1:8130"}}}},
              "AllowFunnel": {"pc.tail1.ts.net:443": True}}
        self.assertEqual(access.serve_url(st, 8130), {"url": "https://pc.tail1.ts.net/", "funnel": True})
        self.assertIsNone(access.serve_url(st, 8080))
        self.assertIsNone(access.serve_url(None, 8080))


class Store(unittest.TestCase):
    def test_hash_and_lockout(self):
        t = [1000.0]
        with tempfile.TemporaryDirectory() as d:
            a = access.Access(Path(d) / access.FILE, clock=lambda: t[0])
            a.set_mode("pin", "4821")
            raw = (Path(d) / access.FILE).read_text()
            self.assertNotIn("4821", raw)
            self.assertIn("scrypt", raw)
            for i in range(4):
                self.assertEqual(a.login("ip", "0000"), ("wrong", 4 - i))
            self.assertEqual(a.login("ip", "0000")[0], "locked")           # the 5th: 30 s
            self.assertEqual(a.login("ip", "4821")[0], "locked")           # (even the right PIN waits)
            self.assertEqual(a.login("other", "4821"), ("ok", 0))          # (another address is not locked)
            t[0] += 31
            self.assertEqual(a.login("ip", "0000"), ("locked", 60))        # the 6th failure: 60 s
            t[0] += 61
            self.assertEqual(a.login("ip", "4821"), ("ok", 0))
            self.assertEqual(a.login("ip", "1111"), ("wrong", 4))          # (a success starts the count over)
            # the file keeps the choice and a session over a restart, the token only as its hash
            tok = a.new_session("iPhone")
            self.assertNotIn(tok, (Path(d) / access.FILE).read_text())
            b = access.Access(Path(d) / access.FILE, clock=lambda: t[0])
            self.assertEqual(b.mode(), "pin")
            self.assertTrue(b.session_ok(tok))
            t[0] += access.SESSION_S + 1
            self.assertFalse(b.session_ok(tok))

    def test_overall_lock(self):
        t = [0.0]
        a = access.Access(clock=lambda: t[0])
        a.set_mode("pin", "4821")
        for i in range(access.FAILS_ALL):
            a.login(f"ip{i}", "0000")
        self.assertEqual(a.login("fresh", "4821")[0], "locked")

    def test_checks(self):
        a = access.Access()
        for mode, bad in (("pin", "123"), ("pin", "123456789"), ("pin", "12a4"), ("password", "short")):
            with self.assertRaises(ValueError):
                a.set_mode(mode, bad)
        self.assertEqual(a.mode(), "none")
        self.assertEqual(a.mode("k"), "apikey")                            # (before a choice: the key if there is one)

    def test_unreadable_file_refuses(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / access.FILE).write_text("{oops")
            a = access.Access(Path(d) / access.FILE)
            self.assertEqual(a.mode(), "apikey")
            self.assertEqual(a.login("ip", "x", ())[0], "wrong")


class Gate(unittest.TestCase):
    def setUp(self):
        tok = ByteTokenizer()
        self.svc = Service(MockEngine(tok, "</think>\n\nhello", max_context=8192), tok,
                           ChatTemplate(ROOT / "serve/chat_template.jinja"))
        self.tmp = tempfile.TemporaryDirectory()
        self.t = [1000.0]
        self.svc.access = access.Access(Path(self.tmp.name) / access.FILE, clock=lambda: self.t[0])
        self.httpd = serve(self.svc, port=0)
        self.port = self.httpd.server_address[1]
        self.base = f"http://127.0.0.1:{self.port}"

    def tearDown(self):
        self.svc.httpd.shutdown()
        self.svc.httpd.server_close()
        self.tmp.cleanup()

    def req(self, method, path, body=None, frm=None, headers=None, base=None):
        h = {"Content-Type": "application/json"} if body is not None else {}
        if frm:                                            # another device, as `tailscale serve` brings it
            h["X-Forwarded-For"] = frm
        h.update(headers or {})
        r = urllib.request.Request((base or self.base) + path, method=method, headers=h,
                                   data=json.dumps(body).encode() if body is not None else None)
        try:
            with urllib.request.urlopen(r, timeout=30) as resp:
                return resp.status, resp.headers, resp.read()
        except urllib.error.HTTPError as e:
            with e:
                return e.code, e.headers, e.read()

    def sign_in(self, secret, frm=HOME, headers=None):
        s, h, b = self.req("POST", "/api/login", {"secret": secret}, frm=frm, headers=headers)
        cookie = (h.get("Set-Cookie") or "").split(";")[0]
        return s, h, json.loads(b), {"Cookie": cookie} if cookie else {}

    def test_this_pc_needs_nothing(self):
        self.svc.access.set_mode("pin", "4821")
        s, _, b = self.req("GET", "/")
        self.assertEqual(s, 200)
        self.assertIn(b"web/app.js", b)
        self.assertEqual(self.req("GET", "/health")[0], 200)

    def test_pin_sign_in_and_cookie(self):
        self.svc.access.set_mode("pin", "4821")
        s, _, b = self.req("GET", "/", frm=TAILNET)
        self.assertEqual(s, 200)
        self.assertIn(b"web/login.js", b)                  # the sign-in page in place of the app
        self.assertNotIn(b"web/app.js", b)
        for path in ("/health", "/web/app.js", "/status", "/v1/models", "/api/access"):
            s, _, b = self.req("GET", path, frm=TAILNET)
            self.assertEqual(s, 401, path)
            self.assertTrue(json.loads(b)["sign_in"], path)
        for path in ("/web/login.js", "/web/login.css", "/web/manifest.webmanifest", "/web/icon-180.png"):
            self.assertEqual(self.req("GET", path, frm=TAILNET)[0], 200, path)
        st = json.loads(self.req("GET", "/api/login", frm=TAILNET)[2])
        self.assertEqual((st["mode"], st["needed"], st["allowed"]), ("pin", True, True))
        s, _, out, _ = self.sign_in("1111", frm=TAILNET)
        self.assertEqual((s, out["left"]), (401, 4))
        s, h, out, ck = self.sign_in("4821", frm=TAILNET)
        self.assertEqual(s, 200)
        sc = h["Set-Cookie"]
        for part in ("HttpOnly", "SameSite=Strict", "Path=/", f"Max-Age={access.SESSION_S}"):
            self.assertIn(part, sc)
        self.assertNotIn("Secure", sc)                     # (plain http: a Secure cookie would never come back)
        self.assertIn(b"web/app.js", self.req("GET", "/", frm=TAILNET, headers=ck)[2])
        self.assertEqual(self.req("GET", "/health", frm=TAILNET, headers=ck)[0], 200)
        s, _, b = self.req("POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}]},
                           frm=TAILNET, headers=ck)
        self.assertEqual(s, 200, b)                        # (the page's own chat: the cookie, no API key)
        # over `tailscale serve`'s https: the cookie is Secure
        s, h, _, _ = self.sign_in("4821", frm=TAILNET, headers={"X-Forwarded-Proto": "https"})
        self.assertIn("; Secure", h["Set-Cookie"])
        # signing out ends this cookie
        self.req("POST", "/api/logout", {}, frm=TAILNET, headers=ck)
        self.assertEqual(self.req("GET", "/health", frm=TAILNET, headers=ck)[0], 401)

    def test_wrong_pin_locks_out(self):
        self.svc.access.set_mode("pin", "4821")
        for _ in range(4):
            self.assertEqual(self.sign_in("0000")[0], 401)
        s, h, out, _ = self.sign_in("0000")
        self.assertEqual((s, h["Retry-After"]), (429, "30"))
        self.assertEqual(self.sign_in("4821")[0], 429)                     # (the right PIN waits too)
        self.assertEqual(json.loads(self.req("GET", "/api/login", frm=HOME)[2])["wait"], 30)
        self.assertEqual(self.sign_in("4821", frm="192.168.1.21")[0], 200)  # (another phone is not locked)
        self.t[0] += 31
        self.assertEqual(self.sign_in("4821")[0], 200)

    def test_password(self):
        self.svc.access.set_mode("password", "correct horse")
        self.assertEqual(self.sign_in("correct horsE", frm=PUBLIC)[0], 401)
        s, _, _, ck = self.sign_in("correct horse", frm=PUBLIC)
        self.assertEqual(s, 200)                                           # (from the internet: a password works)
        self.assertEqual(self.req("GET", "/health", frm=PUBLIC, headers=ck)[0], 200)

    def test_internet_never_gets_pin_or_none(self):
        self.svc.access.set_mode("pin", "4821")
        st = json.loads(self.req("GET", "/api/login", frm=PUBLIC)[2])
        self.assertFalse(st["allowed"])
        self.assertIn(b"web/login.js", self.req("GET", "/", frm=PUBLIC)[2])   # (the page that says why)
        self.assertEqual(self.sign_in("4821", frm=PUBLIC)[0], 403)
        self.assertEqual(self.req("GET", "/health", frm=PUBLIC)[0], 403)
        self.svc.access.set_mode("none")
        self.assertEqual(self.req("GET", "/health", frm=HOME)[0], 200)        # home: in, as before
        self.assertEqual(self.req("GET", "/health", frm=TAILNET)[0], 200)
        self.assertEqual(self.req("GET", "/health", frm=PUBLIC)[0], 403)
        self.assertEqual(self.req("POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": "x"}]},
                                  frm=PUBLIC)[0], 403)
        # DNS rebinding to this PC: loopback, but its Host names another site - no free pass
        self.assertEqual(self.req("GET", "/health", headers={"Host": "evil.example"})[0], 403)

    def test_api_key_unchanged(self):
        self.svc.api_key = "k1,k2"
        self.assertEqual(self.req("GET", "/v1/models")[0], 401)               # this PC: the key, as always
        self.assertEqual(self.req("GET", "/v1/models", headers={"Authorization": "Bearer k1"})[0], 200)
        self.assertEqual(self.req("GET", "/v1/models", headers={"x-api-key": "k2"})[0], 200)
        self.assertEqual(self.req("GET", "/v1/models", frm=PUBLIC, headers={"Authorization": "Bearer k2"})[0], 200)
        self.assertEqual(self.req("GET", "/v1/models", frm=HOME)[0], 401)
        self.assertEqual(self.svc.access.mode(self.svc.api_key), "apikey")    # (no choice made: the key guards)
        self.assertIn(b"web/login.js", self.req("GET", "/", frm=PUBLIC)[2])
        s, _, _, ck = self.sign_in("k2", frm=PUBLIC)                          # a browser signs in with the key
        self.assertEqual(s, 200)
        self.assertEqual(self.req("GET", "/health", frm=PUBLIC, headers=ck)[0], 200)
        # PIN mode keeps /v1/* behind the key for apps; the signed-in page goes on with its cookie
        self.svc.access.set_mode("pin", "4821")
        s, _, _, ck = self.sign_in("4821")
        self.assertEqual(self.req("GET", "/v1/models", frm=HOME, headers=ck)[0], 200)
        self.assertEqual(self.req("GET", "/v1/models", frm=HOME)[0], 401)
        self.assertEqual(self.req("GET", "/v1/models", frm=HOME, headers={"Authorization": "Bearer k1"})[0], 200)
        # wrong keys from another device are counted like wrong PINs
        for _ in range(5):
            self.req("GET", "/v1/models", frm=PUBLIC, headers={"Authorization": "Bearer guess"})
        s, h, _ = self.req("GET", "/v1/models", frm=PUBLIC, headers={"Authorization": "Bearer k1"})
        self.assertEqual((s, h["Retry-After"]), (429, "30"))

    def test_settings_endpoints(self):
        s, _, b = self.req("POST", "/api/access", {"mode": "pin", "secret": "4821"})
        self.assertEqual(s, 200, b)
        info = json.loads(self.req("GET", "/api/access")[2])
        self.assertEqual((info["mode"], info["secret"]["pin"], info["local"]), ("pin", True, True))
        raw = json.dumps(info)
        for word in ("hash", "salt", "4821", "scrypt"):
            self.assertNotIn(word, raw)
        self.assertEqual(self.req("POST", "/api/access", {"mode": "pin", "secret": "12"})[0], 400)
        # a phone signed in sees the page, may sign the others out, may not change the protection
        _, _, _, ck1 = self.sign_in("4821")
        _, _, _, ck2 = self.sign_in("4821", frm="192.168.1.30")
        info = json.loads(self.req("GET", "/api/access", frm=HOME, headers=ck1)[2])
        self.assertEqual((info["local"], info["sessions"]), (False, 2))
        for path, body in (("/api/access", {"mode": "none"}), ("/api/access/listen", {"on": False}), ("/api/access/key", {})):
            self.assertEqual(self.req("POST", path, body, frm=HOME, headers=ck1)[0], 403, path)
        self.assertEqual(json.loads(self.req("POST", "/api/access/signout", {}, frm=HOME, headers=ck1)[2])["signed_out"], 1)
        self.assertEqual(self.req("GET", "/health", frm="192.168.1.30", headers=ck2)[0], 401)
        self.assertEqual(self.req("GET", "/health", frm=HOME, headers=ck1)[0], 200)
        # a new PIN signs everyone out
        self.req("POST", "/api/access", {"mode": "pin", "secret": "99887766"})
        self.assertEqual(self.req("GET", "/health", frm=HOME, headers=ck1)[0], 401)
        # the API key: made when chosen, shown to this PC only
        out = json.loads(self.req("POST", "/api/access", {"mode": "apikey"})[2])
        self.assertTrue(out["made_key"])
        self.assertEqual(out["key"], self.svc.api_key)                    # (the page keeps it: it guards this PC too)
        self.assertEqual(self.req("GET", "/api/access")[0], 401)
        auth = {"Authorization": "Bearer " + self.svc.api_key}
        key = json.loads(self.req("GET", "/api/access", headers=auth)[2])["api_key"]
        self.assertEqual((key["key"], key["from"]), (self.svc.api_key, "page"))
        self.assertIsNone(json.loads(self.req("GET", "/api/access", frm=HOME, headers=auth)[2])["api_key"]["key"])
        old = self.svc.api_key
        new = json.loads(self.req("POST", "/api/access/key", {}, headers=auth)[2])["key"]
        self.assertNotEqual(new, old)
        self.assertEqual(self.req("GET", "/v1/models", headers={"Authorization": "Bearer " + old})[0], 401)
        self.assertIn(new, (Path(self.tmp.name) / access.FILE).read_text())
        # a foreign page cannot post here (CSRF)
        self.assertEqual(self.req("POST", "/api/access", {"mode": "none"},
                                  headers={"Origin": "http://evil.example", "Authorization": "Bearer " + new})[0], 403)

    def test_listen_switch_moves_without_restart(self):
        s, _, b = self.req("POST", "/api/access/listen", {"on": True})
        self.assertEqual((s, json.loads(b)["applied"]), (200, "now"))
        self.assertEqual(self.svc.listen, ("0.0.0.0", self.port))
        self.assertTrue(self.svc.access.listen())
        self.assertEqual(self.req("GET", "/health")[0], 200)              # (this PC still reaches it, same port)
        lan = own_address()
        if lan:                                                            # this machine's own network address: not loopback
            self.svc.access.set_mode("pin", "4821")
            s, _, b = self.req("GET", "/health", base=f"http://{lan}:{self.port}")
            self.assertEqual(s, 401 if access.ip_class(lan) in ("home", "tailscale") else 403, b)
            self.svc.access.set_mode("none")
        s, _, b = self.req("POST", "/api/access/listen", {"on": False})
        self.assertEqual(json.loads(b)["applied"], "now")
        self.assertEqual(self.svc.listen, ("127.0.0.1", self.port))
        self.assertEqual(self.req("GET", "/health")[0], 200)
        if lan:
            with self.assertRaises(OSError):
                socket.create_connection((lan, self.port), timeout=2).close()

    def test_listen_falls_back_to_a_restart(self):
        """Where the address cannot be swapped live: the page is told, and offers mantissa.py's restart (never a silent
        model reload)."""
        from unittest import mock
        import serve.server as SV
        with mock.patch.object(SV, "rebind", side_effect=OSError("in use")), \
                mock.patch.dict(os.environ, {"MANTISSA_RESTART_ON_UPDATE": ""}):
            self.assertEqual(self.svc.set_listen(True)["applied"], "next start")
        self.assertTrue(self.svc.access.listen())                          # (saved for the next start all the same)
        self.svc.config_path = str(Path(self.tmp.name) / "mantissa-x.json")
        with mock.patch.object(SV, "rebind", side_effect=OSError("in use")), \
                mock.patch.dict(os.environ, {"MANTISSA_RESTART_ON_UPDATE": "1"}), \
                mock.patch.object(self.svc, "_restart_into") as again:
            self.assertEqual(self.svc.set_listen(True)["applied"], "restart")
            again.assert_not_called()
            self.assertEqual(self.svc.set_listen(True, restart=True)["applied"], "restarting")
            again.assert_called_once()
        self.svc.host_from = "--host"
        with self.assertRaises(ValueError):
            self.svc.set_listen(False)


if __name__ == "__main__":
    unittest.main()
