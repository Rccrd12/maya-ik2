"""serve/access.py - who may use Mantissa from another device: the web app's Settings > Use on your phone.

Every request is put in one of four classes by where it comes from: loopback (this PC), home (a private network: RFC 1918,
link-local, IPv6 ULA), tailscale (100.64.0.0/10, fd7a:115c:a1e0::/48) or public (anything else).  This PC needs nothing.
The others need what the owner chose: none (home and Tailscale only), a PIN (home and Tailscale only: 4-8 digits are
guessable from the internet whatever the lockout), a password or the API key.  A browser signs in once on a small page
and gets a session cookie; an API client sends the key as it always did (Bearer or x-api-key).

Two ways a request can look local without being so, both closed here:
- a proxy on this PC (`tailscale serve`, a reverse proxy) connects from 127.0.0.1: a request with forwarding headers is
  classed by the address the proxy appended (the last X-Forwarded-For entry, which a client cannot forge), never as
  loopback;
- DNS rebinding: a web page on evil.example resolves its own name to 127.0.0.1 or to this PC's LAN address and calls the
  server from the visitor's browser.  Its Host header still says evil.example, so a request whose Host is not an address
  or a local name (localhost, a single label, .local, .lan, .home.arpa, .internal, .ts.net) counts as public: no class
  that needs nothing is ever granted to it.

The PIN or password is kept only as a salted scrypt hash, the sessions only as SHA-256 hashes of their tokens, in
remote-access.json beside the run configs (one file for every model: a switch or a new setup keeps it), never in the
page's answers.  Sign-ins are limited per client address (an IPv6 /64 as one) and overall: 5 failures lock that address
for 30 s, each further one doubles it (up to an hour); 20 failures in all lock every sign-in the same way.  The attempt is
counted before the hash is checked, so parallel guesses cannot slip past the count.

The addresses a phone can use: this PC's LAN IPv4 addresses on its real interfaces (psutil names them; virtual ones -
WSL, Hyper-V, Docker, VirtualBox, VMware - are left out) and its Tailscale address and name (`tailscale status --json`,
and `tailscale serve status --json` for an HTTPS address that already proxies to this port)."""
from __future__ import annotations

import hashlib
import hmac
import ipaddress
import json
import os
import re
import secrets
import shutil
import socket
import subprocess
import threading
import time
from pathlib import Path

FILE = "remote-access.json"
MODES = ("none", "pin", "password", "apikey")
COOKIE = "mantissa_session"
SESSION_S = 180 * 86400                 # a phone stays signed in half a year, or until the PIN/password changes
FAILS_FREE, FAILS_ALL = 5, 20           # failures before a lock: per address, overall
LOCK_S, LOCK_MAX_S, FORGET_S = 30, 3600, 86400

TAILNET = (ipaddress.ip_network("100.64.0.0/10"), ipaddress.ip_network("fd7a:115c:a1e0::/48"))
HOME = tuple(ipaddress.ip_network(n) for n in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "169.254.0.0/16",
                                                "fe80::/10", "fc00::/7"))
# headers a proxy adds: their presence on a loopback connection means the client is somewhere else
FORWARD = ("forwarded", "x-forwarded-for", "x-real-ip", "via", "cf-connecting-ip", "true-client-ip", "x-client-ip")
LOCAL_SUFFIXES = (".localhost", ".local", ".lan", ".home", ".home.arpa", ".internal", ".localdomain", ".ts.net")


# ------------------------------------------------------------------ where a request comes from
def parse_ip(s):
    """An address from a socket or a header ("::ffff:1.2.3.4", "[::1]", "fe80::1%eth0") or None."""
    try:
        a = ipaddress.ip_address(str(s or "").strip().strip("[]").split("%")[0])
    except ValueError:
        return None
    return a.ipv4_mapped if a.version == 6 and a.ipv4_mapped else a


def ip_class(ip) -> str:
    a = parse_ip(ip) if not isinstance(ip, (ipaddress.IPv4Address, ipaddress.IPv6Address)) else ip
    if a is None:
        return "public"
    if a.is_loopback:
        return "loopback"
    if any(a in n for n in TAILNET if n.version == a.version):    # (before HOME: fd7a:: is inside fc00::/7)
        return "tailscale"
    if any(a in n for n in HOME if n.version == a.version):
        return "home"
    return "public"


def proxied(headers) -> bool:
    return any(k.lower() in FORWARD or k.lower().startswith(("x-forwarded-", "tailscale-")) for k in headers.keys())


def _last(value: str) -> str:
    return value.split(",")[-1].strip() if value else ""


def forwarded_ip(headers):
    """The client a proxy on this PC names: the LAST X-Forwarded-For entry (the one the proxy appended - earlier ones are
    whatever the client sent), else the last Forwarded for=, else X-Real-IP."""
    xff = ", ".join(headers.get_all("X-Forwarded-For") or []) if hasattr(headers, "get_all") else headers.get("X-Forwarded-For", "")
    if xff:
        return parse_ip(_last(xff))
    fwd = headers.get("Forwarded", "")
    if fwd:
        m = re.findall(r'for\s*=\s*"?\[?([^\]";,]+)', _last(fwd), re.I)
        if m:
            ip = m[-1]
            return parse_ip(ip.rsplit(":", 1)[0] if ip.count(":") == 1 else ip)   # (1.2.3.4:5678)
    return parse_ip(headers.get("X-Real-IP", ""))


def forwarded_https(headers) -> bool:
    proto = _last(headers.get("X-Forwarded-Proto", "")).lower()
    return proto == "https" or bool(re.search(r"proto\s*=\s*\"?https", _last(headers.get("Forwarded", "")), re.I))


def plain_host(host: str) -> bool:
    """A Host header DNS rebinding cannot produce: an address, localhost, a single label or a local suffix."""
    h = (host or "").strip()
    if h.startswith("["):
        h = h[1:h.find("]")] if "]" in h else h[1:]
    elif h.count(":") == 1:
        h = h.split(":")[0]
    if not h:
        return False
    if parse_ip(h) is not None:
        return True
    h = h.lower().rstrip(".")
    return h == "localhost" or "." not in h or h.endswith(LOCAL_SUFFIXES) or h == socket.gethostname().lower()


class Client:
    """A request's origin: its class, the address it is counted by, whether a proxy on this PC brought it, over https."""
    __slots__ = ("cls", "ip", "proxied", "https")

    def __init__(self, cls, ip, via_proxy=False, https=False):
        self.cls, self.ip, self.proxied, self.https = cls, ip, via_proxy, https

    @property
    def key(self) -> str:
        """What the sign-in lockout counts by: the address, an IPv6 client's whole /64 (it has billions to rotate)."""
        a = parse_ip(self.ip)
        if a is None:
            return str(self.ip or "?")
        return str(ipaddress.ip_network(f"{a}/64", strict=False)) if a.version == 6 else str(a)


def client(peer: str, headers) -> Client:
    ip = parse_ip(peer)
    if ip is not None and ip.is_loopback and proxied(headers):
        ip, via = forwarded_ip(headers), True
        cls = ip_class(ip) if ip is not None else "public"
        if cls == "loopback":           # (a proxy says "this PC" - who is behind it cannot be told: no free pass)
            cls = "public"
    else:
        via, cls = False, ip_class(ip)
    if not plain_host(headers.get("Host", "")):
        cls = "public"
    return Client(cls, str(ip) if ip is not None else str(peer or ""), via, via and forwarded_https(headers))


def mode_allowed(mode: str, cls: str) -> bool:
    """Whether a remote client of this class may sign in (or, for none, come in) under this mode."""
    if mode in ("none", "pin"):
        return cls in ("home", "tailscale")
    return mode in ("password", "apikey")


# ------------------------------------------------------------------ the secret
def hash_secret(secret: str) -> dict:
    salt = secrets.token_bytes(16)
    try:
        h = hashlib.scrypt(secret.encode(), salt=salt, n=2 ** 14, r=8, p=1, dklen=32)
        return {"kdf": "scrypt", "n": 2 ** 14, "r": 8, "p": 1, "salt": salt.hex(), "hash": h.hex()}
    except (AttributeError, ValueError):           # (a Python built without OpenSSL's scrypt)
        h = hashlib.pbkdf2_hmac("sha256", secret.encode(), salt, 600_000)
        return {"kdf": "pbkdf2_sha256", "iter": 600_000, "salt": salt.hex(), "hash": h.hex()}


def verify_secret(secret: str, rec) -> bool:
    if not isinstance(rec, dict) or not isinstance(secret, str):
        return False
    try:
        salt = bytes.fromhex(rec["salt"])
        if rec.get("kdf") == "scrypt":
            h = hashlib.scrypt(secret.encode(), salt=salt, n=int(rec["n"]), r=int(rec["r"]), p=int(rec["p"]), dklen=32)
        elif rec.get("kdf") == "pbkdf2_sha256":
            h = hashlib.pbkdf2_hmac("sha256", secret.encode(), salt, int(rec["iter"]))
        else:
            return False
    except (KeyError, ValueError, TypeError):
        return False
    return hmac.compare_digest(h.hex(), str(rec.get("hash", "")))


def check_secret(mode: str, secret) -> str:
    """The new PIN or password checked: its text, or ValueError saying what is wrong."""
    if not isinstance(secret, str):
        raise ValueError("send the new PIN or password as text")
    if mode == "pin" and not re.fullmatch(r"\d{4,8}", secret):
        raise ValueError("a PIN is 4 to 8 digits")
    if mode == "password" and not 8 <= len(secret) <= 200:
        raise ValueError("a password needs at least 8 characters")
    return secret


def new_api_key() -> str:
    return "mt-" + secrets.token_urlsafe(24)


def _token_id(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


# ------------------------------------------------------------------ the store
class Access:
    """remote-access.json: the mode, the secret's hash, the listen choice, a generated API key, the sessions' hashes.
    path None (a server without a run config): kept in memory until the stop."""

    def __init__(self, path=None, clock=time.time):
        self.path, self.clock, self.lock = (Path(path) if path else None), clock, threading.Lock()
        self.fails: dict[str, list] = {}              # key -> [failures, locked until, last failure]
        self.data: dict = {}
        if self.path is not None and self.path.is_file():
            try:
                d = json.loads(self.path.read_text(encoding="utf-8"))
                self.data = d if isinstance(d, dict) else {}
            except (OSError, ValueError) as e:
                print(f"[mantissa] {self.path.name} could not be read ({e}): every device but this PC is refused until "
                      "Settings > Use on your phone sets the access again", flush=True)
                self.data = {"mode": "apikey", "unreadable": True}    # (no key: nobody signs in - not "open")
        self._expire()

    def _save(self):
        if self.path is None:
            return
        tmp = self.path.with_name(self.path.name + ".tmp")
        tmp.write_text(json.dumps(self.data, indent=1), encoding="utf-8")
        try:
            os.chmod(tmp, 0o600)                      # (its hashes are nobody else's business on a shared Linux box)
        except OSError:
            pass
        os.replace(tmp, self.path)

    # the choices
    def mode(self, api_key="") -> str:
        """The mode chosen; before any choice: the API key when the server has one (what remote clients needed before
        this page existed), else none."""
        m = self.data.get("mode")
        return m if m in MODES else ("apikey" if api_key else "none")

    def chosen(self) -> bool:
        return self.data.get("mode") in MODES

    def listen(self):
        """True / False when the page chose to listen on every interface or on this PC only; None: never chosen."""
        v = self.data.get("listen")
        return {"all": True, "local": False}.get(v)

    def set_listen(self, on: bool):
        with self.lock:
            self.data["listen"] = "all" if on else "local"
            self._save()

    def api_key(self) -> str:
        return str(self.data.get("api_key") or "")

    def set_api_key(self, key: str):
        with self.lock:
            self.data["api_key"] = key
            self._save()

    def has_secret(self, mode: str) -> bool:
        return isinstance(self.data.get("secret"), dict) and self.data["secret"].get("for") == mode

    def set_mode(self, mode: str, secret=None, keep=None):
        """A new mode (and PIN or password for it): every session ends - except `keep`, the token of the page that made
        the change - so a phone signed in with the old secret must sign in again."""
        if mode not in MODES:
            raise ValueError("the mode is one of " + ", ".join(MODES))
        rec = None
        if mode in ("pin", "password"):
            if secret is None and self.has_secret(mode):
                rec = self.data["secret"]             # (the same mode again without a new secret: kept)
            else:
                rec = dict(hash_secret(check_secret(mode, secret)), **{"for": mode})
        with self.lock:
            same = rec is not None and rec is self.data.get("secret") and self.data.get("mode") == mode
            self.data["mode"] = mode
            self.data.pop("unreadable", None)
            if rec is None:
                self.data.pop("secret", None)
            else:
                self.data["secret"] = rec
            if not same:
                self._drop(keep)
            self._save()

    # sessions
    def _expire(self):
        now = self.clock()
        s = self.data.get("sessions")
        if not isinstance(s, dict):
            self.data["sessions"] = {}
            return
        for k in [k for k, v in s.items() if not isinstance(v, dict) or now - float(v.get("since", 0)) > SESSION_S]:
            del s[k]

    def new_session(self, device: str = "") -> str:
        token = secrets.token_urlsafe(32)
        with self.lock:
            self._expire()
            self.data["sessions"][_token_id(token)] = {"since": round(self.clock()), "device": device[:60]}
            self._save()
        return token

    def session_ok(self, token) -> bool:
        if not token or not isinstance(token, str) or len(token) > 200:
            return False
        rec = self.data.get("sessions", {}).get(_token_id(token))
        return isinstance(rec, dict) and self.clock() - float(rec.get("since", 0)) <= SESSION_S

    def end_session(self, token):
        with self.lock:
            if self.data.get("sessions", {}).pop(_token_id(token or ""), None) is not None:
                self._save()

    def _drop(self, keep=None):
        ks = _token_id(keep) if keep else None
        self.data["sessions"] = {k: v for k, v in (self.data.get("sessions") or {}).items() if k == ks}

    def drop_sessions(self, keep=None) -> int:
        """Every session but `keep`'s ends ("Sign out other devices"): how many ended."""
        with self.lock:
            n = len(self.data.get("sessions") or {})
            self._drop(keep)
            self._save()
            return n - len(self.data["sessions"])

    def sessions(self) -> int:
        self._expire()
        return len(self.data.get("sessions") or {})

    # sign-in attempts
    def wait_s(self, key: str) -> float:
        now = self.clock()
        return max(0.0, max((self.fails.get(k, [0, 0, 0])[1] for k in (key, "*")), default=0) - now)

    def _count(self, key: str, free: int):
        now = self.clock()
        f = self.fails.get(key)
        if f is None or now - f[2] > FORGET_S:
            f = self.fails[key] = [0, 0.0, now]
        f[0] += 1
        f[2] = now
        if f[0] >= free:
            f[1] = now + min(LOCK_S * 2 ** (f[0] - free), LOCK_MAX_S)

    def login(self, key: str, secret, api_keys=()) -> tuple[str, float]:
        """("ok", 0), ("wrong", tries left before a pause), ("locked", seconds to wait) or ("refused", 0): this mode has
        nothing to sign in with."""
        with self.lock:
            wait = self.wait_s(key)
            if wait > 0:
                return "locked", wait
            self._count(key, FAILS_FREE)              # (counted first: parallel guesses each count)
            self._count("*", FAILS_ALL)
            rec, mode = self.data.get("secret"), self.mode("x" if api_keys else "")
        if not isinstance(secret, str) or not secret or len(secret) > 512:
            ok = False
        elif mode == "apikey":
            ok = any(hmac.compare_digest(secret.encode(), k.encode()) for k in api_keys)
        elif mode in ("pin", "password"):
            ok = isinstance(rec, dict) and rec.get("for") == mode and verify_secret(secret, rec)
        else:
            return "refused", 0
        with self.lock:
            if ok:
                self.fails.pop(key, None)
                g = self.fails.get("*")
                if g:
                    g[0] = max(0, g[0] - 1)
                return "ok", 0
            wait = self.wait_s(key)
            return ("locked", wait) if wait > 0 else ("wrong", max(0, FAILS_FREE - self.fails[key][0]))


# ------------------------------------------------------------------ the addresses a phone can use
VIRTUAL = re.compile(r"vethernet|wsl|hyper-v|virtualbox|vbox|vmware|vmnet|docker|^br-|^veth|virbr|^lxc|^lxd|podman|"
                     r"^cni|flannel|^tun|^tap|^utun|tailscale|zerotier|^zt|loopback|^lo\d*$|bluetooth|^awdl|^llw|^anpi|"
                     r"^bridge|^gif|^stf|^ap\d", re.I)


def lan_addresses() -> list[dict]:
    """This PC's IPv4 addresses on its real networks, the default route's first: [{"ip", "name"}] (name: the interface's,
    when psutil can tell; without psutil every address the host name resolves to, which may include a virtual one)."""
    first = None
    try:                                                # the address of the default route; sends nothing (UDP)
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.255.255.255", 1))
            first = s.getsockname()[0]
    except OSError:
        pass
    ok = lambda ip: ip_class(ip) == "home" and not ip.startswith("169.254.")   # noqa: E731
    out = []
    try:
        import psutil
        up = {k: v.isup for k, v in psutil.net_if_stats().items()}
        for name, addrs in psutil.net_if_addrs().items():
            if not up.get(name, True) or VIRTUAL.search(name):
                continue
            out += [{"ip": a.address, "name": name} for a in addrs if a.family == socket.AF_INET and ok(a.address)]
    except Exception:  # noqa: BLE001 - psutil is optional: the host name's addresses then
        try:
            ips = {i[4][0] for i in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET)}
        except OSError:
            ips = set()
        out = [{"ip": ip, "name": None} for ip in sorted(ips | ({first} if first else set())) if ok(ip)]
    seen, res = set(), []
    for a in sorted(out, key=lambda a: a["ip"] != first):
        if a["ip"] not in seen:
            seen.add(a["ip"])
            res.append(a)
    return res


def tailscale_exe():
    exe = shutil.which("tailscale")
    if exe:
        return exe
    for p in (Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "Tailscale" / "tailscale.exe",
              Path("/Applications/Tailscale.app/Contents/MacOS/Tailscale")):
        if p.is_file():
            return str(p)
    return None


def _ts_json(exe, *args):
    try:
        r = subprocess.run([exe, *args, "--json"], capture_output=True, timeout=3, text=True, encoding="utf-8",
                           errors="replace", creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        return json.loads(r.stdout) if r.returncode == 0 and r.stdout.strip() else None
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def _iface_tailnet_ip():
    try:
        import psutil
        for addrs in psutil.net_if_addrs().values():
            for a in addrs:
                if a.family == socket.AF_INET and ip_class(a.address) == "tailscale":
                    return a.address
    except Exception:  # noqa: BLE001 - psutil is optional
        pass
    return None


def serve_url(st, port: int):
    """`tailscale serve status --json`: the https address that proxies to this port, and whether Funnel opens it to the
    whole internet."""
    for hostport, web in ((st or {}).get("Web") or {}).items():
        for target in ((web or {}).get("Handlers") or {}).values():
            proxy = str((target or {}).get("Proxy") or "")
            m = re.match(r"^(?:https?://)?(?:127\.0\.0\.1|localhost|\[::1\])?:?(\d+)/?$", proxy)
            if m and int(m.group(1)) == port:
                host = hostport[:-4] if hostport.endswith(":443") else hostport
                return {"url": f"https://{host}/", "funnel": bool(((st or {}).get("AllowFunnel") or {}).get(hostport))}
    return None


_ts_cache = {"at": 0.0, "port": None, "info": None}


def tailscale_info(port: int, max_age: float = 10.0) -> dict:
    """{"installed", "running", "ip", "name" (MagicDNS, without the final dot), "serve": {"url", "funnel"} or None}."""
    now = time.monotonic()
    if _ts_cache["info"] is not None and _ts_cache["port"] == port and now - _ts_cache["at"] < max_age:
        return _ts_cache["info"]
    exe = tailscale_exe()
    info = {"installed": bool(exe), "running": False, "ip": None, "name": None, "serve": None}
    st = _ts_json(exe, "status") if exe else None
    if st:
        me = st.get("Self") or {}
        info["running"] = st.get("BackendState") == "Running"
        info["ip"] = next((ip for ip in me.get("TailscaleIPs") or [] if ":" not in ip), None)
        info["name"] = (me.get("DNSName") or "").rstrip(".") or None
        if info["running"]:
            info["serve"] = serve_url(_ts_json(exe, "serve", "status"), port)
    if not info["ip"]:
        info["ip"] = _iface_tailnet_ip()
        info["running"] = info["running"] or bool(info["ip"])
    _ts_cache.update(at=now, port=port, info=info)
    return info


def device_name(ua: str) -> str:
    """A signed-in device as its owner would name it, from its User-Agent (only shown as a count for now)."""
    for k, v in (("iPhone", "iPhone"), ("iPad", "iPad"), ("Android", "Android"), ("Windows", "Windows"),
                 ("Mac OS X", "Mac"), ("CrOS", "Chromebook"), ("Linux", "Linux")):
        if k in (ua or ""):
            return v
    return "a browser"
