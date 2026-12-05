// serve/web/lib.js - small helpers every part of the page uses: formatting, this browser's storage (localStorage for
// settings, IndexedDB for the chats), the server's address and key, the clipboard and file downloads.

export const SPRITE = "web/sprite.svg";

export const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
export const fmt = (n, d = 0) => (n == null || Number.isNaN(n) ? "–"
  : Number(n).toLocaleString(undefined, {maximumFractionDigits: d, minimumFractionDigits: d}));
export const kfmt = (n) => (n == null ? "–" : n >= 1000 ? `${fmt(n / 1000, n >= 10000 ? 0 : 1)}k` : fmt(n));
// a context size: 32768 -> "32K", 1048576 -> "1M" (powers of two), else like kfmt
export const ctxfmt = (n) => (n && n % 1048576 === 0 ? `${fmt(n / 1048576)}M` : n && n % 1024 === 0 ? `${fmt(n / 1024)}K` : kfmt(n));
// a token count as the context meter shows it (128K = 131,072)
export const tokfmt = (n) => (n == null ? "–" : n < 1000 ? fmt(n) : `${fmt(n / 1024, n < 10240 ? 1 : 0)}K`);
export const GIB = 1073741824;
export const gb = (b, d = 1) => (b == null ? "–" : fmt(b / GIB, d));   // memory: binary GB, as Windows shows it
export const uid = () => Date.now().toString(36) + Math.random().toString(36).slice(2, 8);
// an age in seconds as people say it: "12 s", "4 min", "1 h 25 min"
export function ago(s) {
  if (s < 90) return `${fmt(s)} s`;
  if (s < 5400) return `${fmt(Math.round(s / 60))} min`;
  return `${fmt(Math.floor(s / 3600))} h ${fmt(Math.round((s % 3600) / 60))} min`;
}
export const timeStr = (t) => new Date(t).toLocaleTimeString([], {hour: "2-digit", minute: "2-digit"});
export const rate = (mb) => (mb == null ? "–" : mb >= 1000 ? `${fmt(mb / 1024, 1)} GB/s` : `${fmt(mb, mb < 10 ? 1 : 0)} MB/s`);

// settings in localStorage ("mantissa.<key>", JSON); the names from before the rename to Mantissa ("maya.<key>",
// "strata.<key>") are still read
export const OLD_PREFIXES = ["maya.", "strata."];
export const store = {
  get(k, d) {
    try {
      let v = localStorage.getItem("mantissa." + k);
      for (const p of OLD_PREFIXES) if (v === null) v = localStorage.getItem(p + k);
      return v === null ? d : JSON.parse(v);
    } catch (e) { return d; }
  },
  set(k, v) { try { localStorage.setItem("mantissa." + k, JSON.stringify(v)); } catch (e) { /* private mode: in memory only */ } },
};

// the chats' store (IndexedDB: no 5 MB cap, pictures and attached files kept, so a reopened chat sends exactly what it
// sent before)
// (a browser that kept its chats before the rename has them in the "maya" store: copied over the first time, the old
// store left as it is)
const OLD_DB = "maya";
function oldChats() {
  return new Promise((ok) => {
    try {
      const r = indexedDB.open(OLD_DB, 1);
      r.onupgradeneeded = (e) => e.target.transaction.abort();   // (no old store: none is made)
      r.onerror = () => ok([]);
      r.onsuccess = () => {
        const d = r.result;
        try {
          const req = d.transaction("chats", "readonly").objectStore("chats").getAll();
          req.onsuccess = () => { d.close(); ok(req.result || []); };
          req.onerror = () => { d.close(); ok([]); };
        } catch (e) { d.close(); ok([]); }
      };
    } catch (e) { ok([]); }
  });
}
export const db = (() => {
  let opening = null;
  const open = () => opening || (opening = new Promise((ok, bad) => {
    try {
      let fresh = false;
      const r = indexedDB.open("mantissa", 1);
      r.onupgradeneeded = () => { fresh = true; r.result.createObjectStore("chats", {keyPath: "id"}); };
      r.onsuccess = () => {
        const d = r.result;
        if (!fresh) return ok(d);
        oldChats().then((old) => {
          if (!old.length) return ok(d);
          const t = d.transaction("chats", "readwrite");
          for (const c of old) t.objectStore("chats").put(c);
          t.oncomplete = t.onerror = t.onabort = () => ok(d);
        });
      };
      r.onerror = () => bad(r.error);
    } catch (e) { bad(e); }
  }));
  const run = async (mode, fn) => {
    const d = await open();
    return new Promise((ok, bad) => {
      const t = d.transaction("chats", mode);
      const req = fn(t.objectStore("chats"));
      t.oncomplete = () => ok(req ? req.result : undefined);
      t.onerror = () => bad(t.error);
      t.onabort = () => bad(t.error);
    });
  };
  return {
    all: () => run("readonly", (s) => s.getAll()),
    put: (c) => run("readwrite", (s) => s.put(c)),
    del: (id) => run("readwrite", (s) => s.delete(id)),
    clear: () => run("readwrite", (s) => s.clear()),
  };
})();

// the server: relative addresses (the page also works behind a proxy under a path), and the API key when it has one
export function headers(json = false) {
  const h = {};
  const key = store.get("apikey", "");
  if (key) h.Authorization = "Bearer " + key;
  if (json) h["Content-Type"] = "application/json";
  return h;
}
// another device whose sign-in ended (Settings > Use on your phone: signed out from elsewhere, the PIN changed): the
// server's 401 says sign_in, and the page goes back to the sign-in page (an API-key 401 on this PC says nothing of it)
export async function signInAgain(r) {
  if (r.status !== 401) return false;
  try { if ((await r.clone().json()).sign_in) { location.reload(); return true; } } catch (e) { /* not the gate's */ }
  return false;
}
// a JSON request; an error carries the server's own message
export async function api(path, {method = "GET", body, signal} = {}) {
  const r = await fetch(path, {method, headers: headers(body !== undefined), signal,
                               body: body === undefined ? undefined : JSON.stringify(body)});
  if (!r.ok) {
    await signInAgain(r);
    let msg = `HTTP ${r.status}`;
    try { const e = (await r.json()).error; msg = (e && e.message) || (typeof e === "string" && e) || msg; } catch (e) { /* not json */ }
    if (r.status === 401) msg = "This server needs its API key: add it in Settings › Connect your tools.";
    const err = new Error(msg);
    err.status = r.status;
    throw err;
  }
  return r.json();
}

export async function writeClipboard(text) {
  try {
    await navigator.clipboard.writeText(text);
  } catch (e) {                                   // http on another host: no async clipboard
    const ta = document.createElement("textarea");
    ta.value = text; document.body.appendChild(ta); ta.select(); document.execCommand("copy"); ta.remove();
  }
}

export function download(name, text, type = "text/plain") {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([text], {type}));
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 5000);
}

// a chat's age in the sidebar's groups
export function dayGroup(t, now = new Date()) {
  const d = new Date(t);
  const start = new Date(now.getFullYear(), now.getMonth(), now.getDate()).getTime();
  if (t >= start) return "Today";
  if (t >= start - 86400000) return "Yesterday";
  if (t >= start - 7 * 86400000) return "Previous 7 days";
  if (t >= start - 30 * 86400000) return "Previous 30 days";
  return d.getFullYear() === now.getFullYear() ? d.toLocaleDateString([], {month: "long"})
                                               : d.toLocaleDateString([], {month: "long", year: "numeric"});
}
export function relTime(t) {
  const d = new Date(t), now = new Date();
  if (d.toDateString() === now.toDateString()) return timeStr(t);
  const y = new Date(now); y.setDate(now.getDate() - 1);
  if (d.toDateString() === y.toDateString()) return "Yesterday";
  return d.toLocaleDateString([], {month: "short", day: "numeric"});
}

// the model family's logo (web/logo-*.svg: lobe-icons' marks, MIT) and its name as people write it:
// "qwen4-35b-a3b" -> "Qwen4 35B A3B", "inkling-2" -> "Inkling 2"
const MODEL_LOGOS = [[/qwen/i, "qwen"]];
export function modelLogo(name) {
  const m = MODEL_LOGOS.find(([re]) => re.test(name || ""));
  return m ? {src: `web/logo-${m[1]}.svg`, mono: !!m[2]} : null;
}
const NAME_WORDS = {qwen: "Qwen"};
// (callers may pass a second "short" flag: the same name for these models)
export function modelName(id) {
  return String(id || "").split(/[-_\s]+/).filter(Boolean).map((w) => {
    const lw = w.toLowerCase(), m = lw.match(/^([a-z]+)(\d.*)$/);
    if (NAME_WORDS[lw]) return NAME_WORDS[lw];
    if (m && NAME_WORDS[m[1]]) return NAME_WORDS[m[1]] + m[2];   // (a brand with its version: qwen4)
    if (/^[a-z0-9]*\d[a-z]$|^[a-z]\d/.test(lw)) return lw.toUpperCase();   // (a size or a version: 35b, a3b, v4.1)
    return lw.charAt(0).toUpperCase() + lw.slice(1);
  }).join(" ");
}

// the platform's modifier key, as the shortcuts are shown
export const MOD = /Mac|iPhone|iPad/.test(navigator.platform || navigator.userAgent) ? "⌘" : "Ctrl";
// this page opened on another device (a phone at home or over Tailscale): the model runs on the PC that serves it, so the
// page never says "this machine" there - here("this PC", "your PC") picks the words for where the page is open
export const remote = typeof location !== "undefined"     // (none in node, where the tests read this file)
  && !/^(localhost|127(\.\d{1,3}){3}|\[?::1\]?)$/i.test(location.hostname);
export const here = (local, away) => (remote ? away : local);
export const isPhone = () => matchMedia("(max-width: 767px)").matches;
export const coarse = () => matchMedia("(pointer: coarse)").matches;
