// serve/web/state.js - the page's one state object, how the view learns that it changed, and the small things every part
// uses: toasts, dialogs (confirmations, a text to type, the HTML preview), the theme and the chat settings.
import {useEffect, useState} from "./preact.js";
import {OLD_PREFIXES, store, writeClipboard} from "./lib.js";

export const S = {
  // what the server says
  health: {model: "mantissa", images: false, max_context: 0, version: null, api_key: false, mcp_tools: false},
  metrics: null,            // GET /metrics, every second
  conn: "connecting",       // "ok", "connecting", "down" (three failed polls), "key" (an API key is needed)
  mcp: {servers: [], tools: 0},
  ctxInfo: null,            // GET /api/context
  portInfo: null,           // GET /api/port
  thinkBudget: null,        // GET /api/thinking-budget: {budget, supported, saved}
  update: null,             // GET /api/update
  updateWatch: null,        // {to, down}: an update in progress
  reload: null,             // {to}: a context reload in progress (the composer waits)
  shared: {on: false, now: null},   // GET /settings: these settings as every API client's defaults

  // the view
  view: "chat",             // "chat", "monitor" or "models"
  sideOpen: store.get("side-open", true),   // the sidebar on a wide screen
  drawer: false,            // the chats drawer on a phone
  savedSheet: false,        // the phone's Saved sheet (what the API would have charged)
  settings: null,           // the Settings dialog's open section, or null
  search: false,            // the search dialog
  dialog: null,             // a confirmation or a question
  toasts: [],

  // the chats (chats.js)
  chats: [], current: null, folders: store.get("folders", []), folderOpen: store.get("folders-open", {}),
  busy: null, editIndex: null, attachments: [], draft: "", hint: "",
  ctx: {tokens: null, approx: false, why: ""},
};

// ------------------------------------------------------------------ change -> one repaint (batched)
const subs = new Set();
let queued = false;
export function emit() {
  if (queued) return;
  queued = true;
  queueMicrotask(() => { queued = false; for (const f of subs) f(); });
}
export function useStore() {
  const [, force] = useState(0);
  useEffect(() => {
    const f = () => force((n) => n + 1);
    subs.add(f);
    return () => subs.delete(f);
  }, []);
  return S;
}
export const set = (patch) => { Object.assign(S, patch); emit(); };

// ------------------------------------------------------------------ toasts
let toastId = 0;
export function toast(kind, title, text = "", ms = 3500, action = null) {
  const t = {id: ++toastId, kind, title, text, action};
  S.toasts = [...S.toasts, t].slice(-4);
  emit();
  if (ms > 0) setTimeout(() => dismissToast(t.id), ms);   // (0: until it is closed)
  return t.id;
}
export function dismissToast(id) { S.toasts = S.toasts.filter((t) => t.id !== id); emit(); }
// a toast still shown, changed (a download's progress)
export function changeToast(id, fields) { S.toasts = S.toasts.map((t) => (t.id === id ? {...t, ...fields} : t)); emit(); }
export async function copyText(text, quiet = false) {
  await writeClipboard(text);
  if (!quiet) toast("success", "Copied to clipboard", "", 1800);
}

// ------------------------------------------------------------------ dialogs
// {title, body (HTML text or a node), actions: [{label, primary, danger, run}], wide, onClose}
let dialogReturn = null;
export function openDialog(d) {
  dialogReturn = document.activeElement;
  S.dialog = d;
  emit();
}
export function closeDialog(byAction = false) {
  const d = S.dialog;
  if (!d) return;
  S.dialog = null;
  emit();
  if (d.onClose && !byAction) d.onClose();
  setTimeout(() => {   // the keyboard goes back where it was, else into the dialog still open (Settings)
    if (dialogReturn && dialogReturn.focus && document.contains(dialogReturn)) dialogReturn.focus();
    else { const b = document.querySelector('.dialog [aria-current="page"]'); if (b) b.focus(); }
  }, 0);
}
export function confirmDialog(title, body, okLabel, danger = false) {
  return new Promise((ok) => {
    let answered = false;
    openDialog({title, body, onClose: () => { if (!answered) ok(false); },
                actions: [{label: "Cancel", run: () => { answered = true; ok(false); }},
                          {label: okLabel, primary: !danger, danger, run: () => { answered = true; ok(true); }}]});
  });
}
// a text to type: resolves with it, or null
export function promptDialog({title, label = "", value = "", placeholder = "", okLabel = "Save", multiline = false, note = ""}) {
  return new Promise((ok) => {
    let answered = false;
    openDialog({title, prompt: {label, value, placeholder, multiline, note}, onClose: () => { if (!answered) ok(null); },
                actions: [{label: "Cancel", run: () => { answered = true; ok(null); }},
                          {label: okLabel, primary: true, run: (v) => { answered = true; ok(v); }}]});
  });
}

// ------------------------------------------------------------------ the theme: dark, light, or the system's
// (saved as "mantissa.theme"; the old dashboard's "maya.ui-theme" is not read - dark is the default for everyone)
export function themeChoice() {
  try { return localStorage.getItem("mantissa.theme") || localStorage.getItem("maya.theme") || "dark"; } catch (e) { return "dark"; }
}
export function applyTheme() {
  const c = themeChoice();
  const t = c === "system" ? (matchMedia("(prefers-color-scheme: light)").matches ? "light" : "dark") : c;
  document.documentElement.dataset.theme = t;
  const meta = document.querySelector('meta[name="theme-color"]');
  if (meta) meta.content = t === "dark" ? "#19191d" : "#ffffff";
}
export function setTheme(c) {
  try { localStorage.setItem("mantissa.theme", c); localStorage.removeItem("maya.theme"); localStorage.removeItem("maya.ui-theme"); } catch (e) { /* ignore */ }
  applyTheme();
  emit();
}
matchMedia("(prefers-color-scheme: light)").addEventListener("change", () => { if (themeChoice() === "system") applyTheme(); });
// the colours, in either theme: "default" (neutral greys, violet the accent) or "violet" (violet-tinted surfaces and a soft
// glow, the earlier dashboard's look) - saved as "mantissa.scheme" in this browser; <html data-scheme="violet"> (tokens.css)
export function schemeChoice() {
  try { return (localStorage.getItem("mantissa.scheme") || localStorage.getItem("maya.scheme")) === "violet" ? "violet" : "default"; }
  catch (e) { return "default"; }
}
export function applyScheme() {
  if (schemeChoice() === "violet") document.documentElement.dataset.scheme = "violet";
  else delete document.documentElement.dataset.scheme;
}
export function setScheme(c) {
  try { localStorage.removeItem("maya.scheme"); if (c === "violet") localStorage.setItem("mantissa.scheme", c); else localStorage.removeItem("mantissa.scheme"); } catch (e) { /* ignore */ }
  applyScheme();
  emit();
}

// ------------------------------------------------------------------ the chat settings (each model keeps its own)
// thinking: each model's own levels (the run config's level wins: loadHealth)
// (the penalties: blank, none sent - no model has any as a standard; its user may set them)
export const DEFAULTS = {thinking: "high", temperature: 0.6, top_p: 0.95, top_k: 20, min_p: 0, max: "", seed: "", show: true,
                         mcp: true, system: "", sys_default: false,
                         repetition_penalty: "", frequency_penalty: "", presence_penalty: ""};
export const PENALTIES = ["repetition_penalty", "frequency_penalty", "presence_penalty"];
// Qwen4-35B-A3B (Qwen4's template): Off and its own three, low / high (its default) / xhigh - the server writes them so
// Inkling 2 (its template's effort, 0 to 1): Off, Low 0.2, Medium 0.7, High 0.9 (its default), XHigh 0.99
const THINK_LEVELS = {qwen4: ["none", "low", "high", "xhigh"], inkling: ["none", "low", "medium", "high", "xhigh"]};
const THINK_DEFAULT = {qwen4: "high", inkling: "high"};
const LEVEL = {none: ["Off", "Answers right away"], low: ["Low", "A short think"], medium: ["Medium", "A moderate think"],
               high: ["High", "Thinks it through"], xhigh: ["XHigh", "Thinks hard"]};
export const THINK_TITLES = {
  qwen4: {none: "No thinking: it answers right away (Qwen4's effort off)", low: "Reasoning effort low: a short think",
          high: "Reasoning effort high (its default): thinks it through",
          xhigh: "Reasoning effort xhigh: checks its assumptions and alternatives - the most thorough"},
  inkling: {none: "No thinking: it answers right away (effort 0)", low: "Effort 0.2: a short think",
            medium: "Effort 0.7: thinks it through", high: "Effort 0.9 (its default): thinks it through carefully",
            xhigh: "Effort 0.99: the most thorough, and the longest"},
};
// the running model's family, its thinking levels (THINKING, LEVELS: live bindings) and their titles
export const familyOf = (model = S.health.model) => (/inkling/i.test(model || "") ? "inkling" : "qwen4");
export let THINKING = THINK_LEVELS.qwen4;
export let LEVELS = [];
export function setFamily(model) {
  const f = familyOf(model);
  THINKING = THINK_LEVELS[f];
  LEVELS = THINKING.map((id) => ({id, name: LEVEL[id][0], desc: LEVEL[id][1]}));
  DEFAULTS.thinking = THINK_DEFAULT[f];
  return f;
}
setFamily("");
export const thinkTitles = () => THINK_TITLES[familyOf()];
// the thinking bar's pill (chat-view.js' ThinkingBar): over the chosen level's segment only, whatever the model's levels
// - `i` its place (the first when the level is not the model's), `at` / `width` in percent of the track
export function thinkPill(level) {
  const n = LEVELS.length, i = Math.max(0, LEVELS.findIndex((l) => l.id === level));
  return {i, n, at: (i * 100) / n, width: 100 / n};
}
export const PRESETS = {precise: {temperature: 0}, balanced: {temperature: 0.6, top_p: 0.95, top_k: 20, min_p: 0},
                        creative: {temperature: 1.0, top_p: 0.95, top_k: 0, min_p: 0.05}};
export const PRESET_NAMES = {precise: "Precise", balanced: "Balanced", creative: "Creative"};
export function presetOf(p) {
  const t = +p.temperature;
  for (const [k, v] of Object.entries(PRESETS)) {
    if (Object.entries(v).every(([kk, vv]) => (kk === "temperature" || t > 0) && Math.abs(+p[kk] - vv) < 1e-9)) return k;
  }
  return null;
}

// a level this model does not offer (a chat started on another model, or an older page's Max): the nearest it has -
// not the default whatever it was
const NEAREST = {xhigh: ["max", "high"], medium: ["high", "low"], max: ["xhigh", "high"], high: ["medium", "max"],
                 low: ["low"], none: ["none"]};
export function levelFor(level) {
  if (THINKING.includes(level)) return level;
  return (NEAREST[level] || []).find((l) => THINKING.includes(l)) || null;
}

// each model keeps its own (Inkling: "sampling", where every model's were kept before v1.2)
export const prefsKey = () => ({qwen4: "sampling_qwen4"}[familyOf()] || "sampling");
export let P = null;                     // the running model's chat settings: its defaults, then its user's own choices
// stored: only what the user chose (a preset, a slider, a level) - the model's own defaults fill the rest, so they apply
// until its user picks something.  Before (prefs_v 3) a change saved every value as it was then, the defaults too:
// those that equal this model's defaults are not a choice and follow the model from now on
const CHOSEN = ["thinking", "temperature", "top_p", "top_k", "min_p", ...PENALTIES];
export function loadPrefs(key = prefsKey()) {
  let own = store.get(key, {}) || {};
  if (own.prefs_v !== 3 && S.health && S.health.model) {   // (once, against this model's defaults - not the built-in)
    own = {...own, prefs_v: 3};
    for (const k of CHOSEN) if (k in own && String(own[k]) === String(DEFAULTS[k])) delete own[k];
    store.set(key, own);
  }
  const p = {...DEFAULTS, ...own};
  if (!THINKING.includes(p.thinking)) p.thinking = levelFor(p.thinking) || DEFAULTS.thinking;
  P = p;
  return p;
}
export function savePrefs(patch) {
  P = {...P, ...patch};
  const key = prefsKey();
  store.set(key, {...(store.get(key, {}) || {}), ...patch, prefs_v: 3});
  emit();
}
// the model running: its id and its files (the label: "Qwen4-35B-A3B · unsloth UD-Q4_K_S") - another one is a model switch
export const modelId = () => `${S.health.model || ""}|${S.health.model_label || ""}`;
// a model switch (the Models page's, or another model found when the page loads - a setup that changed it): the
// user's sampling choices and level do not carry over - each model starts at its own standard parameters (the owner,
// 2026-10-27); within one model they stay, across reloads.  True when it was a switch.
export function newModelCheck() {
  const id = modelId(), was = store.get("model", null);
  store.set("model", id);
  if (!S.health.model || was === null || was === id) return false;
  let keys = [];                                  // (every model's stored settings: "mantissa.sampling", "mantissa.sampling_<family>")
  try {
    for (const k of Object.keys(localStorage)) {
      const p = ["mantissa.", ...OLD_PREFIXES].find((x) => k.startsWith(x + "sampling"));
      if (p) keys.push(k.slice(p.length));
    }
  } catch (e) { /* none */ }
  for (const key of new Set([prefsKey(), ...keys])) {
    const own = {...(store.get(key, {}) || {})};
    for (const k of CHOSEN) delete own[k];
    store.set(key, own);
  }
  return true;
}

// back to the model's own for these settings (Settings' Reset): no longer the user's
export function resetPrefs(keys) {
  const key = prefsKey(), own = {...(store.get(key, {}) || {})};
  for (const k of keys) delete own[k];
  store.set(key, {...own, prefs_v: 3});
  P = {...P, ...Object.fromEntries(keys.map((k) => [k, DEFAULTS[k]]))};
  emit();
}
loadPrefs("sampling");
// the instructions new chats start with
export const defaultSystem = () => (P.sys_default ? P.system || "" : "");
