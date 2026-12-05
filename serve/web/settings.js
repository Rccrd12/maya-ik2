// serve/web/settings.js - the Settings dialog, its pages in five groups: General (Appearance; Chat defaults:
// the running model - its context size, also on the Models page's Engine settings, and the port - sampling, thinking,
// shared with other apps; Global instructions), Integrations (Connect your tools: the OpenAI and Anthropic base URLs, the
// model's name, the API key and the examples on one page, as in v1.1.52; MCP tools), Usage (the API prices the sidebar's
// Saved counts with), Privacy (Data) and About (updates).  A change applies at once; the two that restart the model (the
// context size, the port) ask first.  The look ("Strumento"): two rounded panels on the ground - the list of pages, each
// with its state on the right (the theme, Custom, the servers, the dollars saved, the version), and the open page, its
// title fixed above it; a value the user changed from the model's own carries a coral dot, the default and a way back.
// On a phone the dialog fills the screen and opens on the list of pages; a page has a way back to it.
import {html, useEffect, useRef, useState} from "./preact.js";
import {MOD, api, ctxfmt, fmt, gb, here, isPhone, modelName, store} from "./lib.js";
import {DEFAULTS, LEVELS, P, PENALTIES, PRESETS, S, confirmDialog, copyText, emit, presetOf, resetPrefs, savePrefs, setTheme,
        themeChoice, thinkTitles, toast} from "./state.js";
import {usd} from "./sidebar.js";
import {confirmContext, confirmPort, ctxEstimate, ctxHint, ctxStops, fetchReport, loadCtxInfo, loadMcp, loadPortInfo, loadShared,
        budgetError, loadThinkBudget, saveThinkBudget, loadTime, loadUpdate, saveShared, startUpdate, syncShared} from "./server.js";
import {chatInstructions, clearBrowser, estimateTokens, updateCtxMeter} from "./chats.js";
import {codeBlock, onCodeClick} from "./md.js";
import {openModelSheet} from "./models.js";
import {TurboButton} from "./turbo.js";
import {CtxSlider, Gauge, Icon, Kbd, ModelLogo, Switch, trapTab} from "./ui.js";

const GROUPS = [
  {label: "General", items: [{id: "general", label: "Appearance", icon: "settings"},
                             {id: "chat", label: "Chat defaults", icon: "gauge"},
                             {id: "instr", label: "Global instructions", icon: "edit"}]},
  {label: "Integrations", items: [{id: "connect", label: "Connect your tools", icon: "link"},
                                  {id: "tools", label: "MCP tools", icon: "tool"}]},
  {label: "Usage", items: [{id: "savings", label: "Usage and savings", icon: "dollar"}]},
  {label: "Privacy", items: [{id: "data", label: "Data and privacy", icon: "disk"}]},
  {label: "About", items: [{id: "about", label: "About and updates", icon: "info"}]},
];
const PAGES = Object.fromEntries(GROUPS.flatMap((g) => g.items).map((i) => [i.id, i]));
// other names a link or a hash may say: the Model page before the groups (its context size and port are on Chat
// defaults now), and the revamp's API pages (one page again: Connect your tools)
const OLD_IDS = {model: "chat", connection: "connect", openai: "connect", anthropic: "connect"};
// what the search box finds a page by, besides its name: the settings on it
const FIND = {
  general: "theme dark light system look colours show thinking keyboard shortcuts keys",
  chat: "model context size tokens port engine sampling presets precise balanced creative thinking level temperature top-p top-k " +
        "min-p max tokens seed penalties repetition frequency presence other apps shared api turbo budget",
  instr: "system prompt instructions new chats",
  connect: "api openai anthropic base url address key claude code curl sdk examples",
  tools: "mcp servers tools",
  savings: "usage savings prices dollars cost api start over",
  data: "data privacy clear delete chats browser",
  about: "about version updates troubleshooting report log gpu cpu ram hardware",
};
const matches = (id, q) => {
  const text = `${PAGES[id].label} ${FIND[id]}`.toLowerCase();
  return q.toLowerCase().split(/\s+/).filter(Boolean).every((w) => text.includes(w));
};

// the chat settings a section holds, and those of them the user changed from the running model's own (DEFAULTS: the
// model's recommended values, its run config's)
const SAMPLING = ["thinking", "temperature", "top_p", "top_k", "min_p"];
const LENGTH = ["max", "seed", ...PENALTIES];
const differs = (k) => {
  const v = P[k], d = DEFAULTS[k];
  return typeof d === "number" && v !== "" && v != null ? Math.abs(+v - d) > 1e-9 : String(v ?? "") !== String(d ?? "");
};
const changed = (keys) => keys.filter(differs);

// a page's state on the list's right: only what this page already knows (nothing rather than a guess)
const THEME_NAMES = {system: "System", dark: "Dark", light: "Light"};
function navState(id) {
  if (id === "general") return THEME_NAMES[themeChoice()] || "";
  if (id === "chat") return changed([...SAMPLING, ...LENGTH]).length ? "Custom" : "Default";
  if (id === "instr") return P.sys_default && (P.system || "").trim() ? "Set" : "None";
  if (id === "tools") {
    const n = (S.mcp.servers || []).length;
    return P.mcp === false ? "Off" : n ? `${n} server${n === 1 ? "" : "s"}` : "";
  }
  if (id === "savings") {
    const v = S.metrics && S.metrics.savings ? S.metrics.savings.usd : null;
    return v == null ? "" : v >= 10 ? `$${fmt(Math.round(v))}` : usd(v);
  }
  if (id === "data") { const n = S.chats.length; return `${fmt(n)} chat${n === 1 ? "" : "s"}`; }
  if (id === "about") return S.health.version ? `v${S.health.version}` : "";
  return "";
}

// a page's line under its title (fixed above the page, with its actions)
const INTRO = {
  general: () => "How Mantissa looks on this computer. Changes apply at once.",
  chat: () => `How ${modelName(S.health.model)} writes new answers. Each model keeps its own.`,
  instr: () => "Every new chat starts with these: the model reads them before your first message. A chat can change its own from its ⋯ menu.",
  connect: () => "Any OpenAI- or Anthropic-compatible app or coding agent works with these.",
  tools: () => "Local tool servers the model may call in this page's chat.",
  savings: () => "What each model's own API would have charged for the same tokens: the sidebar's Saved line.",
  data: () => `Chats, images and attached files are kept in this browser only (${fmt(S.chats.length)} chat${S.chats.length === 1 ? "" : "s"} now). The server keeps none of them. Model files are managed on Models.`,
  about: () => `The version running, ${here("this PC", "your PC")}, and a report to share when something goes wrong.`,
};

// an inset group of rows: a caption above it (and what the section says on its right), a note under it
const Group = ({cap, extra, note, children, cls = ""}) => html`<section class="set-sec">
  ${cap || extra ? html`<div class="set-cap-row">${cap ? html`<span class="set-cap">${cap}</span>` : html`<span></span>`}${extra}</div>` : null}
  <div class=${`set-group ${cls}`}>${children}</div>${note ? html`<p class="set-foot-note">${note}</p>` : null}</section>`;

// a row: an optional icon tile, its name and a line under it, its control on the right
const Row = ({icon, label, sub, children, htmlFor, cls = ""}) => html`<div class=${`set-row ${cls}`}>
  ${icon ? html`<span class="set-tile" aria-hidden="true"><${Icon} name=${icon} sm/></span>` : null}
  <span class="set-row__text">${htmlFor ? html`<label for=${htmlFor}>${label}</label>` : html`<span class="set-row__label">${label}</span>`}
    ${sub ? html`<span class="set-row__sub">${sub}</span>` : null}</span>
  <span class="set-row__ctl">${children}</span></div>`;

// a few choices drawn as cards, bars ...: a radio group, the arrow keys move the choice (as ui.js' Seg)
function Choices({options, value, onChange, label, cls = "", item}) {
  const keys = (e) => {
    if (!["ArrowRight", "ArrowLeft", "ArrowUp", "ArrowDown"].includes(e.key)) return;
    e.preventDefault();
    const root = e.currentTarget;
    const i = options.findIndex((o) => o.id === value), d = e.key === "ArrowRight" || e.key === "ArrowDown" ? 1 : -1;
    onChange(options[i < 0 ? 0 : (i + d + options.length) % options.length].id);
    setTimeout(() => { const b = root.querySelector('[aria-checked="true"]'); if (b) b.focus(); }, 0);
  };
  const none = !options.some((o) => o.id === value);   // (a custom value: the first choice takes the Tab stop)
  return html`<div class=${cls} role="radiogroup" aria-label=${label} onKeyDown=${keys}>
    ${options.map((o, i) => html`<button type="button" role="radio" aria-checked=${String(o.id === value)} title=${o.title}
      tabIndex=${o.id === value || (none && i === 0) ? 0 : -1} onClick=${() => onChange(o.id)}>${item(o, i)}</button>`)}</div>`;
}

// a value changed from the model's own: a coral dot before its name, and a way back to the model's
const Dot = () => html`<i class="set-dot" title="Changed from the model's default"></i>`;
const Undo = ({on, label, onClick}) => html`<button type="button" class=${`icon-btn icon-btn--sm set-undo${on ? " is-on" : ""}`}
  tabIndex=${on ? 0 : -1} aria-hidden=${on ? undefined : "true"} aria-label=${`${label}: back to the model's default`}
  title="Back to the model's default" onClick=${onClick}><${Icon} name="undo" sm/></button>`;
// a section's changes, on its caption's right: "Custom · 2 changes" and Reset (nothing while it is the model's own)
const Custom = ({keys, onReset}) => {
  const n = changed(keys).length;
  return n ? html`<span class="set-custom"><span class="set-custom__text"><i aria-hidden="true"></i>Custom · ${n} change${n === 1 ? "" : "s"}</span>
    <button type="button" class="btn btn--ghost btn--sm set-custom__reset" onClick=${onReset}>Reset</button></span>` : null;
};

// the engines by their INFO engine_kind
const ENGINES = {qwen: "Qwen path", ik2: "Inkling 2"};

// ------------------------------------------------------------------ General (Appearance)
// the themes as miniatures of the app: a sidebar and a page on the ground, the page's lines and its coral button.  Their
// colours are each theme's own (mantissa.css), whatever the theme on screen; System is half of each
const THEMES = [{id: "system", label: "System", sub: "Follows your computer"}, {id: "dark", label: "Dark", sub: "Grey, easy at night"},
                {id: "light", label: "Light", sub: "White panels"}];
const Mini = ({k, cut}) => html`<span class=${`mini mini--${k}${cut ? " mini--cut" : ""}`}>
  <span class="mini__side"><i></i><i></i></span><span class="mini__page"><i></i><i></i><i class="mini__send"></i></span></span>`;
const Thumb = ({k}) => html`<span class="thumb">${k === "system" ? html`<${Mini} k="dark"/><${Mini} k="light" cut/>` : html`<${Mini} k=${k}/>`}</span>`;
// "Show thinking as it's written", before and after: what a chat shows while the model thinks, and once it answers
// (after: the chat's own capsule, trace.js - its bulb, the fixed bar with a tool call's tick)
const ThinkPreview = ({on}) => html`<div class="tprev" aria-hidden="true">
  <div class="tprev__row"><span class="tprev__when">While it thinks</span>
    ${on ? html`<span class="tprev__live"><i></i>Thinking<b class="num">2.1 s</b></span>
        <span class="tprev__text">The file has headers: use <code>DictReader</code> and skip the columns that aren't numbers<span class="tprev__caret"></span></span>`
      : html`<span class="tprev__fold"><i></i>Thinking<b class="num">2.1 s</b><${Icon} name="chevron-right" sm/></span>
        <span class="tprev__text tprev__text--off">Folded: open it to read along</span>`}</div>
  <div class="tprev__row"><span class="tprev__when">Once the answer starts</span>
    <span class="tprev__fold tprev__fold--cap"><${Icon} name="thinking" sm cls="tprev__ico"/>Thought for <b class="num">3.9 s</b>
      <span class="trace-marks"><i></i><b></b><i></i><i></i><i></i></span><${Icon} name="chevron-right" sm/></span>
    <span class="tprev__text tprev__text--a">The standard library's <code>csv</code> module is enough.</span></div></div>`;
// a shortcut as keycaps, one a key
const Keys = ({k}) => html`<span class="keys">${k.split(" ").map((x) => html`<${Kbd} k=${x}/>`)}</span>`;
const SHORTCUTS = [["In a chat", [["Send", "Enter"], ["New line", "Shift Enter"], ["Stop the answer", "Esc"]]],
                   ["Anywhere", [["New chat", `${MOD} Shift O`], ["Search chats", `${MOD} K`], ["Settings", `${MOD} ,`],
                                 ["Show or hide the sidebar", `${MOD} Shift S`]]]];
function General() {
  return html`<${Group} cap="Theme" cls="set-group--pad">
      <${Choices} cls="themes" label="Theme" value=${themeChoice()} onChange=${setTheme} options=${THEMES}
        item=${(o) => html`<${Thumb} k=${o.id}/><span class="themes__cap"><span class="themes__radio"></span>
          <span><b>${o.label}</b><span>${o.sub}</span></span></span>`}/><//>
    <${Group}>
    <${Row} icon="thinking" label="Show thinking as it's written" sub="It folds away into “Thought for …” once the answer starts.">
      <${Switch} label="Show thinking as it's written" on=${P.show} onChange=${(v) => savePrefs({show: v})}/><//>
    <${ThinkPreview} on=${P.show}/><//>
    ${isPhone() ? null   /* (a phone: Enter is a new line and there are no shortcuts to list) */
      : html`<${Group} cap="Keyboard shortcuts" cls="set-group--keys">
      ${SHORTCUTS.map(([h, rows]) => html`<div class="keys__col"><span class="keys__head">${h}</span>
        ${rows.map(([w, k]) => html`<span class="keys__row"><span>${w}</span><${Keys} k=${k}/></span>`)}</div>`)}<//>`}`;
}

// ------------------------------------------------------------------ the running model and its context size (Chat defaults)
const CTX_SUB = "How much text the model holds at once: the chat, files and tool output.";
function ModelCtx() {
  const c = S.ctxInfo, stops = ctxStops(), h = S.health, eng = (S.metrics && S.metrics.engine) || {};
  const [ctx, setCtx] = useState(null);
  const v = ctx != null && stops[ctx] ? stops[ctx] : c && c.context;
  const changed = c && v !== c.context && !S.reload;
  const e = c ? ctxEstimate(v) : null;
  // (the same line as the Models page's slider: the engine's measurement; without one, what a context is)
  const est = S.reload ? `Reloading with a ${ctxfmt(S.reload.to)} context…` : ctxHint(v, {live: true, now: c && c.context});
  const measured = S.reload || /^≈/.test(est);
  const warns = [];
  if (c && changed) {
    const tested = c.tested || 262144;   // (the largest context run end to end on this engine)
    if (v > tested) warns.push(`Beyond ${ctxfmt(tested)} is untested on this engine.`);
    if (e && e.vram && e.gb > e.vram * 0.6) warns.push("That leaves little GPU memory for experts: answers get much slower, and it may not start (the current size then comes back).");
    // (8 GB kept for the system: the pinned cache comes out of the RAM the experts not in VRAM use)
    if (e && e.ram && e.free != null && e.delta > e.free - 8) warns.push("That takes more RAM than is free now: fewer experts stay in RAM (answers slower), and it may not start (the current size then comes back).");
    warns.push(`Reloading takes ${loadTime()}; your chats stay, and other apps are asked to try again meanwhile.`);
  }
  const engine = ENGINES[eng.engine_kind] || eng.engine_kind;
  const reload = async () => {
    const tokens = S.ctx.tokens != null ? S.ctx.tokens : estimateTokens(S.current.messages);
    if (await confirmContext(v, tokens)) setCtx(null);
  };
  return html`<${Group} cap="The running model">
    <div class="set-model"><${ModelLogo} model=${h.model} size=${44}/>
      <span class="set-model__text"><b>${modelName(h.model)}</b>
        <span class="set-model__id">${[h.model, engine, h.version ? `Mantissa v${h.version}` : ""].filter(Boolean).join(" · ")}</span></span>
      ${c ? html`<button type="button" class="btn btn--ghost btn--sm set-model__eng"
        title="The context size is on the Models page too, with this model's other engine settings: one setting, the same value."
        onClick=${() => { S.settings = null; openModelSheet("engine"); }}>Engine settings<${Icon} name="chevron-right" sm/></button>` : null}</div>
    ${c ? html`<div class="set-block">
      <${CtxSlider} id="set-ctx" value=${v} now=${c.context} stops=${stops} disabled=${!!S.reload}
        sub=${measured ? CTX_SUB : est} hint=${measured ? est : null} onChange=${(n) => setCtx(stops.indexOf(n))}/>
      ${changed ? html`<div class="callout callout--warn"><span>${warns.join(" ")}</span>
        <button type="button" class="btn btn--primary btn--sm" onClick=${reload}>Reload with ${ctxfmt(v)}</button></div>` : null}
    </div>` : html`<p class="set-note">This server does not say its context range, so it can't be changed from here.</p>`}
    <${Port}/><//>`;
}

// ------------------------------------------------------------------ the port (with the running model): a restart
function Port() {
  const [port, setPort] = useState("");
  useEffect(() => { if (S.portInfo) setPort(String(S.portInfo.port)); }, [S.portInfo && S.portInfo.port]);
  const pi = S.portInfo, pv = /^\d+$/.test(port.trim()) ? +port.trim() : null;
  const portChanged = pi && pv != null && pv !== pi.port;
  return html`${pi && pi.port && pi.saved ? html`
      <${Row} icon="link" label="Port" htmlFor="set-port" sub="Where this page and the API listen. A new port starts Mantissa again there, and this page follows.">
        <input id="set-port" class="input input--num set-num" inputmode="numeric" value=${port} onInput=${(ev) => setPort(ev.target.value)}/><//>
      ${portChanged ? html`<div class="callout callout--warn">
        <span>${pv < 1024 || pv > 65535 ? "Use a number from 1024 to 65535."
          : pi.restarts ? `Mantissa starts again on port ${pv} (${loadTime()}). Apps that use the API need the new address too.`
                        : `Saved for the next start: this server was not started by Mantissa's start script, so it stays on ${pi.port} until then.`}</span>
        ${pv >= 1024 && pv <= 65535 ? html`<button type="button" class="btn btn--primary btn--sm" onClick=${() => confirmPort(pv)}>Move to ${pv}</button>` : null}
      </div>` : null}` : null}`;
}

// ------------------------------------------------------------------ Thinking budget (the model's run config; applies at once)
function ThinkBudget() {
  const tb = S.thinkBudget, [text, setText] = useState("");
  useEffect(() => { if (tb) setText(String(tb.budget)); }, [tb && tb.budget]);
  if (!tb || !tb.supported) return null;
  const bad = budgetError(text), changed = text.trim() !== String(tb.budget);
  return html`<div class="set-block">
    <label class="field"><span class="field__label">Thinking budget</span>
      <span class="set-row__sub">Tokens, 0 = no limit. Thinking stops at this many tokens and the answer starts.${(tb.max_level ? ` A Max you pick yourself (in a chat, or as Thinking above) may think longer, up to ${fmt(tb.max_level)}, while this is the default; a number saved here applies at every level.` : "") + (tb.saved ? "" : " Not saved: this server runs without a config.")}</span>
      <span class="set-row__ctl"><input id="set-think-budget" class="input input--num set-num" inputmode="numeric" value=${text}
        aria-invalid=${changed && bad ? "true" : "false"} aria-label="Thinking budget in tokens"
        onInput=${(e) => setText(e.target.value.replace(/\D/g, ""))}
        onKeyDown=${(e) => { if (e.key === "Enter" && changed && !bad) saveThinkBudget(text); }}/>
      ${changed ? html`<button type="button" class="btn btn--primary btn--sm" disabled=${!!bad} onClick=${() => saveThinkBudget(text)}>Save</button>` : null}</span></label>
    ${changed && bad ? html`<span class="set-row__sub" role="alert">${bad}</span>` : null}</div>`;
}

// ------------------------------------------------------------------ Chat defaults (sampling)
// a change saves at once: a small "Saved" by the page's title says so, then fades (it keeps its room, so nothing moves;
// the status region stays, so a screen reader hears each save)
export const SAVED_MS = 1600;
function useSaved() {
  const [on, setOn] = useState(false), timer = useRef(null);
  useEffect(() => () => clearTimeout(timer.current), []);
  const flash = () => { setOn(true); clearTimeout(timer.current); timer.current = setTimeout(() => setOn(false), SAVED_MS); };
  return [on, flash];
}
const Saved = ({on}) => html`<span class=${`set-saved${on ? " is-on" : ""}`}>
  <span class="set-saved__mark" aria-hidden="true"><${Icon} name="check" sm/>Saved</span>
  <span class="set-saved__say" role="status" aria-live="polite">${on ? "Saved" : ""}</span></span>`;
const PRESET_CARDS = [
  {id: "precise", label: "Precise", sub: "temp 0 · exact", title: "Temperature 0: the same question gives the same answer"},
  {id: "balanced", label: "Balanced", sub: "0.6 · top-p 0.95 · top-k 20", title: "Temperature 0.6, top-p 0.95, top-k 20"},
  {id: "creative", label: "Creative", sub: "1.0 · top-p 0.95 · min-p 0.05", title: "Temperature 1.0, top-p 0.95, min-p 0.05"}];
// the thinking level as bars that rise with it (the longer it thinks, the taller), lit up to the level picked
function Thinking({set, reset}) {
  const titles = thinkTitles(), i = LEVELS.findIndex((l) => l.id === P.thinking), cur = LEVELS[i] || LEVELS[0];
  const own = LEVELS.find((l) => l.id === DEFAULTS.thinking), ch = differs("thinking");
  return html`<div class="set-think">
    <div class="set-think__head"><span class="set-row__text"><span class="set-row__label">${ch ? html`<${Dot}/>` : null}Thinking</span>
      <span class="set-row__sub">${ch && own ? `The model's default: ${own.name}. ` : ""}The level a new chat starts with. A chat changes its own with the speedometer in the message box.</span></span>
      <span class="set-think__now"><${Gauge} level=${cur.id}/><b>${cur.name}</b><span>${cur.desc}</span>
        <${Undo} on=${ch} label="Thinking" onClick=${() => reset(["thinking"])}/></span></div>
    <${Choices} cls="set-meter" label="Thinking" value=${P.thinking} options=${LEVELS.map((l) => ({id: l.id, label: l.name, title: titles[l.id]}))}
      onChange=${(id) => {
        set({thinking: id});
        if (S.current && !S.current.messages.length) S.current.thinking = id;   // (the new chat on screen starts there too)
      }}
      item=${(o, j) => html`<i class=${`set-meter__bar${j <= i ? " is-lit" : ""}`} style=${`--i:${j}`}></i><span>${o.label}</span>`}/></div>`;
}
// a slider: the track filled to its value, a tick under the model's default, the value in a box; changed from the
// model's own, a coral dot, the default written under its name and a way back
function Slider({r, set, reset}) {
  const id = `set-${r.k}`, ch = differs(r.k), at = (v) => Math.min(1, Math.max(0, (+v - r.min) / (r.max - r.min)));
  return html`<div class=${`set-slider${ch ? " is-changed" : ""}`}>
    <label for=${id} class="set-slider__text"><span class="set-row__label">${ch ? html`<${Dot}/>` : null}${r.label}</span>
      <span class="set-row__sub">${ch ? `the model's default: ${r.fmt(DEFAULTS[r.k])}` : r.hint}</span></label>
    <span class="set-slider__track" style=${`--d:${at(DEFAULTS[r.k])}`}>
      <input id=${id} type="range" class="range set-range" min=${r.min} max=${r.max} step=${r.step} value=${P[r.k]} disabled=${r.off}
        style=${`--p:${at(P[r.k])}`} onInput=${(e) => set({[r.k]: +e.target.value})}/>
      <i class="set-slider__def" title="The model's default"></i></span>
    <output for=${id} class="set-slider__val num">${r.fmt(P[r.k])}</output>
    <${Undo} on=${ch} label=${r.label} onClick=${() => reset([r.k])}/></div>`;
}
function ChatDefaults({flash}) {
  const greedy = +P.temperature === 0, preset = presetOf(P);
  const set = (patch) => { savePrefs(patch); syncShared(); flash(); };
  const reset = (keys) => { resetPrefs(keys); syncShared(); flash(); };   // (the model's own again)
  const sliders = [
    {k: "temperature", label: "Temperature", hint: "0 always picks the likeliest word", min: 0, max: 1.5, step: 0.05,
     fmt: (v) => (+v === 0 ? "0 · exact" : (+v).toFixed(2))},
    {k: "top_p", label: "Top-p", hint: "keeps the likeliest words", min: 0.05, max: 1, step: 0.05, fmt: (v) => (+v).toFixed(2), off: greedy},
    {k: "top_k", label: "Top-k", hint: "0 is off", min: 0, max: 64, step: 1, fmt: (v) => (+v > 0 ? String(v) : "off"), off: greedy},
    {k: "min_p", label: "Min-p", hint: "drops far less likely words", min: 0, max: 0.5, step: 0.01,
     fmt: (v) => (+v > 0 ? (+v).toFixed(2) : "off"), off: greedy},
  ];
  const share = async (on) => {
    try {
      await saveShared(on);
      toast("success", on ? "Shared with other apps" : "Not shared any more",
            on ? "API clients use these settings from their next request." : "Other apps use their own settings again.");
    } catch (e) { toast("error", "Not saved for other apps", e.message, 6000); }
  };
  const names = {reasoning_effort: "thinking", temperature: "temperature", top_p: "top-p", top_k: "top-k", min_p: "min-p", seed: "seed", max_tokens: "max tokens",
                 repetition_penalty: "repetition penalty", frequency_penalty: "frequency penalty", presence_penalty: "presence penalty"};
  const sharedNow = S.shared.on && S.shared.now && Object.keys(S.shared.now).length
    ? "API clients get now: " + Object.entries(S.shared.now).map(([k, v]) => `${names[k] || k} ${v}`).join(", ")
    : "API clients get them for anything they don't set themselves.";
  const lbl = (k, label) => html`<span class="field__label">${differs(k) ? html`<${Dot}/>` : null}${label}</span>`;
  return html`<${ModelCtx}/>
    <${Group} cap="Sampling" extra=${html`<${Custom} keys=${SAMPLING} onReset=${() => reset(SAMPLING)}/>`}>
    <div class="set-block"><span class="set-row__label">Presets</span>
      <${Choices} cls="presets" label="Presets" value=${preset} onChange=${(id) => set(PRESETS[id])} options=${PRESET_CARDS}
        item=${(o) => html`<b>${o.label}</b><span class="num">${o.sub}</span><i class="presets__pick"></i>`}/></div>
    <${Thinking} set=${set} reset=${reset}/>
    ${sliders.map((r) => html`<${Slider} key=${r.k} r=${r} set=${set} reset=${reset}/>`)}<//>
    <${Group} cap="Length and repeats" extra=${html`<${Custom} keys=${LENGTH} onReset=${() => reset(LENGTH)}/>`}>
    <div class="set-pair">
      <label class="field">${lbl("max", "Max tokens")}
        <input class="input" inputmode="numeric" placeholder="Until done" value=${P.max}
          onInput=${(e) => set({max: e.target.value.replace(/\D/g, "")})}/></label>
      <label class="field">${lbl("seed", "Seed")}
        <input class="input" inputmode="numeric" placeholder="Random" value=${P.seed}
          onInput=${(e) => set({seed: e.target.value.replace(/\D/g, "")})}/></label>
    </div>
    <${ThinkBudget}/>
    <div class="set-block set-block--pens"><span class="set-row__sub">Penalties: none by default (no model has any as a standard). Set one to discourage repeats.</span>
    <div class="set-pair set-pair--3">
      ${[["repetition_penalty", "Repetition", "1.0 off, e.g. 1.1"], ["frequency_penalty", "Frequency", "0 off, e.g. 0.3"],
         ["presence_penalty", "Presence", "0 off, e.g. 0.3"]].map(([k, label, ph]) => html`<label class="field">${lbl(k, label)}
        <input class="input" inputmode="decimal" placeholder=${ph} value=${P[k]} aria-label=${`${label} penalty`}
          onInput=${(e) => set({[k]: e.target.value.replace(/[^\d.]/g, "")})}/></label>`)}
    </div></div><//>
    <${Group} cap="Other apps" note="The OpenAI and Anthropic APIs both take them: a request's own settings still win.">
    <${Row} icon="swap" label="Use these for other apps too" sub=${sharedNow}>
      <${Switch} label="Use these for other apps too" on=${S.shared.on} onChange=${share}/><//><//>`;
}

// ------------------------------------------------------------------ Instructions
function Instructions() {
  const c = S.current;
  return html`<section class="set-sec"><label for="set-instr" class="set-cap">For new chats</label>
    <textarea id="set-instr" class="input input--area" rows="8" placeholder="e.g. Answer briefly. Write code in TypeScript."
      value=${P.sys_default ? P.system : ""} onInput=${(e) => {
        savePrefs({system: e.target.value, sys_default: true});
        if (S.current && !S.current.messages.length) { S.current.system = e.target.value; updateCtxMeter(); }   // (the new chat on screen)
      }}></textarea></section>
    ${c && c.messages.length ? html`<${Group}><${Row} icon="chat" label="This chat"
        sub=${c.system && c.system.trim() ? `“${c.system.trim().slice(0, 90)}${c.system.trim().length > 90 ? "…" : ""}”` : "No instructions of its own."}>
      <button type="button" class="btn btn--secondary btn--sm" onClick=${() => chatInstructions(c)}>Edit</button><//><//>` : null}`;
}

// ------------------------------------------------------------------ Tools (MCP)
const MCP_STATE = {ready: ["ok", "Connected"], starting: ["info", "Starting"], failed: ["danger", "Failed"],
                   stopped: ["warn", "Stopped"], idle: ["muted", "Waiting"]};
function Tools() {
  const servers = S.mcp.servers || [];
  const ready = servers.filter((s) => s.status === "ready" || s.status === "stopped");
  return html`<${Group}>
    <${Row} icon="tool" label="Let the model use MCP tools" sub=${`They run on ${here("this machine", "your PC")} with your rights, when the model decides to call them. Only this page's chat uses them.`}>
      <${Switch} label="Let the model use MCP tools" on=${P.mcp !== false} onChange=${(v) => savePrefs({mcp: v})}/><//><//>
    ${servers.length ? html`<${Group} cap=${`Servers in the run config · ${fmt(S.mcp.tools)} tools · ${ready.length} of ${servers.length} connected`}>
      ${servers.map((s) => {
        const [tone, label] = MCP_STATE[s.status] || ["muted", s.status];
        const info = s.info && s.info.name ? ` · ${s.info.name}${s.info.version ? ` ${s.info.version}` : ""}` : "";
        return html`<div class="mcp">
          <div class="mcp__head"><span class=${`badge badge--${tone}`}><i class="badge__dot"></i>${label}</span>
            <b>${s.name}</b><span class="muted">${s.transport} · ${fmt(s.tools.length)} tools${info}</span></div>
          ${s.error ? html`<div class="msg-error">${s.error}</div>` : null}
          ${s.tools.length ? html`<div class="mcp__tools">${s.tools.map((t) => html`<span class="tag" title=${t.description || ""}>${t.tool}</span>`)}</div>` : null}
        </div>`;
      })}<//>`
    : html`<p class="set-note">No MCP servers are set up. Add them to the run config (“mcpServers”, as Claude Desktop writes them)
        or start Mantissa with --mcp-config, and their tools appear here.</p>`}`;
}

// ------------------------------------------------------------------ Connect your tools (as in v1.1.52: both APIs' base URLs,
// the model's name and the API key on one page, then the examples)
function Connect() {
  const base = location.origin, model = S.health.model, key = !!S.health.api_key;
  const [tab, setTab] = useState("claude");
  const [apikey, setKey] = useState(store.get("apikey", ""));
  const auth = key ? "<your API key>" : "mantissa";
  const examples = {
    claude: ["Claude Code", `ANTHROPIC_BASE_URL=${base} ANTHROPIC_AUTH_TOKEN=${auth} claude`],
    openai: ["OpenAI apps and SDKs", `OPENAI_BASE_URL=${base}/v1\nOPENAI_API_KEY=${key ? "<your API key>" : "any-text"}\nmodel: ${model}`],
    curl: ["A first request", `curl ${base}/v1/chat/completions -H "Content-Type: application/json" ${key ? '-H "Authorization: Bearer <your API key>" ' : ""}\\\n  -d '{"model": "${model}", "messages": [{"role": "user", "content": "Hello!"}]}'`],
  };
  const addrs = [["OpenAI base URL", `${base}/v1`], ["Anthropic base URL", base], ["Model name", model]];
  return html`<${Group} cls="set-group--connect">
    ${addrs.map(([k, v]) => html`<div class="addr"><span>${k}</span><code>${v}</code>
      <button type="button" class="icon-btn icon-btn--sm" aria-label=${`Copy the ${k}`} title="Copy" onClick=${() => copyText(v)}><${Icon} name="copy" sm/></button></div>`)}
    <${Row} label="API key" htmlFor="set-key" sub=${key ? "This server needs one. It is kept in this browser only." : "Only if the server was started with one. Kept in this browser only."}>
      <input id="set-key" class="input input--key" type="password" autocomplete="off" placeholder="Not needed" value=${apikey}
        onInput=${(e) => { setKey(e.target.value); store.set("apikey", e.target.value.trim()); }}
        onChange=${() => toast("success", "API key saved", "Kept in this browser only.")}/><//><//>
    <${Group}><div class="set-block">
      <div class="tabs" role="tablist" aria-label="Examples">${Object.entries(examples).map(([id, [label]]) => html`
        <button type="button" role="tab" aria-selected=${String(tab === id)} class="tabs__tab" onClick=${() => setTab(id)}>${label}</button>`)}</div>
      <div onClick=${onCodeClick} dangerouslySetInnerHTML=${{__html: codeBlock("bash", examples[tab][1])}}></div>
    </div><//>`;
}


// ------------------------------------------------------------------ Data
function Data() {
  return html`<${Group}>
    <${Row} icon="trash" label="Clear chats and settings" sub="Every chat and folder, these settings and the API key in this browser. The model, its files and the server's own settings are not touched.">
      <button type="button" class="btn btn--danger btn--sm" onClick=${clearBrowser}>Clear</button><//><//>`;
}

// ------------------------------------------------------------------ Savings: the API prices the sidebar's Saved counts with
// (serve/savings.py: built-in prices per model, or the ones set here; the file keeps tokens, so a change counts every total
// again)
const PRICE_FIELDS = [["input", "Input"], ["cached", "Cached input"], ["output", "Output"]];
const priceShow = (k, v) => (v == null ? "" : Number.isInteger(Math.round(v * 1e6) / 1e4) ? v.toFixed(2) : String(v));   // ($0.50)
const priceText = (x) => Object.fromEntries(["input", "cached", "output"].map((k) => [k, priceShow(k, x[k])]));
const priceNum = (v) => (/^\s*(\d+\.?\d*|\.\d+)\s*$/.test(v) ? Number(v) : NaN);
function PriceCard({p, onSaved}) {
  const [d, setD] = useState(priceText(p));
  useEffect(() => setD(priceText(p)), [JSON.stringify(p)]);
  const def = p.default;
  const keys = PRICE_FIELDS.map(([k]) => k);
  const bad = keys.filter((k) => Number.isNaN(priceNum(d[k])));
  const now = priceText(p), dirty = keys.some((k) => d[k].trim() !== now[k]);
  const none = p.input == null && !dirty;
  const save = async (price) => {
    try {
      onSaved(await api("api/savings/prices", {method: "POST", body: {model: p.model, price}}));
      toast("success", "Prices saved", `${modelName(p.model)}: every total is counted again with them.`);
    } catch (e) { toast("error", "Not saved", e.message, 6000); }
  };
  const id = `price-${p.model.replace(/[^a-z0-9]/gi, "-")}`;
  return html`<section class="price" aria-label=${`${modelName(p.model)}'s prices`}>
    <div class="price__head"><${ModelLogo} model=${p.model} size=${36}/>
      <span><b>${modelName(p.model)}</b><span>${p.custom ? "Your prices" + (def ? ` (built in: ${def.api}'s)` : "")
        : def ? `${def.api}'s prices, built in (Oct 2026)` : "No API price yet"}</span></span>
      ${p.running ? html`<span class="badge badge--ok"><i class="badge__dot"></i>Running</span>` : null}</div>
    <div class="price__grid">
      ${PRICE_FIELDS.map(([k, label]) => html`<label class="field" for=${`${id}-${k}`}><span class="field__label">${label}</span>
        <span class="price__in"><span class="price__cur" aria-hidden="true">$</span><input id=${`${id}-${k}`} class=${`input set-num${bad.includes(k) && d[k] !== "" ? " is-bad" : ""}`}
          inputmode="decimal" value=${d[k]} placeholder=${def ? priceShow(k, def[k]) : "0.00"} onInput=${(e) => setD({...d, [k]: e.target.value})}
          onKeyDown=${(e) => { if (e.key === "Enter" && dirty && !bad.length) save(Object.fromEntries(keys.map((x) => [x, priceNum(d[x])]))); }}/>
          <span class="price__unit" aria-hidden="true">/ 1M</span></span></label>`)}
    </div>
    ${none ? html`<p class="price__none"><${Icon} name="info" sm/>No API price yet: give it one to count what it saves.</p>` : null}
    ${dirty || (p.custom && def) ? html`<div class="price__foot">
      ${p.custom && def ? html`<button type="button" class="btn btn--ghost btn--sm" onClick=${() => save(null)}>Use the built-in prices</button>` : null}
      ${dirty ? html`<button type="button" class="btn btn--secondary btn--sm" onClick=${() => setD(now)}>Cancel</button>
      <button type="button" class="btn btn--primary btn--sm" disabled=${bad.length > 0}
        onClick=${() => save(Object.fromEntries(keys.map((k) => [k, priceNum(d[k])])))}>Save</button>` : null}
    </div>` : null}
  </section>`;
}
// a count of tokens as the summary says it: 770M, 4.2M, 610K
const bigfmt = (n) => (n >= 1e9 ? `${fmt(n / 1e9, n < 1e10 ? 1 : 0)}B` : n >= 1e6 ? `${fmt(n / 1e6, n < 1e7 ? 1 : 0)}M`
  : n >= 1e3 ? `${fmt(n / 1e3, n < 1e4 ? 1 : 0)}K` : fmt(n));
// a model's tokens: what it read (the part of it from the cache) and what it wrote
function tokenLine(t) {
  if (!t || !(t.input + t.cached + t.output)) return "nothing counted yet";
  const read = t.input + t.cached;
  return `read ${bigfmt(read)}${t.cached ? `, ${bigfmt(t.cached)} of it cached` : ""} · wrote ${bigfmt(t.output)}`;
}
function Savings() {
  const [r, setR] = useState(null), [err, setErr] = useState("");
  useEffect(() => { api("api/savings").then(setR).catch((e) => setErr(e.message)); }, []);
  const reset = async () => {
    if (!await confirmDialog("Start over from $0?", "<p>Every model's count of tokens and what they would have cost goes back to zero. The prices stay. This cannot be undone.</p>", "Start over", true)) return;
    try { setR(await api("api/savings/reset", {method: "POST", body: {}})); toast("success", "Started over", "Mantissa counts from $0 again."); }
    catch (e) { toast("error", "Not reset", e.message, 6000); }
  };
  const since = r && r.since ? new Date(r.since * 1000).toLocaleDateString([], {month: "short", day: "numeric"}) : "";
  const models = (r && r.models) || [];
  return html`${err ? html`<p class="set-note">${err}</p>` : !r ? html`<p class="set-note">Reading the prices…</p>`
      : !(r.price_list || []).length ? html`<p class="set-note">Nothing to count: this server runs no model. Mantissa counts the tokens, and what they would have cost, once it runs one.</p>`
      : html`<section class="set-sec"><div class=${`set-group hero${models.length ? "" : " hero--one"}`}>
          <div class="hero__total"><span class="hero__k">Saved, compared with the API</span><b class="num">${usd(r.usd)}</b>
            <span class="hero__s">${since ? `since ${since}, ` : ""}at each model's API prices</span></div>
          ${models.length ? html`<div class="hero__models">${models.map((m) => html`<div class="hero__m" key=${m.key}>
            <${ModelLogo} model=${m.model} size=${28}/><span class="hero__mt"><b>${modelName(m.model)}</b><span class="num">${tokenLine(m.tokens)}</span></span>
            <b class=${`num${m.usd == null ? " is-dim" : ""}`}>${m.usd == null ? "no API price" : usd(m.usd)}</b></div>`)}</div>` : null}
        </div></section>
        <section class="set-sec"><div class="set-cap-row"><span class="set-cap">Prices</span>
          <span class="set-cap-note">Dollars per 1M tokens. A change counts every total again.</span></div>
          <div class="prices">${r.price_list.map((p) => html`<${PriceCard} key=${p.model} p=${p} onSaved=${setR}/>`)}</div></section>
        <${Group}><${Row} icon="refresh" label="Start over from $0" sub="Every model's count of tokens goes back to zero. The prices stay.">
          <button type="button" class="btn btn--danger btn--sm" onClick=${reset}>Start over</button><//><//>`}`;
}

// ------------------------------------------------------------------ About and updates
function UpdateCard() {
  const u = S.update, w = S.updateWatch;
  if (!w && (!u || !u.enabled)) return null;
  const latest = (u && u.latest) || {}, state = u && u.state;
  const when = u && u.checked ? new Date(u.checked * 1000).toLocaleTimeString([], {hour: "2-digit", minute: "2-digit"}) : "";
  const notes = latest.url ? html`<a class="btn btn--secondary btn--sm" href=${latest.url} target="_blank" rel="noopener">What's new</a>` : null;
  const again = (label) => html`<button type="button" class="btn btn--secondary btn--sm" onClick=${() => loadUpdate(true)}>${label}</button>`;
  let tone = "", icon = "info", title, text = "", how = "", acts = null;
  if (w || (state && state.state === "updating")) {
    const to = w ? w.to : state.to;
    tone = "accent"; icon = "download";
    title = `Updating to v${to}…`;
    text = w && w.down ? "Mantissa is starting again: it compiles what changed in the engine and loads the model (a few minutes; the terminal shows the progress). This page reloads when it is back."
                       : "Mantissa finishes the answer it is writing, then downloads the update.";
  } else if (state && state.state === "failed") {
    tone = "danger"; icon = "error";
    title = "The update did not happen";
    text = state.error || "";
    acts = html`${notes}${u.can_update ? html`<button type="button" class="btn btn--primary btn--sm" onClick=${startUpdate}>Try again</button>` : null}`;
  } else if (u.newer) {
    tone = "accent"; icon = "download";
    title = `Mantissa v${latest.version} is out`;
    text = latest.summary || "";
    if (!u.can_update) how = `Update by hand: ${u.by_hand}. This page can't, because ${u.blocker}.`;
    acts = html`${notes}${u.can_update ? html`<button type="button" class="btn btn--primary btn--sm" onClick=${startUpdate}>Update to v${latest.version}</button>` : null}`;
  } else if (u.error) {
    icon = "warning";
    title = "Couldn't check for updates";
    text = `${u.error}. Mantissa v${u.current || "?"} is running.`;
    acts = again("Try again");
  } else if (u.none_published) {
    title = `Mantissa v${u.current || "?"} is running`;
    text = `${u.none_published} has no release published on GitHub yet, so there is nothing newer to get. Checked${when ? ` at ${when}` : ""}.`;
    acts = again("Check again");
  } else if (u.latest) {
    tone = "ok"; icon = "check";
    title = "Up to date";
    text = `v${u.current} is the latest release. Checked on GitHub${when ? ` at ${when}` : ""}.`;
    acts = again("Check again");
  } else {
    title = "Checking for updates…";
  }
  return html`<div class=${`update${tone ? ` update--${tone}` : ""}`} aria-live="polite"><${Icon} name=${icon}/>
    <span class="update__text"><b>${title}</b>${text ? html`<span>${text}</span>` : null}${how ? html`<span class="update__how">${how}</span>` : null}</span>
    ${acts ? html`<span class="update__acts">${acts}</span>` : null}</div>`;
}
// "Tesla V100 + Tesla V100" (the server's list) -> "2 × Tesla V100"; mixed cards stay listed
function gpuNames(name, count) {
  const parts = String(name).split(" + ");
  if (parts.length > 1) {   // (each model once, with its count: "NVIDIA GeForce RTX 3090 + 8 × NVIDIA GeForce RTX 5060 Ti")
    const n = new Map();
    for (const p of parts) n.set(p, (n.get(p) || 0) + 1);
    return [...n].map(([p, k]) => (k > 1 ? `${k} × ${p}` : p)).join(" + ");
  }
  return count > 1 ? `${count} × ${name}` : name;
}
function facts() {
  const m = S.metrics || {}, eng = m.engine || {}, hw = m.hardware || {}, st = m.hardware_static || {}, storage = m.storage;
  const ver = eng.mantissa_version || S.health.version;
  const kvPerTok = eng.kv_gb && eng.kv_ctx ? (eng.kv_gb * 1073741824) / eng.kv_ctx : null;
  const k = {int8: "8-bit (INT8)", k8v4: "8-bit keys, 4-bit values", q4_0: "4-bit", fp16: "16-bit", bf16: "16-bit",
             fp8: "8-bit (FP8)"}[eng.kv] || eng.kv;
  const win = +eng.kv_resident > 0 && +eng.kv_resident < (eng.max_context || Infinity) ? +eng.kv_resident : 0;
  const kv = k ? `${k}${win ? `, ${fmt(win)} positions in VRAM, the rest in pinned RAM` : ", all in VRAM"}` +
    (kvPerTok && !win ? ` (about ${fmt(kvPerTok / 1024)} KB a token, ${fmt(eng.kv_gb, 1)} GB at this size)` : "") : null;
  const gpus = hw.gpus || [];
  const link = (g) => `Gen${g.pcie_gen_max || g.pcie_gen || "?"}${g.pcie_width ? ` x${g.pcie_width}` : ""}`;
  const pcie = gpus.length > 1 ? (gpus.every((g) => link(g) === link(gpus[0])) ? `${link(gpus[0])} on all ${gpus.length} GPUs`
                                  : gpus.map((g) => `GPU ${g.index}: ${link(g)}`).join(" · "))
             : (hw.gpu_pcie_gen_max || hw.gpu_pcie_gen) ? `Gen${hw.gpu_pcie_gen_max || hw.gpu_pcie_gen}${hw.gpu_pcie_width ? ` x${hw.gpu_pcie_width}` : ""}` : null;
  return [
    ["Version", ver ? `Mantissa v${ver}${eng.version ? ` · engine ${eng.version}` : ""}` : null],
    ["Model", eng.model || S.health.model],
    ["Engine", eng.engine_kind ? (ENGINES[eng.engine_kind] || eng.engine_kind) : null],
    ["Context", eng.max_context ? `${fmt(eng.max_context)} tokens` : null],
    ["Trained for", eng.trained_context ? `up to ${fmt(eng.trained_context)} tokens` : null],
    ["KV cache", kv],
    ["Experts", eng.experts ? `${fmt(eng.experts)} routed; room for ${fmt(eng.expert_slots || 0)} in VRAM` +
                 `${eng.ram_slots ? ` and ${fmt(eng.ram_slots)} in RAM` : ""}` +
                 `${+eng.expert_slots + (+eng.ram_slots || 0) >= +eng.experts ? "" : ", the rest read from the SSD"}` : null],
    ["Speculation", eng.mtp == null ? null : +eng.mtp ? "MTP: the model's draft block proposes the next token, the full model checks it"
                  : "off (one GPU, or no draft block in this model file)"],
    ["Images", eng.images != null ? (eng.images ? "On" : "Off") : (S.health.images ? "On" : "Off")],
    ["GPU", st.gpu_name ? `${gpuNames(st.gpu_name, gpus.length)}${hw.gpu_mem_total ? ` · ${gb(hw.gpu_mem_total, 0)} GB` : ""}` : "not readable (NVML)"],
    ["PCIe", pcie],
    ["CPU", st.cpu_name ? `${st.cpu_name}${st.threads ? `, ${st.threads} threads` : ""}` : null],
    ["RAM", hw.ram_total ? `${gb(hw.ram_total, 0)} GB` : null],
    ["Model folder", storage ? `${storage.path} · ${gb(storage.free, 0)} GB free of ${gb(storage.total, 0)} GB` : null],
  ].filter((r) => r[1] != null && r[1] !== "");
}
function About() {
  const [log, setLog] = useState(null);
  const copy = async () => {
    try { await copyText(await fetchReport(), true); toast("success", "Report copied", "Paste it into a GitHub issue - read it first."); }
    catch (e) { toast("error", "No report", e.message, 5000); }
  };
  const show = async () => {
    if (log != null) { setLog(null); return; }
    try { setLog(await fetchReport()); } catch (e) { toast("error", "No report", e.message, 5000); }
  };
  return html`<${UpdateCard}/>
    <${Group} cap="This server"><dl class="facts">${facts().map(([k, v]) => html`<div class="facts__row"><dt>${k}</dt><dd>${v}</dd></div>`)}</dl><//>
    <${Group}>
    <${Row} icon="report" label="Troubleshooting" cls="set-row--wrap"
      sub=${`A report for a GitHub issue: the versions, ${here("this PC", "your PC")}, the engine's settings and the telling lines of its log, never the API key. Read it before you share it.`}>
      <button type="button" class="btn btn--secondary btn--sm" onClick=${show}>${log != null ? "Hide" : "Show engine log"}</button>
      <button type="button" class="btn btn--primary btn--sm" onClick=${copy}><${Icon} name="report" sm/>Copy report</button><//>
    ${log != null ? html`<pre class="report">${log}</pre>` : null}<//>`;
}

// ------------------------------------------------------------------ the dialog
const BODIES = {general: General, chat: ChatDefaults, instr: Instructions, connect: Connect,
                tools: Tools, savings: Savings, data: Data, about: About};
export function SettingsDialog() {
  const box = useRef(null), panel = useRef(null), body = useRef(null);
  const want = OLD_IDS[S.settings] || S.settings;
  const sec = BODIES[want] ? want : "general";
  // a phone: the list of pages first (as opened from the sidebar or Ctrl+,), a page when a link names one
  const [list, setList] = useState(() => isPhone() && (!S.settings || S.settings === "general"));
  const [q, setQ] = useState("");
  const [saved, flashSaved] = useSaved();
  useEffect(() => {
    loadShared(); loadMcp(); loadCtxInfo(); loadPortInfo(); loadThinkBudget(); loadUpdate();
    const ret = document.activeElement;
    // the keyboard starts on the dialog itself, not on the page picked: a ring there would only repeat its fill and
    // notch (Tab goes on to the search, then the pages)
    setTimeout(() => { if (box.current) box.current.focus({preventScroll: true}); }, 0);
    return () => { if (ret && ret.focus && document.contains(ret)) ret.focus(); };
  }, []);
  useEffect(() => { for (const r of [body, panel]) if (r.current) r.current.scrollTop = 0; }, [sec, list]);
  const close = () => { S.settings = null; emit(); };
  const pick = (id) => {
    const phone = list;
    S.settings = id; setList(false); emit();
    if (phone) setTimeout(() => box.current && box.current.focus({preventScroll: true}), 0);   // (a phone: the list goes; Tab starts over)
  };
  const keys = (e) => {
    if (e.key === "Tab") trapTab(e, box.current);
    else if (e.key === "Escape" && !e.defaultPrevented) { e.stopPropagation(); close(); }
  };
  const found = GROUPS.map((g) => ({...g, items: g.items.filter((s) => !q.trim() || matches(s.id, q))})).filter((g) => g.items.length);
  const search = (e) => {
    if (e.key === "Enter" && found.length) { e.preventDefault(); pick(found[0].items[0].id); }
    else if (e.key === "Escape" && q) { e.preventDefault(); e.stopPropagation(); setQ(""); }
  };
  const Body = BODIES[sec], page = PAGES[sec];
  const newer = S.update && S.update.newer && !S.updateWatch && S.update.latest;
  const acts = sec === "chat" ? html`<${Saved} on=${saved}/><${TurboButton}/>` : null;
  const closeBtn = (cls) => html`<button type="button" class=${`icon-btn set-close ${cls}`} aria-label="Close" onClick=${close}><${Icon} name="close"/></button>`;
  return html`<div class="dialog-scrim" onPointerDown=${(e) => { if (e.target === e.currentTarget) close(); }}>
    <div ref=${box} tabIndex="-1" class=${`dialog settings${list ? " is-list" : ""}`} role="dialog" aria-modal="true" aria-labelledby="settings-title" onKeyDown=${keys}>
      <nav class="set-nav" aria-label="Settings sections">
        <div class="set-nav__top"><h2 id="settings-title">Settings</h2>${closeBtn("set-close--list")}</div>
        <label class="set-search"><${Icon} name="search" sm/><input type="search" placeholder="Search settings" aria-label="Search settings"
          autocomplete="off" spellcheck="false" value=${q} onInput=${(e) => setQ(e.target.value)} onKeyDown=${search}/></label>
        ${found.map((g) => html`<span class="set-nav__group">${g.label}</span>
          <div class="set-nav__items">${g.items.map((s) => {
            const state = navState(s.id), cur = s.id === sec && !list;
            return html`<button type="button" class="set-item" aria-current=${cur ? "page" : undefined} onClick=${() => pick(s.id)}>
              <span class="set-item__tile" aria-hidden="true"><${Icon} name=${s.icon} sm/></span><span class="set-item__label">${s.label}</span>
              ${s.id === "about" && newer ? html`<span class="set-item__new" title="A new version is available"><i></i>v${S.update.latest.version}</span>`
                : state ? html`<span class="set-item__state num">${state}</span>` : null}
              <${Icon} name="chevron-right" sm cls="set-item__chev"/></button>`;
          })}</div>`)}
        ${found.length ? null : html`<p class="set-nav__none">No setting matches “${q.trim()}”.</p>`}
      </nav>
      <section class="set-panel" ref=${panel}>
        <div class="set-ptop"><button type="button" class="set-back" onClick=${() => setList(true)}>
            <${Icon} name="chevron-right" sm/><span>Settings</span></button>
          <b class="set-ptop__title" aria-hidden="true">${page.label}</b>${closeBtn("set-close--page")}</div>
        <header class="set-phead"><div class="set-phead__text"><h3>${page.label}</h3><p class="set-intro">${INTRO[sec]()}</p></div>
          <div class="set-phead__acts">${acts}${closeBtn("set-close--desk")}</div></header>
        <div class="set-body" ref=${body}><div class="set-page"><${Body} flash=${flashSaved}/></div></div>
      </section>
    </div></div>`;
}
