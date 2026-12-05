// serve/web/chat-view.js - the chat: its header (the model menu, the context meter, the chat's ⋯ menu), the messages
// (an answer is painted in place while it streams), the message box with its thinking speedometer, and a new chat's
// greeting: the box with the model that answers it on top, and ideas to start from.
import {Component, html, useEffect, useLayoutEffect, useRef, useState} from "./preact.js";
import {SPRITE, coarse, ctxfmt, esc, fmt, here, isPhone, modelName, remote, timeStr, tokfmt} from "./lib.js";
import {DEFAULTS, LEVELS, P, PRESET_NAMES, S, copyText, emit, presetOf, savePrefs, thinkPill, thinkTitles} from "./state.js";
import {mcpOn} from "./server.js";
import {addFiles, cancelEdit, chatView, ctxMeter, editMessage, focusInput, newChat, painters,
        regenerate, removeAttachment, resumePending, scrollDown, send, setThinking, stopAnswer, thinkingOf, updateCtxMeter} from "./chats.js";
import {markdown, onCodeClick, patchHtml, streamingMarkdown} from "./md.js";
import {errorHtml, inTrace, paintTrace, secondsText, toolHtml, traceClick} from "./trace.js";
import {ChatMenuItems, openSettings, setSide, showView, status, usd} from "./sidebar.js";
import {MS, loadModels} from "./models.js";
import {CODING_IDEAS} from "./turbo-core.js";
import {Gauge, Icon, Menu, MenuItem, MenuSep, ModelLogo, useDismiss} from "./ui.js";

// ------------------------------------------------------------------ the header
function MeterRing({c}) {
  const pct = Math.max(c.pct, 1.5);
  return html`<svg class="meter__ring" viewBox="0 0 20 20" aria-hidden="true"><circle class="meter__track" cx="10" cy="10" r="8"/>
    <circle class="meter__fill" cx="10" cy="10" r="8" pathLength="100" stroke-dasharray=${`${pct.toFixed(1)} 100`}/></svg>`;
}
// (the size a tone lower: "1.0K / 32K", the tokens are what moves)
function Meter({c}) {
  return html`<span class=${`meter num${c.level ? ` meter--${c.level}` : ""}`} title=${c.title} role="img" aria-label=${c.title}>
    <${MeterRing} c=${c}/>${c.approx ? "≈" : ""}${tokfmt(c.tokens)}<small>/ ${ctxfmt(c.max)}</small></span>`;
}

// the model's state as a badge: Ready (idle and connected), else what it is doing (the sidebar's words: status())
function modelState() {
  const st = status(true);
  return {ready: st.word === "Ready", text: st.text, tone: st.tone};
}
const StateBadge = ({s}) => html`<span class=${`badge badge--${s.tone}`}><i class="badge__dot"></i>${s.text}</span>`;
// the last answer's speed, when this model has written one since the server started (null before: never a made-up one)
function lastSpeed() {
  const last = S.metrics && (S.metrics.requests || [])[0];
  return last && last.decode_tok_s ? last.decode_tok_s : null;
}

// the model menu: the model and its state, four numbers (the context used, the last answer's speed, the thinking level,
// images), then its settings and the Models page
function ModelMenu({open, close, anchor}) {
  const h = S.health, preset = presetOf(P), c = ctxMeter(), tok = lastSpeed();
  const lv = LEVELS.find((l) => l.id === thinkingOf());
  useEffect(() => { if (open && !MS.data) loadModels(); }, [open]);   // (the Switch model row says how many are set up)
  const go = (s) => () => { close(); openSettings(s); };
  const row = (icon, label, sub, onClick) => html`<button type="button" role="menuitem" class="menu__item" onClick=${onClick}>
    <${Icon} name=${icon} sm/><span class="menu__label">${label}</span><span class="menu__sub num">${sub}</span>
    <${Icon} name="chevron-right" sm cls="model-menu__chev"/></button>`;
  return html`<${Menu} open=${open} onClose=${close} anchor=${anchor} label="Model" align="left" cls="model-menu" width=${372}>
    <div class="model-menu__card"><${ModelLogo} model=${h.model} size=${44}/>
      <span><span class="model-menu__name"><b>${modelName(h.model, !!h.model_label)}</b><${StateBadge} s=${modelState()}/></span>
        <span class="model-menu__sub">${h.model_label || h.model} · ${here("on this machine", "on your PC")}${h.version ? ` · v${h.version}` : ""}</span></span></div>
    <div class="model-menu__stats num">
      <div class="stat-tile"><small>Context used</small>${c
        ? html`<b>${c.approx ? "≈" : ""}${tokfmt(c.tokens)}<span> of ${ctxfmt(c.max)}</span></b>
               <div class=${`stat-tile__bar${c.level ? ` is-${c.level}` : ""}`}><i style=${`width:${Math.max(c.pct, 2).toFixed(1)}%`}></i></div>`
        : html`<b>–<span>${h.max_context ? ` of ${ctxfmt(h.max_context)}` : ""}</span></b>`}</div>
      <div class="stat-tile"><small>Last answer</small><b>${tok ? html`${fmt(tok, 1)}<span> tok/s</span>` : "–"}</b></div>
      <div class="stat-tile"><small>Thinking</small><b>${lv ? lv.name : "–"}</b></div>
      <div class="stat-tile"><small>Images</small><b>${h.images ? "On" : "Off"}</b></div>
    </div>
    ${row("layers", "Context size", h.max_context ? ctxfmt(h.max_context) : "–", go("model"))}
    ${row("sliders", "Sampling", preset ? PRESET_NAMES[preset] : "Custom", go("chat"))}
    ${row("swap", "Switch model", MS.data && MS.data.models.length ? `${MS.data.models.length} set up` : "", () => { close(); showView("models"); })}
  <//>`;
}

// (empty: a new chat - the message box says which model answers, so no model button up here).  The model and its context
// are one capsule: the context is the model's.
function Header({empty}) {
  const [model, setModel] = useState(false), [opts, setOpts] = useState(false);
  const mBtn = useRef(null), oBtn = useRef(null);
  const name = modelName(S.health.model, true);   // (the short form here: "Qwen-3.8-Flash-Next"; the menu's line below it has the full one)
  if (isPhone()) {
    return html`<header class="chat-head chat-head--float">
      <button type="button" class="glass-btn" aria-label="Chats" onClick=${() => { S.drawer = true; emit(); }}><${Icon} name="menu"/></button>
      ${empty ? html`<span></span>` : html`<button type="button" ref=${mBtn} class="model-btn model-btn--phone" aria-haspopup="menu" aria-expanded=${String(model)}
        onClick=${() => setModel(!model)}>${name}<${Icon} name="chevron" sm/></button>`}
      <button type="button" class="glass-btn" aria-label="New chat" onClick=${newChat}><${Icon} name="new-chat"/></button>
      ${empty ? null : html`<${ModelMenu} open=${model} close=${() => setModel(false)} anchor=${mBtn}/>`}
    </header>`;
  }
  const c = empty ? null : ctxMeter();
  return html`<header class="chat-head">
    <div class="chat-head__left">
      ${S.sideOpen ? null : html`
        <button type="button" class="icon-btn" aria-label="Open the sidebar" title="Open the sidebar" onClick=${() => setSide(true)}><${Icon} name="panel-left"/></button>
        <button type="button" class="icon-btn" aria-label="New chat" title="New chat" onClick=${newChat}><${Icon} name="new-chat"/></button>`}
      ${empty ? null : html`<span class="anchor head-cap">
        <button type="button" ref=${mBtn} class=${`head-cap__model${model ? " is-open" : ""}`} aria-haspopup="menu" aria-expanded=${String(model)}
          title=${S.health.model} onClick=${() => setModel(!model)}><${ModelLogo} model=${S.health.model} size=${28}/>
          <span class="head-cap__name">${name}</span><${Icon} name="chevron" sm/></button>
        ${c ? html`<span class="head-cap__rule" aria-hidden="true"></span><${Meter} c=${c}/>` : null}
        <${ModelMenu} open=${model} close=${() => setModel(false)} anchor=${mBtn}/>
      </span>`}
    </div>
    <div class="chat-head__right">
      <span class="anchor">
        <button type="button" ref=${oBtn} class="icon-btn" aria-label="Chat options" title="Chat options" aria-haspopup="menu"
          aria-expanded=${String(opts)} onClick=${() => setOpts(!opts)}><${Icon} name="ellipsis"/></button>
        <${Menu} open=${opts} onClose=${() => setOpts(false)} anchor=${oBtn} label="Chat options" width=${250}>
          <${ChatMenuItems} c=${S.current} close=${() => { setOpts(false); if (oBtn.current) oBtn.current.focus(); }}/>
        <//>
      </span>
    </div>
  </header>`;
}

// ------------------------------------------------------------------ messages
function UserMsg({m, i}) {
  const [copied, setCopied] = useState(false);
  const copy = () => { copyText(m.text, true); setCopied(true); setTimeout(() => setCopied(false), 1500); };
  return html`<div class="you" data-id=${m.id}>
    ${(m.files || []).length || (m.images || []).length ? html`<div class="you__files">
      ${(m.files || []).map((f) => html`<span class="chip"><${Icon} name="attach" sm/>${f.name}</span>`)}
      ${(m.images || []).map((im) => im.url ? (im.kind === "video" ? html`<video src=${im.url} controls preload="metadata" aria-label=${im.name || "video"}></video>`
                                                                     : html`<img src=${im.url} alt=${im.name || "picture"}/>`)
                                            : html`<span class="chip"><${Icon} name="image" sm/>${im.name || "picture"}</span>`)}</div>` : null}
    ${m.text ? html`<div class="you__bubble">${m.text}</div>` : null}
    <div class="you__actions"><span class="you__time">${m.time ? timeStr(m.time) : ""}</span>
      <button type="button" class="icon-btn icon-btn--sm" aria-label="Edit and send again" title="Edit" onClick=${() => editMessage(i)}><${Icon} name="edit" sm/></button>
      <button type="button" class="icon-btn icon-btn--sm" aria-label="Copy" title="Copy" onClick=${copy}><${Icon} name=${copied ? "check" : "copy"} sm/></button>
    </div></div>`;
}

// the answer's text with the tool blocks it called while writing it, where it called them (those it called while it
// thought are in its reasoning's trace: trace.js)
function answerHtml(m, streaming) {
  const tools = (m.tools || []).map((t, k) => [t, k]).filter(([t]) => !inTrace(m, t));
  if (!tools.length) return streaming ? streamingMarkdown(m) : markdown(m.text || "");
  let out = "", pos = 0;
  for (const [t, k] of tools) {
    const at = Math.min(Math.max(t.at || 0, pos), m.text.length);
    if (at > pos) out += markdown(m.text.slice(pos, at));
    pos = at;
    out += `<div class="tool-solo">${toolHtml(t, k)}</div>`;
  }
  return out + markdown(m.text.slice(pos), streaming);
}
// the numbers of the parts of an answer being written, "<b>698</b> tokens · <b>44</b> tok/s": the figures in mono, the
// units a tone lower
const numsHtml = (text) => text.split(" · ").map((p) => {
  const x = /^([\d.,\s]+[KM]?)\s+(.*)$/.exec(p);
  return x ? `<span class="nu"><b>${esc(x[1])}</b> ${esc(x[2])}</span>` : `<span class="nu">${esc(p)}</span>`;
}).join(`<i class="sep" aria-hidden="true"></i>`);

// An answer: painted in place (it repaints up to every frame while it streams), not re-rendered by the page
class Answer extends Component {
  constructor() {
    super();
    this.sig = "";
    this.paint = () => this.update(this.props, true);
    // the reasoning's box: open it, close it, hide the live steps, open a folded run - and the keyboard follows
    this.onThink = (e) => {
      const to = traceClick(e, this.props.m, this.det);
      if (to === null && !e.target.closest("[data-run]")) return;
      this.paint();
      const f = to && this.det.querySelector(to);
      if (f) f.focus({preventScroll: true});
    };
    // the error's buttons: Try again (a lost connection is taken up again; anything else asks again), Copy error
    this.onBody = (e) => {
      const b = e.target.closest("[data-a]");
      if (!b) return;
      const m = this.props.m;
      if (b.dataset.a === "copy-error") copyText(m.error || "", true);
      else if (b.dataset.a === "retry") { if (m.lost && m.pending && m.job) resumePending(true); else regenerate(); }
    };
    // the answer's numbers on its bar, as Lumo: hovered or focused, their details open above them, or below when the
    // chat has no room above
    this.place = () => {
      const el = this.speedEl, pop = el && el.querySelector(".speed-details"), sc = chatView.el;
      if (!pop || !sc) return;
      const room = el.getBoundingClientRect().top - sc.getBoundingClientRect().top;
      el.classList.toggle("below", room < pop.offsetHeight + 12);
    };
    this.copy = () => {
      copyText(this.props.m.text, true);
      const use = this.base.querySelector("[data-a=copy] use");
      use.setAttribute("href", `${SPRITE}#i-check`);
      setTimeout(() => use.setAttribute("href", `${SPRITE}#i-copy`), 1500);
    };
  }
  componentDidMount() { painters.set(this.props.m, this.paint); this.update(this.props, true); }
  componentWillUnmount() {
    if (painters.get(this.props.m) === this.paint) painters.delete(this.props.m);
    clearInterval(this.clock);
  }
  shouldComponentUpdate(np) {
    if (np.m !== this.props.m) return true;
    this.update(np, false);
    return false;
  }
  componentDidUpdate(pp) {
    if (pp.m === this.props.m) return;
    if (painters.get(pp.m) === this.paint) painters.delete(pp.m);
    painters.set(this.props.m, this.paint);
    this.update(this.props, true);
  }
  update({m, last}, force) {
    if (!this.base) return;
    const streaming = !!S.busy && S.busy.msg === m;
    // (while it streams, its clock ticks on between tokens: a tool running, the prompt being read)
    if (streaming && !this.clock) this.clock = setInterval(() => this.paint(), 500);
    if (!streaming && this.clock) { clearInterval(this.clock); this.clock = null; }
    const live = (S.metrics && S.metrics.live) || {};
    const sig = [m.text.length, (m.reasoning || "").length, (m.tools || []).map((t) => `${t.state}${t.open ? 1 : 0}${t.result != null ? 1 : 0}`).join(),
                 m.error, m.meta, m.stopped, streaming, last, !!S.busy, P.show,
                 streaming ? `${Math.floor(performance.now() / 250)}${live.prompt_read}` : ""].join("|");
    if (!force && sig === this.sig) return;
    this.sig = sig;
    // the reasoning: a card while it thinks, then a capsule that opens to its trace (trace.js)
    const lv = LEVELS.find((l) => l.id === m.level);
    const tok = streaming ? thinkTokens(m) : null;
    const state = paintTrace(this.det, m, {
      streaming, show: P.show, level: lv && lv.id !== "none" ? lv : null,
      live: tok && {tokens: tok.n, rate: tok.rate, secs: m._th0 ? (performance.now() - m._th0) / 1000 : null},
      reading: streaming && live.state === "reading" ? {tokens: live.prompt_total || live.prompt_tokens,
        pct: live.prompt_total ? (100 * (live.prompt_read || 0)) / live.prompt_total : null} : null});
    const body = this.body;
    const thinking = state === "live" || state === "wait";
    let html = !m.text && streaming && thinking ? "" : answerHtml(m, streaming);
    // an answer stopped, or cut off, before its text says so - and an error goes under what was written, not over it
    if (m.stopped && !m.text && !m.error) {
      html += `<p class="answer__note">${m.reasoning ? "Stopped while thinking. Nothing was written." : "Stopped before it wrote anything."}</p>`;
    }
    if (m.error) html += errorHtml(m, last && !S.busy);
    patchHtml(body, html);
    body.classList.toggle("is-streaming", streaming && !!m.text);
    // as Lumo: "Writing · 698 tokens · 44 tok/s" under the answer being written
    const ls = streaming && !m.error && m.text ? liveSpeed(m) : null, line = this.liveEl;
    line.hidden = !ls;
    if (ls && line._t !== ls) { line._t = ls; line.lastChild.innerHTML = numsHtml(ls); }
    const acts = this.acts;
    // (a stop stays in sight - on the reasoning's capsule when there is one -, and so does the tool rounds' limit; the
    //  numbers go on the bar, their details on hover)
    acts.querySelector(".answer__meta").textContent = streaming ? "" :
      m.limit ? `Stopped at the limit of ${m.limit} tool rounds` : m.stopped && m.text ? "Stopped" : "";
    const sp = streaming ? null : speedView(m), el = this.speedEl;
    el.hidden = !sp;
    const key = sp ? JSON.stringify(sp) : "";
    if (sp && el.dataset.key !== key) {
      el.dataset.key = key;
      el.firstChild.innerHTML = `<svg class="st-icon st-icon--sm" aria-hidden="true"><use href="${SPRITE}#i-bolt"/></svg>${numsHtml(sp.text)}`;
      el.lastChild.replaceChildren(...sp.rows.map((r) => {
        if (!r) { const d = document.createElement("div"); d.className = "speed-rule"; return d; }
        const d = document.createElement("div"), a = document.createElement("span"), b = document.createElement("span");
        d.className = "speed-row";
        a.textContent = r[0];
        b.textContent = r[1];
        b.className = "num";
        d.append(a, b);
        return d;
      }));
    }
    acts.querySelector("[data-a=copy]").hidden = streaming || !m.text;
    // (the last answer only, when nothing runs - and not under an error, which has its own Try again)
    acts.querySelector("[data-a=regen]").hidden = streaming || !!S.busy || !last || !!m.error;
    acts.hidden = streaming;
  }
  render() {
    return html`<article class="answer" data-id=${this.props.m.id}>
      <div class="think" hidden ref=${(e) => { this.det = e; }} onClick=${this.onThink}></div>
      <div class="answer__body prose" ref=${(e) => { this.body = e; }} onClick=${this.onBody}></div>
      <div class="reply-speed live" hidden ref=${(e) => { this.liveEl = e; }}><span class="spin" aria-hidden="true"></span><span class="reply-speed__word">Writing</span><span class="reply-speed__nums num"></span></div>
      <div class="answer__actions" ref=${(e) => { this.acts = e; }}>
        <button type="button" class="icon-btn icon-btn--sm" data-a="copy" aria-label="Copy the answer" title="Copy" onClick=${this.copy}><${Icon} name="copy" sm/></button>
        <button type="button" class="icon-btn icon-btn--sm" data-a="regen" aria-label="Write this answer again" title="Regenerate" onClick=${regenerate}><${Icon} name="refresh" sm/></button>
        <span class="msg-speed num" tabIndex="0" hidden ref=${(e) => { this.speedEl = e; }} onMouseEnter=${this.place} onFocus=${this.place}><span
          class="msg-speed-text"></span><div class="speed-details" role="tooltip"></div></span>
        <span class="answer__meta"></span></div>
    </article>`;
  }
}

// ------------------------------------------------------------------ an answer's tokens and speed, as Lumo shows them
const tokensText = (n) => `${fmt(Math.round(n))} tokens`;
// "44 tok/s" (a decimal under 10), or null while it would mean nothing (under half a second, a single token)
function rateText(sp) {
  const r = sp.rate || (sp.secs >= 0.5 && sp.tokens >= 2 ? sp.tokens / sp.secs : null);
  return r ? `${fmt(r, r < 10 ? 1 : 0)} tok/s` : null;
}
// the answer being written: its tokens so far (the engine's count when it is the one answer running, else the stream's)
// and how fast - the engine's live rate, else the tokens over the time since the first; null before the first token
function liveSpeed(m) {
  const live = (S.metrics && S.metrics.live) || {}, one = live.state === "generating" && (live.active || 1) === 1;
  const n = one && live.generated ? Math.max(live.generated, m._n || 0) : m._n;
  if (!n) return null;
  const secs = m._t0 ? (performance.now() - m._t0) / 1000 : 0;
  const rate = rateText({tokens: n, secs, rate: one ? live.tok_s : null});
  return rate ? `${tokensText(n)} · ${rate}` : tokensText(n);
}
// the reasoning being written: its tokens so far (the engine's count while it is the one answer running and nothing
// else is written yet, else the stream's) and how fast - for the live card
function thinkTokens(m) {
  const live = (S.metrics && S.metrics.live) || {}, one = live.state === "generating" && (live.active || 1) === 1;
  const n = one && live.generated && !m.text ? Math.max(live.generated, m._nr || 0) : m._nr;
  if (!n) return null;
  const secs = m._t0 ? (performance.now() - m._t0) / 1000 : 0;
  return {n, rate: secs >= 0.5 && n >= 2 ? (one && live.tok_s) || n / secs : null};
}
// what the bar shows ("698 tokens · 44 tok/s") and the rows of its details: the reasoning and the answer, the speed;
// then the question read and the whole turn's time, under a rule. An answer saved before keeps its old line.
export function speedView(m) {
  const sp = m.speed;
  if (!sp) {
    const parts = (m.meta || "").split(" · ").filter((t) => t && !/^stopped/i.test(t));
    if (!parts.length || !/tokens$/.test(parts[0])) return null;
    const head = parts[1] && /tok\/s$/.test(parts[1]) ? 2 : 1;
    const rest = parts.slice(head).map((t) => [t[0].toUpperCase() + t.slice(1), ""]);
    return {text: parts.slice(0, head).join(" · "), rows: rest.length ? rest : [["Answer", parts[0]]]};
  }
  const rate = rateText(sp), reasoning = Math.min(sp.reasoning || 0, sp.tokens);
  const read = sp.promptSecs > 0 ? (sp.promptTokens != null ? `${tokensText(sp.promptTokens)} · ${secondsText(sp.promptSecs)}`
                                                              : secondsText(sp.promptSecs)) : null;
  const ran = (m.tools || []).filter((t) => t.state === "done" || t.state === "error").length;
  const first = [reasoning > 0 ? ["Reasoning", tokensText(reasoning)] : null, ["Answer", tokensText(sp.tokens - reasoning)],
                 rate ? ["Speed", rate] : null];
  const second = [read ? ["Reading the question", read] : null, ran ? ["Tool calls", fmt(ran)] : null,
                  sp.totalSecs > 0 ? ["Total time", secondsText(sp.totalSecs)] : null];
  const rule = second.some(Boolean) ? [0] : [];
  return {text: rate ? `${tokensText(sp.tokens)} · ${rate}` : tokensText(sp.tokens),
          rows: [...first.filter(Boolean), ...rule.map(() => null), ...second.filter(Boolean)]};
}

function Thread() {
  const ms = S.current.messages;
  // a tool block: its open state lives in the message (the answer is rebuilt while it streams), so the click sets it
  const click = (e) => {
    onCodeClick(e);
    const sum = e.target.closest(".tool > summary");
    if (!sum) return;
    e.preventDefault();
    const id = sum.closest(".answer").dataset.id, m = ms.find((x) => x.id === id);
    const t = m && m.tools && m.tools[+sum.parentElement.dataset.tool];
    if (!t) return;
    t.open = !t.open;
    const f = painters.get(m);
    if (f) f();
  };
  return html`<div class="thread" onClick=${click}>
    ${ms.map((m, i) => m.role === "user" ? html`<${UserMsg} key=${m.id} m=${m} i=${i}/>`
                                          : html`<${Answer} key=${m.id} m=${m} last=${i === ms.length - 1} busy=${!!S.busy}/>`)}
  </div>`;
}

// ------------------------------------------------------------------ the message box
let measureCtx = null;
function textWidth(t, el) {
  measureCtx = measureCtx || document.createElement("canvas").getContext("2d");
  const cs = getComputedStyle(el);
  measureCtx.font = `${cs.fontWeight} ${cs.fontSize} ${cs.fontFamily}`;
  return measureCtx.measureText(t).width;
}

// the thinking level: the chip opens a small panel over it - the model's own levels side by side, a pill on the one set
// (that one only, state.js' thinkPill: a fill up to it read as every level before it chosen too), and a line on what it
// does.  A tap, a click or a drag along the levels sets another (one slider: the arrow keys, Home and End too); Escape
// or a click outside closes it.  It opens above the box, below it when the chat has no room above (a new chat's box, high on a short
// screen); on a phone it spans the box.
const LEVEL_LINE = {none: "No thinking first: the fastest.", low: "Enough for simple questions, and quick.",
                    medium: "A balance between speed and care.", high: "Careful, at a fair speed.",
                    xhigh: "Checks its assumptions and alternatives: the most thorough, and the slowest."};
function ThinkPanel({open, close, anchor, box}) {
  const ref = useRef(null), track = useRef(null), dragging = useRef(false);
  const [place, setPlace] = useState(null);
  useDismiss(open, close, ref, anchor);
  useLayoutEffect(() => {
    if (!open || !ref.current || !box.current || !anchor.current) { setPlace(null); return; }
    const b = box.current.getBoundingClientRect(), a = anchor.current.getBoundingClientRect(), h = ref.current.offsetHeight;
    const sc = box.current.closest(".chat__scroll") || box.current.closest(".chat"), s = sc ? sc.getBoundingClientRect() : {top: 0, bottom: innerHeight};
    const above = b.top - Math.max(s.top, 0), below = Math.min(s.bottom, innerHeight) - b.bottom;
    setPlace({below: above < h + 16 && below > above, right: Math.max(0, Math.round(b.right - a.right))});
  }, [open]);
  useEffect(() => { if (place && track.current) track.current.focus({preventScroll: true}); }, [!!place]);
  if (!open) return null;
  const level = thinkingOf(), pill = thinkPill(level), n = pill.n, li = pill.i, lv = LEVELS[li];
  const titles = thinkTitles();
  const set = (i) => { const l = LEVELS[Math.min(n - 1, Math.max(0, i))]; if (l.id !== thinkingOf()) setThinking(l.id); };
  const from = (x) => { const r = track.current.getBoundingClientRect(); return Math.floor(((x - r.left) / r.width) * n); };
  const down = (e) => { dragging.current = true; e.currentTarget.setPointerCapture(e.pointerId); set(from(e.clientX)); };
  const move = (e) => { if (dragging.current) set(from(e.clientX)); };
  const up = () => { dragging.current = false; };
  const keys = (e) => {
    const to = {ArrowRight: li + 1, ArrowUp: li + 1, ArrowLeft: li - 1, ArrowDown: li - 1, Home: 0, End: n - 1}[e.key];
    if (to == null) return;
    e.preventDefault();
    set(to);
  };
  const style = `--n:${n};${place && !isPhone() ? `--right:${place.right}px` : ""}${place ? "" : ";visibility:hidden"}`;
  return html`<div ref=${ref} class=${`think-pop${place && place.below ? " is-below" : ""}`} style=${style} role="dialog" aria-label="Thinking level">
    <div class="think-pop__head"><b>Thinking</b><span>For this chat</span></div>
    <div ref=${track} class="think-pop__track" role="slider" tabIndex="0" aria-label="Thinking level, for this chat" aria-valuemin="0"
      aria-valuemax=${n - 1} aria-valuenow=${li} aria-valuetext=${`${lv.name}: ${lv.desc}`}
      style=${`--i:${li}`} onPointerDown=${down} onPointerMove=${move} onPointerUp=${up} onPointerCancel=${up} onKeyDown=${keys}>
      <span class="think-pop__pill"></span>
      ${LEVELS.map((l, i) => html`<span class=${`think-pop__seg${i === li ? " is-sel" : ""}`} title=${titles[l.id]}>${l.name}</span>`)}
    </div>
    <p class="think-pop__line"><${Gauge} level=${level}/><span><b>${lv.desc}.</b> ${LEVEL_LINE[lv.id] || ""}${
      lv.id === DEFAULTS.thinking ? " This model's default." : ""}</span></p>
  </div>`;
}

function PlusMenu({open, close, anchor, pickFiles}) {
  const servers = (S.mcp.servers || []).length;
  return html`<${Menu} open=${open} onClose=${close} anchor=${anchor} label="Add" align="left" width=${270} cls="plus-menu" prefer="up">
    <${MenuItem} icon="attach" label="Select file" onClick=${() => { close(); pickFiles(); }}/>
    ${servers ? html`<${MenuSep}/>
      <button type="button" role="menuitemcheckbox" aria-checked=${String(P.mcp !== false)} class="menu__item"
        onClick=${() => savePrefs({mcp: P.mcp === false})}>
        <${Icon} name="tool" sm/><span class="menu__label">MCP tools<span class="menu__hint">${S.mcp.tools ? `${fmt(S.mcp.tools)} tools the model may call` : "no server connected yet"}</span></span>
        <span class="switch switch--sm" aria-hidden="true" data-on=${String(P.mcp !== false)}><span class="switch__knob"></span></span></button>` : null}
  <//>`;
}

// an attachment as a card: its type (a picture: itself) and its size, a table's rows - all read from what is attached
// (a file the server read, a PDF: the size of its text, not of the file)
const bytes = (n) => (n < 1024 ? `${fmt(n)} B` : n < 1048576 ? `${fmt(n / 1024, n < 10240 ? 1 : 0)} KB` : `${fmt(n / 1048576, 1)} MB`);
const TEXT_EXT = /^(txt|md|csv|tsv|json|jsonl|ya?ml|toml|xml|html?|css|js|mjs|ts|tsx|jsx|py|rb|go|rs|c|h|cc|cpp|hpp|java|kt|cs|php|sh|sql|log|ini|cfg|conf|env|tex|r|swift|lua|pl)$/;
const attInfo = new WeakMap();
function attachInfo(a) {
  let i = attInfo.get(a);
  if (i) return i;
  const ext = ((a.name || "").match(/\.([a-z0-9]{1,5})(?:$| · )/i) || [])[1] || "";
  if (a.kind === "file") {
    const size = new TextEncoder().encode(a.text || "").length, lines = (a.text || "").split("\n").filter((l) => l.trim()).length;
    const text = TEXT_EXT.test(ext.toLowerCase());
    i = {badge: (ext || "txt").toUpperCase(), meta: [text ? bytes(size) : `${bytes(size)} of text`,
                                                    /^(csv|tsv)$/i.test(ext) && lines ? `${fmt(lines)} rows` : null].filter(Boolean).join(" · ")};
  } else {
    const m = /^data:([^;,]+)[^,]*,/.exec(a.url || ""), size = m ? Math.floor(((a.url.length - m[0].length) * 3) / 4) : 0;
    const type = m ? m[1].split("/")[1].replace(/^(x-|vnd\.).*/, "").replace("jpeg", "jpg").replace("svg+xml", "svg").toUpperCase() : "";
    i = {badge: type || (a.kind === "video" ? "VIDEO" : "IMAGE"), meta: [type || null, size ? bytes(size) : null].filter(Boolean).join(" · ") || (a.kind === "video" ? "Video" : "Picture")};
  }
  attInfo.set(a, i);
  return i;
}
function FileCard({a, i}) {
  const info = attachInfo(a);
  return html`<span class="file-card">
    ${a.kind === "image" && a.url ? html`<img class="file-card__thumb" src=${a.url} alt=""/>`
      : a.kind === "video" ? html`<span class="file-card__badge"><${Icon} name="image" sm/></span>`
      : html`<span class="file-card__badge">${info.badge.slice(0, 4)}</span>`}
    <span class="file-card__text"><b title=${a.name}>${a.name}</b><small class="num">${info.meta}</small></span>
    <button type="button" class="file-card__x" aria-label=${`Remove ${a.name}`} title="Remove" onClick=${() => removeAttachment(i)}><${Icon} name="close" sm/></button>
  </span>`;
}

// a new chat's box has the model on top of it, one object: who answers (its state, context, images, the last answer's
// speed), and Switch model.  Narrow (a phone), its name over a line of the facts.
function ModelStrip() {
  const h = S.health || {}, s = modelState(), tok = lastSpeed();
  const name = h.model_label || modelName(h.model) || "The model";
  return html`<div class="cstrip" role="group" aria-label="The model">
    <${ModelLogo} model=${h.model} size=${36} cls="cstrip__logo"/>
    <span class="cstrip__text">
      <b class="cstrip__name" title=${h.model || ""}>${name}</b>
      <span class="cstrip__line" role="status"><${StateBadge} s=${s}/>
        ${h.max_context || tok || h.model ? html`<span class="cstrip__facts num">
          ${h.max_context ? html`<span class="cstrip__fact"><b>${ctxfmt(h.max_context)}</b><span class="cstrip__wide"> context</span></span>` : null}
          ${h.model ? html`<span class="cstrip__fact cstrip__wide">Images <b>${h.images ? "on" : "off"}</b></span>` : null}
          ${tok ? html`<span class="cstrip__fact" title="The last answer's speed"><b>${fmt(tok, tok < 10 ? 1 : 0)}</b> tok/s</span>` : null}
        </span>` : null}</span>
    </span>
    <button type="button" class="cstrip__switch" onClick=${() => showView("models")} aria-label="Switch model">
      <${Icon} name="swap" sm/><span>Switch<span class="cstrip__wide"> model</span></span></button>
  </div>`;
}

// strip: a new chat's box (the model on top, the text over its buttons)
function Composer({strip}) {
  const ta = useRef(null), box = useRef(null), file = useRef(null), plusBtn = useRef(null), thinkBtn = useRef(null);
  const [tall, setTall] = useState(false), [plus, setPlus] = useState(false), [think, setThink] = useState(false);
  const compactW = useRef(0);
  const text = S.draft;
  const mine = S.busy && S.busy.chat === S.current;
  const canSend = (text.trim() || S.attachments.length) && !S.busy && !S.reload;
  useLayoutEffect(() => {
    const t = ta.current;
    if (!t) return;
    if (!tall) compactW.current = t.clientWidth - 8;
    // (tall: files, a second line, a text wider than the field - or a field too narrow for its placeholder)
    const need = !!strip || S.attachments.length > 0 || text.includes("\n") ||
      (!!text && textWidth(text, t) > compactW.current) || compactW.current < 120;
    if (need !== tall) { setTall(need); return; }
    t.style.height = "auto";
    t.style.height = `${Math.min(t.scrollHeight, Math.round(innerHeight * 0.4))}px`;
  }, [text, S.attachments.length, tall, strip]);   // (not on every repaint: the chat below must not jump while it streams)
  const keydown = (e) => {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing && e.keyCode !== 229 && !coarse()) { e.preventDefault(); send(); }
  };
  const paste = (e) => {
    if (!S.health.images) return;
    const files = [...((e.clipboardData || {}).files || [])].filter((f) => f.type.startsWith("image/"));
    if (files.length) { e.preventDefault(); addFiles(files); }
  };
  const level = thinkingOf(), lv = LEVELS.find((l) => l.id === level) || LEVELS[0];
  return html`<div class="composer-wrap">
    ${S.editIndex != null ? html`<div class="edit-bar"><${Icon} name="edit" sm/><span>Editing a message: sending it replaces the answers after it.</span>
      <button type="button" class="btn btn--secondary btn--sm" onClick=${() => cancelEdit()}>Cancel</button></div>` : null}
    <form ref=${box} class=${`composer${tall ? " is-tall" : ""}${strip ? " has-strip" : ""}`} onSubmit=${(e) => { e.preventDefault(); send(); }}>
      ${strip ? html`<${ModelStrip}/>` : null}
      ${S.attachments.length ? html`<div class="composer__files">${S.attachments.map((a, i) => html`<${FileCard} a=${a} i=${i}/>`)}</div>` : null}
      <span class="anchor composer__plus">
        <button type="button" ref=${plusBtn} class="composer__btn" aria-label="Add files, images and tools" title="Add files, images and tools"
          aria-haspopup="menu" aria-expanded=${String(plus)} onClick=${() => setPlus(!plus)}><${Icon} name="plus"/></button>
        <${PlusMenu} open=${plus} close=${() => setPlus(false)} anchor=${plusBtn} pickFiles=${() => file.current.click()}/>
      </span>
      <input type="file" ref=${file} multiple hidden onChange=${(e) => { addFiles(e.target.files); e.target.value = ""; focusInput(); }}/>
      <textarea id="composer-input" ref=${ta} class="composer__input" rows="1" placeholder="Ask anything" aria-label="Ask anything"
        value=${text} onInput=${(e) => { S.draft = e.target.value; emit(); updateCtxMeter(); }} onKeyDown=${keydown} onPaste=${paste}></textarea>
      <div class="composer__tools">
        <button type="button" ref=${thinkBtn} class=${`think-chip${think ? " is-open" : ""}`} aria-haspopup="dialog" aria-expanded=${String(think)}
          aria-label=${`Thinking: ${lv.name}. Change it`} title="How long the model thinks" onClick=${() => setThink(!think)}>
          <${Gauge} level=${level}/><span class="think-chip__word">Thinking</span><b>${lv.name}</b></button>
        ${mine ? html`<button type="button" class="send send--stop" aria-label="Stop the answer (Esc)" title="Stop (Esc)" onClick=${stopAnswer}>
                   <svg viewBox="0 0 24 24" aria-hidden="true"><rect x="7" y="7" width="10" height="10" rx="2" fill="currentColor"/></svg></button>`
               : html`<button type="submit" class="send" aria-label="Send" title="Send (Enter)" disabled=${!canSend}><${Icon} name="arrow-up"/></button>`}
      </div>
      <${ThinkPanel} open=${think} close=${() => setThink(false)} anchor=${thinkBtn} box=${box}/>
    </form>
    ${strip && !isPhone() ? null : html`<p class="composer-note">${note()}</p>`}
  </div>`;
}
function note() {
  if (S.hint) return S.hint;
  if (S.busy && S.busy.chat !== S.current) return "An answer is being written in another chat.";
  const mcp = S.health.mcp_tools && mcpOn();
  if (remote) return mcp ? "Runs on your PC. MCP tools you turned on can reach the web." : "Runs on your PC.";
  return mcp ? "Runs on this machine. Nothing leaves it, unless an MCP tool you turned on reaches the web." : "Runs on this machine. Nothing leaves it.";
}

// ------------------------------------------------------------------ a new chat: the model and the box, ideas
// ideas to start from: a tile each, what it asks for and a line of detail
const IDEAS = [
  {icon: "box", label: "A three.js scene in one HTML file", detail: "A lit crystal, slowly turning",
   q: "Write a single-file HTML page with a three.js scene: a slowly rotating, softly lit crystal on a dark background, with orbit controls."},
  {icon: "code", label: "Explain and improve some code", detail: "Step by step, then two fixes",
   q: "Explain step by step what this code does, then suggest two improvements:\n\n```\n\n```"},
  {icon: "tool", label: "Plan and write a small tool", detail: "Rename photos by the date taken",
   q: "Plan a small Python command-line tool that renames photos by the date they were taken. List the steps, then write it."},
  {icon: "thinking", label: "Explain a topic clearly", detail: "Mixture of experts, in five paragraphs",
   q: "Summarize the key ideas of mixture-of-experts language models for a curious engineer, in five short paragraphs."},
];
// (Turbo's coding ideas, turbo-core.js: their lines of detail)
const CODING_DETAIL = {"Write a Python function": "Merge overlapping intervals, with tests", "Fix a bug": "A median wrong for even lengths",
                       "A three.js scene in one HTML file": "A lit crystal, slowly turning", "Explain and improve some code": "Step by step, then two fixes"};
const useIdea = (q) => { S.draft = q; emit(); updateCtxMeter(); focusInput(); };

// a new chat: what are we building, the box with the model on top, and ideas to start from (a phone: the box stays at
// the bottom, by the thumb)
function Greeting({phone}) {
  return html`<div class=${`greeting${phone ? " greeting--phone" : ""}`}>
    <h1>What are we building today?</h1>
    ${phone ? null : html`<${Composer} strip/>`}
    <div class="ideas" role="list" aria-label="Ideas to start with">
      ${(S.turbo && S.turbo.on ? CODING_IDEAS : IDEAS).map((it) => html`<div role="listitem"><button type="button" class="idea" onClick=${() => useIdea(it.q)}>
        <span class="idea__icon"><${Icon} name=${it.icon}/></span><span class="idea__text"><b>${it.label}</b>${
          (it.detail || CODING_DETAIL[it.label]) ? html`<small>${it.detail || CODING_DETAIL[it.label]}</small>` : null}</span></button></div>`)}
    </div>
  </div>`;
}

// ------------------------------------------------------------------ the page
export function ChatPage() {
  const scroller = useRef(null);
  const [jump, setJump] = useState(false), [drop, setDrop] = useState(false);
  const empty = !S.current.messages.length && S.editIndex == null;
  const phone = isPhone();
  useEffect(() => {
    const s = scroller.current;
    chatView.el = s;
    // (the arrow: whenever the chat does not follow and the end is out of sight)
    chatView.onJump = () => setJump(!!s && S.current.messages.length > 0
      && s.scrollHeight - s.scrollTop - s.clientHeight > (chatView.follow && !chatView.held ? 120 : 8));
    return () => { if (chatView.el === s) chatView.el = null; };
  });
  useEffect(() => { scrollDown(true); }, [S.current]);
  // the chat follows a streaming answer down until its reader takes over - a wheel or a swipe up, or a finger (or the
  // mouse button) held on it - and again once they are back at the end or press the arrow.  (Only the reader's own
  // input stops it: a smooth scroll's first small steps used to count as "still at the end" and pulled it back down.)
  useEffect(() => {
    const s = scroller.current, gap = () => s.scrollHeight - s.scrollTop - s.clientHeight;
    const jump = () => { if (chatView.onJump) chatView.onJump(); };
    let downAt = 0, downTop = 0;
    const hold = () => { chatView.held = true; downAt = performance.now(); downTop = s.scrollTop; jump(); };
    const release = () => {
      if (!chatView.held) return;
      chatView.held = false;
      const tap = performance.now() - downAt < 350 && Math.abs(s.scrollTop - downTop) < 4;   // (a tap on a button)
      if (gap() < 8 || (tap && chatView.follow)) scrollDown(true);
      else { chatView.follow = false; jump(); }
    };
    const wheel = (e) => { if (e.deltaY < 0) { chatView.follow = false; jump(); } };
    const opts = {passive: true}, ends = ["touchend", "touchcancel", "mouseup"];
    s.addEventListener("wheel", wheel, opts);
    s.addEventListener("touchstart", hold, opts);
    s.addEventListener("mousedown", hold, opts);
    for (const t of ends) addEventListener(t, release, opts);
    return () => {
      s.removeEventListener("wheel", wheel, opts);
      s.removeEventListener("touchstart", hold, opts);
      s.removeEventListener("mousedown", hold, opts);
      for (const t of ends) removeEventListener(t, release, opts);
      chatView.held = false;
    };
  }, []);
  const onScroll = () => {
    const s = scroller.current, gap = s.scrollHeight - s.scrollTop - s.clientHeight;
    if (s.scrollTop < chatView.lastTop - 2 && gap >= 8) chatView.follow = false;             // moved up: keys, scrollbar
    else if (s.scrollTop > chatView.lastTop && gap < 8 && !chatView.held) chatView.follow = true;   // back down at the end
    chatView.lastTop = s.scrollTop;
    chatView.onJump();
  };
  const files = (e) => [...((e.dataTransfer || {}).types || [])].includes("Files");
  return html`<main class=${`chat${empty ? " chat--empty" : ""}`}
    onDragOver=${(e) => { if (!files(e)) return; e.preventDefault(); setDrop(true); }}
    onDragLeave=${(e) => { if (e.target === e.currentTarget || !e.currentTarget.contains(e.relatedTarget)) setDrop(false); }}
    onDrop=${(e) => { setDrop(false); if (!e.dataTransfer || !e.dataTransfer.files.length) return; e.preventDefault(); addFiles(e.dataTransfer.files); focusInput(); }}>
    <${Header} empty=${empty}/>
    <div class="chat__scroll" ref=${scroller} onScroll=${onScroll}>
      ${empty ? html`<${Greeting} phone=${phone}/>` : html`<${Thread}/>`}
    </div>
    ${empty && !phone ? html`<p class="composer-note composer-note--foot">${note()}</p>` : html`<div class="chat__dock">
      ${jump && !empty ? html`<button type="button" class="jump" onClick=${() => scrollDown(true)} aria-label="Scroll to the latest">
        <${Icon} name="arrow-down" sm/></button>` : null}<${Composer} strip=${empty}/></div>`}
    ${drop ? html`<div class="drop" aria-hidden="true"><${Icon} name="attach" lg/><span>Drop files${S.health.images ? " or images" : ""} to attach them</span></div>` : null}
  </main>`;
}
