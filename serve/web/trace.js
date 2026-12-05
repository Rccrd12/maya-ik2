// serve/web/trace.js - an answer's reasoning as a trace: its steps (a paragraph each) on a vertical rail, the MCP tool
// calls it made as square nodes where it made them.  While the model thinks, a live card: its clock, the step it is on in
// full and the last one or two as single lines - never the whole list, which runs to hundreds of steps on a long think.
// Afterwards a capsule: "Thought for 4 min", at most 8 marks standing for the whole reasoning (a square at a tool call),
// and the true numbers; opened, the trace - its first and last steps, each tool call with the steps around it, and the
// runs in between folded into one row that opens a slice at a time.  Painted in place (chat-view.js' Answer), its rows
// kept and patched by key: a frame of a live answer touches a text node or two, not the list.
import {SPRITE, esc, fmt} from "./lib.js";

const ico = (name, cls = "") => `<svg class="st-icon st-icon--sm${cls ? ` ${cls}` : ""}" aria-hidden="true"><use href="${SPRITE}#i-${name}"/></svg>`;
// a count as the trace says it: 940, 12.4K, 312K
export const ktok = (n) => n < 1000 ? fmt(n) : `${fmt(n / 1000, n < 100000 ? 1 : 0)}K`;
// "1.2 s", "48 s", "4 min 12 s": tenths under ten seconds
export function secondsText(secs) {
  if (secs < 60) return `${fmt(secs, secs < 10 ? 1 : 0)} s`;
  const m = Math.floor(Math.round(secs) / 60), s = Math.round(secs) % 60;
  return m >= 60 ? `${Math.floor(m / 60)} h ${m % 60} min` : s ? `${m} min ${s} s` : `${m} min`;
}
const sentence = (s) => { s = String(s || "").trim(); return s && s[0].toUpperCase() + s.slice(1) + (/[.!?…)]$/.test(s) ? "" : "."); };

// ------------------------------------------------------------------ a tool call (in the trace, or in the answer's text)
// One MCP tool call: its name, server, a one-line preview (its arguments' values) and its state; it opens to the
// arguments and the result as the model read it.  Its body is built only while open: a result can be 20,000 characters.
const STATE = {writing: ["run", "Writing"], running: ["run", "Running"], done: ["ok", ""], error: ["err", "Error"], skipped: ["warn", "Not run"]};
function preview(t) {
  const a = t.arguments;
  if (a && typeof a === "object") {
    const v = Object.values(a).filter((x) => x != null && typeof x !== "object").map(String);
    if (v.length) return v.join(" · ");
  }
  return t.result != null ? t.result : a == null ? "" : JSON.stringify(a);
}
export function toolHtml(t, k) {
  const [tone, label] = STATE[t.state] || ["", t.state];
  const args = t.arguments == null ? "" : JSON.stringify(t.arguments, null, 2);
  let body = "";
  if (t.open) {
    body = `<div class="tool__col"><div class="tool__label">Arguments</div><pre class="tool__pre">${esc(args || "(being written)")}</pre></div>`;
    if (t.result != null) {
      body += `<div class="tool__col"><div class="tool__label">${t.ok ? "Result" : "Error"}${t.chars ? ` · ${fmt(t.chars)} characters` : ""}` +
              `${t.truncated ? ", cut for the model" : ""}</div><pre class="tool__pre">${esc(t.result)}</pre></div>`;
    }
  }
  const ms = t.ms != null && t.state !== "skipped" ? `${fmt(t.ms / 1000, t.ms < 10000 ? 2 : 1)} s` : "";
  const st = tone === "run" ? `<span class="spin" aria-hidden="true"></span>${label}` :
    tone === "ok" ? `${ico("check")}<span class="num">${ms || "Done"}</span>` :
    tone === "err" ? `${ico("error")}${label}${ms ? ` <span class="num">${ms}</span>` : ""}` : label;
  return `<details class="tool" data-tool="${k}" data-state="${esc(t.state)}"${t.open ? " open" : ""}>` +
    `<summary><span class="tool__name" title="${esc(t.name || "")}">${esc(t.tool || t.name || "tool")}</span>` +
    (t.server ? `<span class="tool__server">${esc(t.server)}</span>` : "") +
    `<span class="tool__preview">${esc(preview(t).replace(/\s+/g, " ").slice(0, 200))}</span>` +
    `<span class="tool__st tool__st--${tone}">${st}</span>${ico("chevron", "chev")}</summary>` +
    `<div class="tool__body">${body}</div></details>`;
}
// a tool call made while the model thought (before any of the answer's text) sits in the trace; one made once the answer
// had started stays in the text, where it was made - and so does every call of a model that does not think
export const inTrace = (m, t) => !!m.reasoning && !(t.at > 0);

// ------------------------------------------------------------------ the steps
// The reasoning cut into steps: a paragraph each (a blank line ends one), and a paragraph past 1,200 characters cut at its
// next line break, so a model that never leaves a blank line still reads as steps.  Kept per message and carried on as
// the reasoning grows: only the paragraph being written is scanned again.
const CUT = 1200, CACHE = new WeakMap();
function stepsOf(m) {
  const r = m.reasoning || "";
  let c = CACHE.get(m);
  if (!c || r.length < c.len) CACHE.set(m, c = {len: 0, from: 0, steps: []});
  if (r.length === c.len) return c;
  const close = (a, b) => {
    for (;;) {
      while (a < b && /\s/.test(r[a])) a++;
      let e = b;
      while (e > a && /\s/.test(r[e - 1])) e--;
      if (e <= a) return;
      const nl = e - a > CUT ? r.indexOf("\n", a + CUT) : -1;
      if (nl < 0 || nl >= e) { c.steps.push([a, e]); return; }
      c.steps.push([a, nl]);
      a = nl + 1;
    }
  };
  const re = /\n[ \t]*\n\s*/g;
  re.lastIndex = c.from;
  let x;
  while ((x = re.exec(r))) { close(c.from, x.index); c.from = x.index + x[0].length; }
  // the paragraph still open: its finished part (cut at its line breaks past 1,200 characters) becomes steps too
  for (;;) {
    let a = c.from;
    while (a < r.length && /\s/.test(r[a])) a++;
    const nl = r.length - a > CUT ? r.indexOf("\n", a + CUT) : -1;
    if (nl < 0) break;
    close(a, nl);
    c.from = nl + 1;
  }
  c.len = r.length;
  return c;
}
// the trace's items in order: [kind, ...] - ["s", start, end] a step (the last one open while it streams), ["t", k] a tool
function itemsOf(m) {
  const c = stepsOf(m), r = m.reasoning || "", steps = c.steps.slice();
  let a = c.from;
  while (a < r.length && /\s/.test(r[a])) a++;
  if (a < r.length) steps.push([a, r.length, true]);
  const tools = (m.tools || []).map((t, k) => [t, k]).filter(([t]) => inTrace(m, t));
  const out = [];
  let ti = 0;
  for (const s of steps) {
    while (ti < tools.length && (tools[ti][0].rat || 0) <= s[0]) out.push(["t", tools[ti++][1]]);
    out.push(["s", s[0], s[1], !!s[2]]);
  }
  while (ti < tools.length) out.push(["t", tools[ti++][1]]);
  return out;
}

// ------------------------------------------------------------------ rows, kept by key
// rows: [{key, sig, html, text}] - a row whose key and sig are the same stays as it is (its text node patched if it
// changed), any other is built from its html; then they are put in order
function sync(box, rows) {
  const old = new Map();
  for (const e of box.children) old.set(e.dataset.key, e);
  let prev = null;
  for (const r of rows) {
    let el = old.get(r.key);
    if (!el || el.dataset.sig !== r.sig) {
      const tpl = document.createElement("template");
      tpl.innerHTML = r.html;
      const n = tpl.content.firstElementChild;
      n.dataset.key = r.key;
      n.dataset.sig = r.sig;
      if (el) el.replaceWith(n);
      el = n;
    }
    old.delete(r.key);
    if (r.text != null) {
      const p = el.querySelector(".trace-text");
      if (p.textContent !== r.text) p.textContent = r.text;
    }
    const want = prev ? prev.nextSibling : box.firstChild;
    if (want !== el) box.insertBefore(el, want);
    prev = el;
  }
  for (const e of old.values()) e.remove();
}
const stepRow = (key, cls, text) => ({key, sig: cls, text,
  html: `<div class="trace-row trace-step ${cls}" role="listitem"><span class="trace-node"><i></i></span><div class="trace-text"></div></div>`});
const toolRow = (m, k) => {
  const t = m.tools[k];
  return {key: `t${k}`, sig: `${t.state}${t.open ? 1 : 0}${t.result != null ? 1 : 0}${t.ms}${JSON.stringify(t.arguments || "").length}`,
          html: `<div class="trace-row trace-tool" role="listitem"><span class="trace-node"><span class="trace-sq">${ico("tool")}</span></span>${toolHtml(t, k)}</div>`};
};

// ------------------------------------------------------------------ the marks: the whole reasoning in at most 8 signs
// a dot a step and a coral square a tool call, in order, while they fit; past 8 the reasoning is cut into 8 equal
// stretches by its characters, a dot each, a square where a tool call was made in it - 300 tokens or 30,000, 8 signs
const MARKS = 8;
function barHtml(m) {
  const items = itemsOf(m);
  let marks;
  if (items.length <= MARKS) marks = items.map((x) => x[0] === "t");
  else {
    const len = (m.reasoning || "").length || 1;
    marks = new Array(MARKS).fill(false);
    for (const t of (m.tools || []).filter((t) => inTrace(m, t)))
      marks[Math.min(MARKS - 1, Math.floor((MARKS * Math.max(0, t.rat || 0)) / len))] = true;
  }
  return `<span class="trace-marks" aria-hidden="true">${marks.map((t) => t ? "<b></b>" : "<i></i>").join("")}</span>`;
}

// the thinking level the answer was asked with: Gauge's needle (ui.js), as markup
const NEEDLE = {none: -70, auto: -47, low: -25, medium: 0, high: 25, xhigh: 47, max: 70};
const levelHtml = (lv) => lv ? `<span class="think-lv"><svg class="gauge" viewBox="0 0 24 24" fill="none" stroke="currentColor" ` +
  `stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M3.34 19a10 10 0 1 1 17.32 0"/>` +
  `<path d="M12 14V8.5" transform="rotate(${NEEDLE[lv.id] ?? 25} 12 14)"/></svg>${esc(lv.name)}</span>` : "";

// ------------------------------------------------------------------ the whole of it
// The reader's choices for an answer's reasoning (open, the live card's steps hidden, the runs opened), for this visit
const VIEW = new WeakMap();
export const viewOf = (m) => { let v = VIEW.get(m); if (!v) VIEW.set(m, v = {open: false, hide: null, runs: new Map()}); return v; };
export const RUN_SLICE = 40;          // a folded run opens this many steps at a time

// el: the answer's .think box.  o: {streaming, level ({id, name} or null), live ({tokens, rate, secs} while it thinks),
// reading ({tokens, pct} while the prompt is read), show (P.show: the live card's steps shown by default)}.
// Returns the state it drew: "", "wait", "live", "cap" or "open".
export function paintTrace(el, m, o) {
  const v = viewOf(m), hasTools = (m.tools || []).some((t) => inTrace(m, t));
  const thinking = o.streaming && !m.text && !m.error;
  const state = !m.reasoning && !hasTools ? (thinking && !(m.tools || []).length ? "wait" : "")
    : thinking ? "live" : v.open ? "open" : "cap";
  if (!el._built) {
    el._built = true;
    el.innerHTML = `<button type="button" class="think-cap" aria-expanded="false"></button>` +
      `<div class="think-card"><div class="think-head"></div><div class="trace" role="list"></div></div>`;
  }
  el.hidden = !state;
  el.dataset.state = state;
  if (!state) return state;
  const cap = el.firstChild, card = el.lastChild, head = card.firstChild, rail = card.lastChild;
  const ran = (m.tools || []).filter((t) => inTrace(m, t) && (t.state === "done" || t.state === "error")).length;
  // (the reasoning's tokens: the engine's count once the answer is done, the stream's while it is written)
  const rtok = m.speed && m.speed.reasoning != null ? m.speed.reasoning : o.streaming && m._nr ? m._nr : null;

  if (state === "wait" || state === "cap") {
    let h;
    if (state === "wait") {
      const r = o.reading, nums = r && r.tokens ? `${fmt(r.tokens)} tok${r.pct != null ? ` · ${fmt(r.pct)}%` : ""}` : "";
      h = `<span class="spin" aria-hidden="true"></span><span class="think-cap__title">Reading the prompt</span>` +
          (nums ? `<span class="think-cap__nums num">${nums}</span>` : "");
    } else {
      const secs = m.thinkSecs != null ? secondsText(m.thinkSecs) : null;
      const title = m.stopped && !m.text ? `Stopped${secs ? ` after ${secs}` : ""}` : secs ? `Thought for ${secs}` : "Thoughts";
      const nums = [rtok ? `${ktok(rtok)} tokens` : null, ran ? `${ran} tool${ran > 1 ? "s" : ""}` : null].filter(Boolean).join(" · ");
      h = ico(m.stopped && !m.text ? "stop" : "thinking", "think-cap__ico") + `<span class="think-cap__title">${esc(title)}</span>` +
          barHtml(m) + (nums ? `<span class="think-cap__nums num">${nums}</span>` : "") + ico("chevron", "chev");
    }
    if (cap._h !== h) { cap._h = h; cap.innerHTML = h; }
    cap.classList.toggle("is-wait", state === "wait");
    cap.classList.toggle("is-stopped", state === "cap" && !!m.stopped && !m.text);
    cap.disabled = state === "wait";
    cap.setAttribute("aria-expanded", "false");
    cap.setAttribute("aria-label", state === "wait" ? "Reading the prompt" : `${cap.textContent.trim()}. Show the reasoning`);
    return state;
  }

  // the card: live, or open after the fact
  const items = itemsOf(m), r = m.reasoning;
  let h;
  if (state === "live") {
    const L = o.live || {}, hide = v.hide != null ? v.hide : !o.show;
    const stats = [L.secs != null ? `<span>${fmt(L.secs, L.secs < 10 ? 1 : 0)} <small>s</small></span>` : "",
                   hide && L.tokens ? `<span>${ktok(L.tokens)} <small>tok</small></span>` : "",
                   hide && L.rate ? `<span>${fmt(L.rate, L.rate < 10 ? 1 : 0)} <small>tok/s</small></span>` : ""].join("");
    h = `<span class="think-pulse" aria-hidden="true"></span><span class="think-head__title">Thinking</span>${levelHtml(o.level)}` +
        `<span class="think-head__stats num">${stats}</span>` +
        `<button type="button" class="think-hide" data-think="hide" aria-expanded="${!hide}">${hide ? "Show" : "Hide"}</button>`;
    card.classList.toggle("is-hidden", hide);
  } else {
    const secs = m.thinkSecs != null ? secondsText(m.thinkSecs) : null;
    const rate = m.speed && m.speed.rate;
    const stats = [rtok ? `<span>${fmt(rtok)} <small>tok</small></span>` : "",
                   rate ? `<span>${fmt(rate, rate < 10 ? 1 : 0)} <small>tok/s</small></span>` : ""].join("");
    h = `<button type="button" class="think-head__btn" data-think="close" aria-expanded="true">` +
        ico(m.stopped && !m.text ? "stop" : "thinking", "think-cap__ico") +
        `<span class="think-head__title">${esc(m.stopped && !m.text ? `Stopped${secs ? ` after ${secs}` : ""}` : secs ? `Thought for ${secs}` : "Thoughts")}</span>` +
        barHtml(m) + `<span class="think-head__stats num">${stats}</span>${levelHtml(o.level)}${ico("chevron", "chev")}</button>`;
    card.classList.remove("is-hidden");
  }
  if (head._h !== h) {
    const had = document.activeElement && head.contains(document.activeElement) ? document.activeElement.dataset.think : null;
    head._h = h;
    head.innerHTML = h;
    if (had) { const b = head.querySelector(`[data-think="${had}"]`); if (b) b.focus({preventScroll: true}); }
  }
  card.classList.toggle("is-live", state === "live");
  if (card.classList.contains("is-hidden")) { sync(rail, []); return state; }

  const rows = [];
  if (state === "live") {
    // the step it is on, in full; the one or two before it on a line each; above them, where it is
    const L = o.live || {}, nSteps = items.filter((x) => x[0] === "s").length;
    const shown = items.slice(-3), before = items.length - shown.length;
    rows.push({key: "sum", sig: "sum", text: [`Step ${fmt(Math.max(1, nSteps))}`, L.tokens ? `${ktok(L.tokens)} tokens` : null,
                                              L.rate ? `${fmt(L.rate, L.rate < 10 ? 1 : 0)} tok/s` : null].filter(Boolean).join(" · "),
               html: `<div class="trace-row trace-sum" role="listitem"><span class="trace-node"><i></i></span><div class="trace-text num"></div></div>`});
    if (!before) rows[0].sig = "sum0";
    shown.forEach((x, i) => {
      const isLast = i === shown.length - 1;
      if (x[0] === "t") rows.push(toolRow(m, x[1]));
      else rows.push(stepRow(`s${x[1]}`, isLast ? "is-now" : "is-line", isLast ? r.slice(x[1], x[2]) : r.slice(x[1], Math.min(x[2], x[1] + 300))));
    });
    // (the step being written is clipped to its last lines: a long paragraph does not push the card down)
    const now = rows[rows.length - 1];
    if (now && now.sig === "is-now" && now.text.length > 520) now.sig = "is-now is-long";
  } else {
    // the trace, folded: the first step, each tool call with the step before and after it, the last three steps; the runs
    // in between one row each ("… 142 steps · ≈18.4K tokens"), opened a slice at a time
    const n = items.length, keep = new Uint8Array(n);
    const firstStep = items.findIndex((x) => x[0] === "s");
    if (firstStep >= 0) keep[firstStep] = 1;
    for (let i = Math.max(0, n - 3); i < n; i++) keep[i] = 1;
    items.forEach((x, i) => { if (x[0] === "t") { keep[i] = 1; if (i > 0) keep[i - 1] = 1; if (i < n - 1) keep[i + 1] = 1; } });
    const perChar = rtok && r.length ? rtok / r.length : null;
    const step = (x) => rows.push(stepRow(`s${x[1]}`, "is-full", r.slice(x[1], x[2])));
    for (let i = 0; i < n;) {
      if (keep[i]) { const x = items[i++]; if (x[0] === "t") rows.push(toolRow(m, x[1])); else step(x); continue; }
      let j = i;
      while (j < n && !keep[j]) j++;
      const run = items.slice(i, j), opened = Math.min(run.length, v.runs.get(i) || 0);
      run.slice(0, opened).forEach(step);
      const rest = run.slice(opened);
      if (rest.length === 1) step(rest[0]);
      else if (rest.length) {
        const chars = rest.reduce((s, x) => s + (x[2] - x[1]), 0);
        const label = `${fmt(rest.length)} steps${perChar ? ` · ≈${ktok(Math.round(chars * perChar))} tokens` : ""}`;
        rows.push({key: `r${i}`, sig: `r${opened}`, text: label,
                   html: `<div class="trace-row trace-run" role="listitem"><span class="trace-node"><i></i><i></i><i></i></span>` +
                         `<button type="button" class="trace-run__btn" data-run="${i}" aria-label="Show ${Math.min(RUN_SLICE, rest.length)} more steps">` +
                         `<span class="trace-text num"></span>${ico("chevron", "chev")}</button></div>`});
      }
      i = j;
    }
    const secs = m.thinkSecs != null ? secondsText(m.thinkSecs) : null;
    const end = m.error ? ["error", `Cut off${secs ? ` after ${secs}` : ""}`] : m.stopped ? ["stop", `Stopped${secs ? ` after ${secs}` : ""}`]
      : o.streaming ? ["edit", "Writing the answer"] : ["check", `Answered${secs ? ` after ${secs}` : ""}`];
    rows.push({key: "end", sig: end[0], text: end[1],
               html: `<div class="trace-row trace-end is-${end[0]}" role="listitem"><span class="trace-node"><span class="trace-end__dot">${ico(end[0])}</span></span><div class="trace-text"></div></div>`});
  }
  sync(rail, rows);
  return state;
}
// a click inside the reasoning's box: open or close it, hide the live steps, open a folded run.  Returns where the
// keyboard goes next (a selector in the box), or null when the click was not one of these.
export function traceClick(e, m, el) {
  const v = viewOf(m), b = e.target.closest("[data-think], [data-run], .think-cap");
  if (!b || !el.contains(b)) return null;
  if (b.classList.contains("think-cap")) { v.open = true; return "[data-think=close]"; }
  if (b.dataset.think === "close") { v.open = false; return ".think-cap"; }
  if (b.dataset.think === "hide") { v.hide = !b.closest(".think-card").classList.contains("is-hidden"); return "[data-think=hide]"; }
  const i = +b.dataset.run;
  v.runs.set(i, (v.runs.get(i) || 0) + RUN_SLICE);
  return null;
}
// an error under the answer (the text already written stays above it): what happened, when, Try again and Copy error
export function errorHtml(m, retry) {
  const lost = m.lost || /connection/i.test(m.error);
  return `<div class="msg-error" role="alert"><div class="msg-error__head">${ico("error")}<b>${lost ? "Connection lost" : "The answer failed"}</b>` +
    (m.errorAfter ? `<span class="msg-error__when num">after ${secondsText(m.errorAfter)}</span>` : "") + `</div>` +
    `<p class="msg-error__text">${esc(sentence(m.error))}</p><div class="msg-error__btns">` +
    (retry ? `<button type="button" class="btn btn--sm msg-error__retry" data-a="retry">${ico("refresh")}<span>Try again</span></button>` : "") +
    `<button type="button" class="btn btn--sm btn--ghost msg-error__copy" data-a="copy-error">${ico("copy")}<span>Copy error</span></button></div></div>`;
}
