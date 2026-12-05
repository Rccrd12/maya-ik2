// serve/web/monitor.js - the Monitor: the model's speed and what it is doing now, where its experts live, what fills each
// GPU, the hardware, and the recent requests - all from the server's /metrics (every second) and the engine's STAT lines.
import {html, useRef, useState} from "./preact.js";
import {GIB, ago, ctxfmt, fmt, gb, here, isPhone, kfmt, rate, store} from "./lib.js";
import {S, copyText, emit, toast} from "./state.js";
import {fetchReport, reqAll, speculationView, tierShares} from "./server.js";
import {newChat} from "./chats.js";
import {setSide, status} from "./sidebar.js";
import {Icon} from "./ui.js";

// ------------------------------------------------------------------ a sparkline (nothing drawn when idle: all zeros)
function sparkPath(values, max) {
  const v = (values || []).map((x) => (x == null ? 0 : x));
  if (v.length < 2 || v.every((x) => x === 0)) return null;
  const top = Math.max(max || 0, ...v, 1e-9);
  const d = v.map((x, i) => `${i ? "L" : "M"}${((i / (v.length - 1)) * 100).toFixed(2)},${(30 - (x / top) * 26).toFixed(2)}`).join("");
  return {line: d, area: `${d}L100,32L0,32Z`};
}
const Spark = ({values, max, tone = "", cls = ""}) => {
  const p = sparkPath(values, max);
  return html`<svg class=${`spark ${cls}`} data-tone=${tone} viewBox="0 0 100 32" preserveAspectRatio="none" aria-hidden="true">
    ${p ? html`<path class="spark__area" d=${p.area}/><path class="spark__line" d=${p.line} vector-effect="non-scaling-stroke"/>` : null}</svg>`;
};
const Badge = ({tone, children}) => html`<span class=${`badge badge--${tone}`}><i class="badge__dot"></i>${children}</span>`;

// ------------------------------------------------------------------ a reading in mantissa notation
// The integer part in full ink, the decimal point in the accent (the logo's own dot), the decimals a tone lower and the
// unit smaller and muted: the eye reads the whole number first.  Tabular figures, so a column of them lines up.  A
// string (Gen5, off) is shown as it is; null is a dash.  (fmt's own point: the browser's locale, as every figure here.)
const POINT = (1.5).toLocaleString().charAt(1);
export function Mn({v, d = 0, unit, cls = ""}) {
  const s = v == null || Number.isNaN(v) ? "–" : typeof v === "string" ? v : fmt(v, d);
  const k = typeof v === "number" && d > 0 ? s.lastIndexOf(POINT) : -1;
  return html`<span class=${`mn ${cls}`}><span class="mn__i">${k < 0 ? s : s.slice(0, k)}</span>${k < 0 ? null
    : html`<span class="mn__p">${POINT}</span><span class="mn__f">${s.slice(k + 1)}</span>`}${unit && s !== "–" ? html`<small class="mn__u">${unit}</small>` : null}</span>`;
}

// ------------------------------------------------------------------ problems worth a line at the top
function Banners({m}) {
  const out = [];
  const rl = m.reload;
  if (rl && (rl.state === "waiting" || rl.state === "running")) {
    out.push(["info", `Reloading the model with a ${ctxfmt(rl.to)} context${rl.state === "waiting" ? ", after the answer being written" : ""}. Requests wait until it is back.`]);
  } else if (rl && rl.state === "failed" && rl.ended && Date.now() / 1000 - rl.ended < 600) {
    out.push(["danger", `The context change did not work: ${rl.error || "the engine did not start"}. It runs with ${ctxfmt(rl.context)} again.`]);
  }
  const eng = m.engine || {};
  if (eng.gpu_commit_capped_gb > 0) {   // (Windows: the page file kept experts off the GPU)
    out.push(["warn", `${fmt(eng.gpu_commit_capped_gb)} GB of experts stay off the GPU: Windows' page file is too small to hold them there. A page file of ${fmt(eng.pagefile_hint_gb)} GB keeps them on the GPU (System > About > Advanced system settings > Performance > Advanced > Virtual memory), then restart Mantissa.`]);
  }
  const gpus = (m.hardware || {}).gpus || [{index: null, temp: (m.hardware || {}).gpu_temp, temp_slow: (m.hardware || {}).gpu_temp_slow}];
  for (const g of gpus) {
    if (g.temp != null && g.temp >= hotOf(g)) out.push(["warn", `${g.index == null ? "The GPU" : `GPU ${g.index}`} is at ${fmt(g.temp)} °C: it may slow itself down to cool off.`]);
  }
  if (!out.length) return null;
  return html`<div class="banners">${out.map(([k, t]) => html`<div class=${`callout callout--${k}`} role=${k === "danger" ? "alert" : "status"}>
    <${Icon} name=${k === "info" ? "info" : k === "danger" ? "error" : "warning"} sm/><span>${t}</span></div>`)}</div>`;
}

// ------------------------------------------------------------------ the speed, and what is happening now
// the prefill's peak: the highest live rate while a prompt is read, kept once its reading ends ("peak this request", then
// "peak last request"), reset when the next reading starts.  n: the requests served when it was read - the request it
// belongs to is the one running while that count stands, the last one finished once it is one more.  A request whose
// reading this page did not see (too quick for a poll, or the page opened later) shows its final rate.
const PF = {peak: null, reading: false, n: null};
function prefillPeak(m) {
  const live = m.live || {}, n = m.totals && m.totals.requests != null ? m.totals.requests : null;
  if (live.state === "reading") {
    if (!PF.reading) { PF.peak = null; PF.n = n; }
    PF.reading = true;
    if (live.prefill_tok_s_mean > 0) PF.peak = Math.max(PF.peak || 0, live.prefill_tok_s_mean);
    return {rate: PF.peak, now: true};
  }
  PF.reading = false;
  if (PF.peak == null || PF.n == null || n == null) return null;
  if (live.state !== "idle" && n === PF.n) return {rate: PF.peak, now: false, label: "peak this request"};
  if (live.state === "idle" && n === PF.n + 1) return {rate: PF.peak, now: false, label: "peak last request"};
  return null;
}

// the figures the reading row and the chart share: the decode speed (several answers at once: their total, the graph's
// newest point), the prefill (the engine's rate over the tokens it read, not the reused prefix: the peak of the reading
// this page saw (prefillPeak), else live while a request runs, else the last request's final rate) and what each is of
function speeds(m) {
  const live = m.live || {}, h = m.history || {}, last = (m.requests || [])[0];
  const gen = live.state === "generating", many = live.active > 1;
  const speed = many ? (h.tok_s || []).at(-1) : gen ? live.tok_s : last ? last.decode_tok_s : null;
  const pk = prefillPeak(m);
  const prefill = pk && pk.rate != null ? pk.rate : live.state !== "idle" ? live.prefill_tok_s_mean
    : last ? (last.prefill_tok_s != null ? last.prefill_tok_s
              : last.prompt_ms > 0 ? Math.max(0, last.prompt_tokens - (last.reused || 0)) / (last.prompt_ms / 1000) : null)
    : null;
  const dwhat = many ? `${live.writing} writing` : gen ? "writing now" : live.state === "reading" ? "reading the prompt" : last ? "last request" : "waiting";
  const pwhat = live.state === "reading" ? "reading now" : pk && pk.label ? pk.label : gen ? "this request" : last ? "last request" : "waiting";
  return {speed, prefill, dwhat, pwhat};
}

// the reading row: five figures, Decode the one hero - what the model writes a second - and four beside it
function Readout({m}) {
  const live = m.live || {}, h = m.history || {}, last = (m.requests || [])[0], tn = m.tiers && m.tiers.now;
  const gen = live.state === "generating";
  const {speed, prefill, dwhat, pwhat} = speeds(m);
  const fresh = tn && tn.time && Date.now() / 1000 - tn.time <= 30;
  const ms = gen && tn && tn.ms_tok ? tn.ms_tok : speed ? 1000 / speed : null;
  const hit = fresh && tn.vram_hit != null ? 100 * tn.vram_hit : last && last.hit_rate != null ? 100 * last.hit_rate : null;
  // (the drafters on, and the share of their drafts the model kept: live from the engine's STAT lines, else the last answer's)
  const spec = speculationView(m);
  // the highest Decode figure since Mantissa started - live or a finished answer's (the server's, kept as each reading beats
  // it; from 32 tokens on: a few tokens' speed says little)
  const peak = m.totals && m.totals.peak_decode;
  const when = peak ? new Date(peak.time * 1000) : null;
  const at = when ? when.toLocaleString([], new Date().toDateString() === when.toDateString()
    ? {hour: "2-digit", minute: "2-digit"} : {weekday: "short", hour: "2-digit", minute: "2-digit"}) : "";
  // what the prefill figure read: the prompt being read, the one this answer read, else the last request's and how long
  const pfoot = live.state === "reading" && live.prompt_total ? `${fmt(live.prompt_read)} of ${fmt(live.prompt_total)} tokens`
    : gen && live.prompt_tokens != null ? `${fmt(Math.max(0, live.prompt_tokens - (live.prompt_reused || 0)))} tokens read`
    : !gen && last && last.prompt_ms > 0 ? `${fmt(Math.max(0, last.prompt_tokens - (last.reused || 0)))} tokens in ${fmt(last.prompt_ms / 1000, 1)} s` : "";
  return html`<section class="rd" aria-label="Speed">
    <div class="rd__cell rd__cell--hero">
      <span class="rd__lab"><i class="key key--decode"></i>Decode<em>· ${dwhat}</em></span>
      <${Mn} v=${speed} d=${1} unit="tok/s" cls="rd__n"/>
      ${/* the peak under the live Decode (beside it on a phone), small: a reference, not a second headline */ ""}
      <span class="rd__f rd__peak" title=${peak ? `The highest decode speed since Mantissa started: ${fmt(peak.tok_s, 1)} tok/s at ${at}, ${fmt(peak.tokens)} tokens into the answer. Live speeds and finished answers count, from 32 tokens on.`
          : "The highest decode speed since Mantissa started. Live speeds and finished answers count, from 32 tokens on."}>Peak <b>${peak ? fmt(peak.tok_s, 1) : "–"}</b>${peak ? html`<span class="rd__at"> at ${at}</span>` : null}</span>
      ${/* (a phone has no chart: the minute's decode under the hero instead) */ ""}
      <${Spark} values=${(h.tok_s || []).slice(-SPAN)} cls="rd__spark"/>
    </div>
    <div class="rd__more">
      <div class="rd__cell" title="Prompt tokens read per second (the prefill), counting only the tokens read - not the ones reused from the conversation cache. While a prompt is read and after: the highest rate of that reading.">
        <span class="rd__lab"><i class="key key--prefill"></i>Prefill<em>· ${pwhat}</em></span>
        <${Mn} v=${prefill == null ? null : Math.round(prefill)} unit="tok/s" cls="rd__n"/><span class="rd__f">${pfoot}</span></div>
      <div class="rd__cell"><span class="rd__lab">Time per token</span>
        <${Mn} v=${ms} d=${1} unit="ms" cls="rd__n"/><span class="rd__f">${ms == null ? "" : gen ? "live, this answer" : "last answer"}</span></div>
      <div class="rd__cell" title="While an answer is written: the share of the routed experts that were already in VRAM"><span class="rd__lab">VRAM hit</span>
        <${Mn} v=${hit} d=${1} unit="%" cls="rd__n"/><span class="rd__f">${hit == null ? "" : "of the experts in VRAM"}</span></div>
      <div class="rd__cell" title=${spec.state === "off" ? "No drafter is running for this answer: every token comes from a full model step"
          : `Drafting: a small drafter proposes tokens and the full model checks them. Shown: the drafts the model kept of those offered, live while an answer is written, else the last answer's. A dash: nothing drafted yet.${spec.detail ? ` (${spec.detail})` : ""}`}>
        <span class="rd__lab">Speculation</span>
        ${/* the share kept is the figure; the drafter (MTP or the draft model - the prompt lookup beside it is not named) the note */ ""}
        <${Mn} v=${spec.state === "kept" ? Math.round(spec.pct) : spec.state === "off" ? "off" : null} unit=${spec.state === "kept" ? "%" : ""} cls="rd__n"/>
        <span class="rd__f">${spec.state === "none" || spec.state === "off" ? "" : `${drafterName(spec.name)}${spec.state === "kept" ? " · drafts kept" : ""}`}</span></div>
    </div>
  </section>`;
}

// The Speculation note's drafter: the model drafter alone ("MTP + Lookup" -> "MTP"), the lookup only when it drafts alone
function drafterName(name) {
  const parts = String(name || "").split(" + ").filter((p) => p && p !== "Lookup");
  return parts.length ? parts.join(" + ") : name || "";
}

// ------------------------------------------------------------------ the last minute: small charts on one time axis
// The telemetry keeps a minute, a point a second while a page reads it (this one polls every second): the newest point at
// the right edge, each older one a 60th of the width further left, so every lane - and the requests' shading, from their
// start and end times - lines up on the same axis.
const SPAN = 60;
const xOf = (i, n) => 100 - ((n - 1 - i) * 100) / (SPAN - 1);
const xAt = (ago) => 100 - (ago * 100) / (SPAN - 1);          // seconds before now -> x
// a round top for a lane's scale (40 for 37.4 tok/s): the gridline's label
function niceTop(x) {
  if (!(x > 0)) return 1;
  const p = 10 ** Math.floor(Math.log10(x)), f = x / p;
  return [1, 2, 2.5, 4, 5, 8, 10].find((s) => s >= f * 1.04) * p;
}
function lanePath(vals, top, H) {
  const v = (vals || []).slice(-SPAN), n = v.length;
  if (n < 2 || v.every((x) => !x)) return null;
  const y = (x) => H - 2 - (Math.min(x || 0, top) / top) * (H - 4);
  const d = v.map((x, i) => `${i ? "L" : "M"}${xOf(i, n).toFixed(2)},${y(x).toFixed(2)}`).join("");
  return {line: d, area: `${d}L100,${H}L${xOf(0, n).toFixed(2)},${H}Z`, end: y(v[n - 1]) / H};
}
// the requests of the minute, from their start (time) and length (duration_s); the one being answered from its elapsed time
function requestBands(m) {
  const now = m.time || Date.now() / 1000, live = m.live || {}, t = m.totals || {};
  const out = [];
  if ((live.state === "reading" || live.state === "generating") && live.elapsed_s != null) {
    out.push({from: Math.min(SPAN - 1, live.elapsed_s), to: 0, now: true,
              tag: live.active > 1 ? `${fmt(live.active)} answers` : `#${fmt((t.requests || 0) + 1)} · ${live.state === "reading" ? "reading" : "writing"}`});
  }
  (m.requests || []).forEach((r, i) => {
    if (r.time == null || r.duration_s == null) return;
    const from = now - r.time, to = Math.max(0, from - r.duration_s);
    if (to >= SPAN - 1) return;
    out.push({from: Math.min(SPAN - 1, from), to, tag: `#${fmt((t.requests || 0) - i)} · ${fmt(r.output_tokens)} tokens`});
  });
  return out.map((b) => ({...b, left: xAt(b.from), width: Math.max(0.6, xAt(b.to) - xAt(b.from))}));
}
const Bands = ({bands}) => bands.map((b) => html`<i class=${`band${b.now ? " is-now" : ""}`} style=${`left:${b.left}%;width:${b.width}%`}></i>`);
function Lane({k, label, value, d = 0, unit, H, top, topLabel, bands, children, end}) {
  return html`<div class=${`lane lane--${k}`}>
    <div class="lane__h"><span class="rd__lab"><i class=${`key key--${k}`}></i>${label}</span><${Mn} v=${value} d=${d} unit=${unit} cls="lane__v"/></div>
    <div class="lane__plot" style=${`height:${H}px`}>
      <${Bands} bands=${bands}/>
      ${topLabel ? html`<span class="lane__top">${topLabel}</span>` : null}
      <svg viewBox=${`0 0 100 ${H}`} preserveAspectRatio="none" aria-hidden="true">${children}</svg>
      ${end != null ? html`<i class="lane__end" style=${`top:${(100 * end).toFixed(1)}%`}></i>` : null}
    </div></div>`;
}
function Minute({m}) {
  const h = m.history || {}, hw = m.hardware || {};
  const {speed, prefill} = speeds(m);
  const dec = (h.tok_s || []).slice(-SPAN), pre = (h.prefill_tok_s_mean || []).slice(-SPAN);
  const dTop = niceTop(Math.max(...dec.map((x) => x || 0), speed || 0, 1));
  const a = lanePath(dec, dTop, 96);
  const pTop = Math.max(...pre.map((x) => x || 0), 1), pn = pre.length, bw = (100 / (SPAN - 1)) * 0.7;
  // GPU power: only with an NVIDIA card's readings
  const pw = (h.gpu_power || []).slice(-SPAN), hasPower = pw.some((x) => x != null);
  const wTop = hw.gpu_power_limit || niceTop(Math.max(...pw.map((x) => x || 0), 1));
  const w = hasPower ? lanePath(pw.map((x) => x || 0), wTop, 36) : null;
  const bands = requestBands(m);
  const idle = !a && !pre.some((x) => x > 0);
  return html`<section class="card mn-chart" aria-label="The last minute">
    <div class="card__head"><span class="card__title">The last minute</span>
      <span class="card__sub">one point a second${bands.length ? " · shaded: a request" : ""}</span></div>
    <div class="lanes">
      <div class="lanes__tags" aria-hidden="true">${bands.map((b) => html`<span style=${`left:${b.left}%;max-width:${Math.max(b.width, 14)}%`}>${b.tag}</span>`)}</div>
      <${Lane} k="decode" label="Decode" value=${speed} d=${1} unit="tok/s" H=${96} topLabel=${a ? fmt(dTop) : null} bands=${bands} end=${a ? a.end : null}>
        ${a ? html`<path class="lane__area" d=${a.area}/><path class="lane__line" d=${a.line} vector-effect="non-scaling-stroke"/>` : null}
        <line class="lane__grid" x1="0" x2="100" y1="2" y2="2" vector-effect="non-scaling-stroke"/>
        <line class="lane__base" x1="0" x2="100" y1="95.5" y2="95.5" vector-effect="non-scaling-stroke"/><//>
      <${Lane} k="prefill" label="Prefill" value=${prefill == null ? null : Math.round(prefill)} unit="tok/s" H=${30} bands=${bands}>
        ${pre.map((x, i) => (x > 0 ? html`<rect class="lane__bar" x=${(xOf(i, pn) - bw / 2).toFixed(2)} width=${bw.toFixed(2)}
            y=${(30 - Math.max(3, (x / pTop) * 28)).toFixed(2)} height=${Math.max(3, (x / pTop) * 28).toFixed(2)} rx="0.4"/>` : null))}
        <line class="lane__base" x1="0" x2="100" y1="29.5" y2="29.5" vector-effect="non-scaling-stroke"/><//>
      ${hasPower ? html`<${Lane} k="power" label="GPU power" value=${hw.gpu_power} unit="W" H=${36} bands=${bands} end=${w ? w.end : null}>
        ${w ? html`<path class="lane__line" d=${w.line} vector-effect="non-scaling-stroke"/>` : null}<//>` : null}
      ${idle ? html`<span class="lanes__idle">No activity in the last minute</span>` : null}
      <div class="lanes__axis" aria-hidden="true"><span>−60 s</span><span>−45 s</span><span>−30 s</span><span>−15 s</span><span>now</span></div>
    </div>
  </section>`;
}

// ------------------------------------------------------------------ right now: the request as a pipeline
// read the prompt (blue) -> write the answer (coral) -> done (green): each step done, running, or still to come, from the
// live fields while a request runs, else the last request's
const took = (s) => (s == null ? "" : s < 90 ? `${fmt(s, s < 10 ? 1 : 0)} s` : `${fmt(Math.floor(s / 60))} min ${fmt(Math.round(s % 60))} s`);
function Step({k, at, title, detail, time, pct, cap}) {
  return html`<li class=${`step step--${k} is-${at}`}>
    <span class="step__mark" aria-hidden="true">${at === "done" ? html`<${Icon} name="check" sm/>` : null}</span>
    <span class="step__body"><b>${title}</b><span class="num">${detail}</span>
      ${pct != null ? html`<span class="step__bar" role="progressbar" aria-valuenow=${Math.round(pct)} aria-valuemin="0" aria-valuemax="100"
          aria-label=${title}><i style=${`width:${pct}%`}></i></span>${cap ? html`<span class="step__cap num">${cap}</span>` : null}` : null}</span>
    <span class="step__time num">${time || ""}</span></li>`;
}
function RightNow({m}) {
  const live = m.live || {}, last = (m.requests || [])[0], t = m.totals || {};
  const reading = live.state === "reading", gen = live.state === "generating", running = reading || gen;
  const was = !running && last;                                    // (nothing running: the last request's steps, done)
  const reused = running ? live.prompt_reused : was ? last.reused : null;
  const cache = reused ? ` · ${fmt(reused)} from the cache` : "";
  const read = {k: "read", at: reading ? "now" : running || was ? "done" : "todo",
    title: reading ? "Reading the prompt" : "Read the prompt",
    detail: reading && live.prompt_total ? `${fmt(live.prompt_read)} of ${fmt(live.prompt_total)} tokens${cache}`
      : running ? `${fmt(live.prompt_tokens)} tokens${cache}` : was ? `${fmt(last.prompt_tokens)} tokens${cache}` : "the chat, its files and tool results",
    time: reading ? took(live.elapsed_s) : was && last.prompt_ms != null ? took(last.prompt_ms / 1000) : "",
    pct: reading && live.prompt_total ? (100 * live.prompt_read) / live.prompt_total : null};
  const phase = gen && live.phase ? live.phase[0].toUpperCase() + live.phase.slice(1) : "Writing";
  const write = {k: "write", at: gen ? "now" : was ? "done" : "todo", title: gen ? phase : was ? "Wrote the answer" : "Writing",
    detail: gen ? `${fmt(live.generated)} tokens${live.tok_s ? ` at ${fmt(live.tok_s, 1)} tok/s` : ""}`
      : was ? `${fmt(last.output_tokens)} tokens${last.decode_tok_s ? ` at ${fmt(last.decode_tok_s, 1)} tok/s` : ""}` : "the answer, a token at a time",
    time: was && last.decode_ms != null ? took(last.decode_ms / 1000) : "",
    pct: gen && live.max_tokens ? Math.min(100, (100 * live.generated) / live.max_tokens) : null,
    cap: gen && live.max_tokens ? `${fmt(live.generated)} of ${fmt(live.max_tokens)} max tokens` : ""};
  const [, fin] = was ? FINISH[last.finish] || ["muted", last.finish || "Done"] : [];
  const done = {k: "done", at: was ? "done" : "todo", title: was ? fin : "Done",
    detail: was ? `${last.api ? `${API_NAMES[last.api] || last.api} · ` : ""}at ${new Date((last.time + (last.duration_s || 0)) * 1000)
      .toLocaleTimeString([], {hour: "2-digit", minute: "2-digit", second: "2-digit"})}` : "the answer lands in the chat",
    time: was ? took(last.duration_s) : ""};
  const sub = S.reload ? "" : running ? (live.active > 1 ? `the newest of ${fmt(live.active)} answers` : `request #${fmt((t.requests || 0) + 1)}${live.elapsed_s != null ? ` · ${took(live.elapsed_s)}` : ""}`)
    : last ? `last request #${fmt(t.requests || 0)}` : live.state === "unloaded" ? "the model is unloaded" : "waiting for a request";
  return html`<section class="card now" aria-label="Right now">
    <div class="card__head"><span class="card__title">Right now</span>
      <span class="card__sub num" title="Requests are numbered from the server's start: the last one's number is how many it has served">${sub}</span></div>
    ${S.reload ? html`<div class="now__reload"><${Badge} tone="info">Reloading<//><span class="num">a ${ctxfmt(S.reload.to)} context: requests wait until it is back</span></div>`
      : html`<ol class="steps">${[read, write, done].map((s) => html`<${Step} ...${s}/>`)}</ol>`}
    <dl class="now__foot">
      <div><dt>Answers at once</dt><dd class="num">${fmt(live.active || 0)}</dd></div>
      <div><dt>Waiting</dt><dd class="num">${live.queued > 0 ? fmt(live.queued) : "none"}</dd></div>
    </dl>
  </section>`;
}

// ------------------------------------------------------------------ the context: what the conversation holds, of its size
// the prompt the conversation cache already held (reused, green), the prompt read new (blue) and what was written (coral) -
// of the request being answered, else of the last one; KV streaming keeps the first kv_resident positions of each layer in VRAM
function ContextCard({m}) {
  const live = m.live || {}, last = (m.requests || [])[0], eng = m.engine || {};
  const max = eng.max_context || 0;
  if (!max) return null;
  const running = live.state === "reading" || live.state === "generating";
  let prompt = 0, reused = null, written = 0, what = "";
  if (running) {
    prompt = live.prompt_tokens || 0; reused = live.prompt_reused; written = live.generated || 0;
    what = live.active > 1 ? `the newest of ${fmt(live.active)} answers being written` : "the request being answered";
  } else if (last) {
    prompt = last.prompt_tokens || 0; reused = last.reused; written = last.output_tokens || 0; what = "the last request";
  }
  const r = reused == null ? null : Math.min(reused, prompt);
  const segs = [...(r == null ? [] : [{k: "reused", label: "Reused from the cache", n: r}]),
                {k: "fresh", label: r == null ? "Prompt" : "Read new", n: prompt - (r || 0)}, {k: "written", label: "Written", n: written}];
  const used = Math.min(max, prompt + written), free = Math.max(0, max - used), pct = (100 * used) / max;
  const win = +eng.kv_resident || 0, showWin = win > 0 && win < max;
  // (the VRAM window is KV streaming's --kv-resident: Models > Engine settings > Prompts and cache)
  const W = ctxfmt(win), where = showWin
    ? "The window is a setting: Models › Engine settings › Prompts and cache › Positions each layer keeps in VRAM."
    : "The size is a setting: Settings › Chat defaults › Context size.";
  const note = !running && !last ? "No conversation yet: the context fills as a chat goes on, with every message, file and tool result in it."
    : showWin ? (used > win ? `This chat is past the ${W} VRAM window: its cache is kept in RAM (about ${fmt((used * 12288) / 1e9, 1)} GB), ${W} tokens of it in GPU memory and the rest copied in when needed.`
                            : `VRAM window: a chat up to ${W} tokens keeps its whole cache in GPU memory. A longer one keeps it in RAM, ${W} tokens of it in GPU memory and the rest copied in when needed.`)
    : "What the model holds at once: the chat, its files and tool results. A chat longer than this is refused: start a new one, or give the model a bigger context.";
  const aria = `${fmt(used)} of ${fmt(max)} tokens in use` + segs.map((s) => `, ${s.label.toLowerCase()} ${fmt(s.n)}`).join("");
  return html`<section class="card ctx" aria-label="Context">
    <div class="ctx__l">
      <span class="card__title">Context</span><span class="card__sub">${what || "no request yet"}</span>
      <span class="ctx__n"><${Mn} v=${used} cls="ctx__big"/><span class="num">/ ${fmt(max)}</span></span>
      <span class="ctx__pct num"><b>${pct > 0 && pct < 0.1 ? "< 0.1" : fmt(pct, pct > 0 && pct < 10 ? 1 : 0)}%</b> used · ${fmt(free)} left</span>
    </div>
    <div class="ctx__r">
      <div class=${`ctx__track${showWin ? " ctx__track--win" : ""}`}>
        ${showWin ? html`<span class="ctx__win" style=${`left:${(100 * win) / max}%`}><span>VRAM window · ${ctxfmt(win)}</span></span>` : null}
        <div class="ctxbar" role="img" aria-label=${aria}>${segs.filter((s) => s.n > 0).map((s) => html`<span class=${`ctxbar__${s.k}`} style=${`flex-grow:${s.n}`}></span>`)}
          <span class="ctxbar__free" style=${`flex-grow:${free}`}></span></div></div>
      <div class="ticks num" aria-hidden="true">${[0, 1, 2, 3, 4].map((i) => html`<span style=${`left:${i * 25}%`}>${i ? ctxfmt((max * i) / 4) : "0"}</span>`)}</div>
      <div class="legend">${segs.map((s) => html`<span><i class=${`sw sw--${s.k}`}></i>${s.label} <b class="num">${fmt(s.n)}</b></span>`)}
        <span><i class="sw sw--free"></i>Free <b class="num">${fmt(free)}</b></span></div>
      <p class="card__note">${note} ${where}</p>
    </div>
  </section>`;
}

// ------------------------------------------------------------------ where the experts live (the engine's STAT lines)
// the Qwen engine's STAT lines (Inkling's engine has none: no card)
const TIER_SETS = {
  // the CPU computes the experts VRAM does not hold, from RAM or read from the model file - its "disk" counts every expert read from the file, through the page cache or from
  // the SSD (the engine cannot tell which); the drafts' windows count too
  qwen: [
    {key: "ram_fetch", label: "From RAM", unit: "/tok", digits: 1, tone: "info", sub: "experts the CPU computed from RAM"},
    {key: "disk", label: "From the model file", unit: "/tok", digits: 2, tone: "warn",
     sub: "experts read from the model file (page cache or SSD)"},
  ],
};
export const tierSet = () => TIER_SETS.qwen;
// the card's advice, from the live reading n (stale: the last answer's) and the SSD-only share (disk: experts with no
// home in VRAM or RAM).  The "more RAM" advice only where experts really live on the SSD alone: a model read from its
// file can count file reads while every expert has a home in VRAM or RAM
export function tierTip(n, eng, {stale = false, disk = 0} = {}) {
  if (stale) return "";
  if (n.disk != null && n.disk >= 3 && disk > 0)
    return "Many experts are read from the SSD for every token: more RAM, a smaller model or a shorter context makes answers faster.";
  // (the CPU computes the experts VRAM does not hold)
  return n.vram_hit != null && n.vram_hit < 0.5 ? "Most experts run on the CPU: more VRAM (or a second GPU) keeps more of them on the card." : "";
}
function Tiers({t, eng}) {
  if (!t || !t.now) return null;
  const set = tierSet(eng);
  const n = t.now, h = t.history || {};
  const age = n.time ? Math.max(0, Date.now() / 1000 - n.time) : null;
  const stale = age != null && age > 30;               // a reading from the last answer, not live
  // VRAM, RAM and the rest on the SSD
  const {vu, ru, total, disk, vramGb, ramGb, diskGb} = tierShares(n, eng || {});
  const tip = tierTip(n, eng, {stale, disk});
  const pc = (x) => (100 * x) / total;
  // (a share's figure inside its segment where it fits)
  const seg = (k, x) => x <= 0 ? null : html`<span class=${`tierbar__${k}`} style=${`flex-grow:${x}`}>${pc(x) >= 9 ? `${fmt(pc(x), 0)}%` : ""}</span>`;
  return html`<section class=${`card tiers${stale ? " is-stale" : ""}`} aria-label="Where the experts live">
    <div class="card__head"><span class="card__title">Where the experts live</span>
      <span class="card__sub">${age == null ? "" : stale ? `last reading ${ago(age)} ago, from the last answer` : `live · ${fmt(total)} routed experts`}</span></div>
    <div class="tierbar num" role="img" aria-label=${`${fmt(pc(vu), 0)}% of the experts in VRAM, ${fmt(pc(ru), 0)}% in pinned RAM, ${fmt(pc(disk), 0)}% on the SSD only`}>
      ${seg("vram", vu)}${seg("ram", ru)}${seg("disk", disk)}</div>
    <div class="legend">
      <span><i class="sw sw--vram"></i>VRAM <b class="num">${fmt(vu)} · ${fmt(vramGb, 1)} GB</b></span>
      <span><i class="sw sw--ram"></i>Pinned RAM <b class="num">${fmt(ru)} · ${fmt(ramGb, 1)} GB</b></span>
      <span><i class="sw sw--disk"></i>SSD only <b class="num">${fmt(disk)}${diskGb == null ? "" : ` · ${fmt(diskGb, 1)} GB`}</b></span></div>
    <div class="tiles">
      ${set.map((x) => html`<div class="tile"><span class="rd__lab">${x.label}<em>· per token</em></span>
          <${Mn} v=${n[x.key]} d=${x.digits} unit=${x.unit} cls="tile__n"/>
          <span class="tile__sub">${stale ? "last answer: " : ""}${x.sub}</span>
          <${Spark} values=${(h[x.key] || []).map((y) => (y == null ? 0 : y))} tone=${x.tone || ""}/></div>`)}
    </div>
    ${tip ? html`<p class="card__note card__note--tip">${tip}</p>` : null}
  </section>`;
}

// ------------------------------------------------------------------ what fills the GPUs (/metrics gpu_map)
// a row a GPU, its bar the whole card; with several, the parts' colours once above the rows with their GB over all of
// them, each row's load, power, temperature and PCIe link under its bar, and a row opened (a click) shows its parts with a
// sentence each - one GPU: its row, opened (the hardware cards have its readings).  No VRAM lines: NVML's memory, from five
const GPU_PARTS = [
  {key: "weights", label: "Model weights"}, {key: "kv", label: "KV cache"}, {key: "act", label: "Activations"},
  {key: "prompt", label: "Prompt buffers"}, {key: "tp", label: "Tensor parallel"},
  {key: "drafter", label: "Drafter"}, {key: "pool", label: "Expert pool"}, {key: "helper", label: "Helper experts"},
  {key: "vision", label: "Vision encoder"},
  {key: "rest", label: "CUDA and the rest"}, {key: "other", label: "Other programs"},
];
const GPU_PLAIN_FROM = 5;
const gpuKey = (g) => String(g.index != null ? g.index : `d${g.dev}`);
const gpuLabel = (g) => `GPU ${g.index ?? g.dev}`;
const gpuName = (g) => (g.name || "").replace(/^NVIDIA /, "").replace(/^GeForce /, "");
const gpuGb = (b) => `${gb(b, b < GIB ? 2 : 1)} GB`;
const gpuList = (gs) => gs.length === 1 ? gpuLabel(gs[0])
  : `GPUs ${gs.slice(0, -1).map((g) => g.index ?? g.dev).join(", ")} and ${gs[gs.length - 1].index ?? gs[gs.length - 1].dev}`;
// the layers a GPU holds: the engine's VRAM lines say [first, end)
function gpuLayers(g) {
  if (!g.layers) return "";
  const [a, b] = g.layers, last = b - 1;
  return a < 0 || last < a ? "" : last > a ? `layers ${a}–${last}` : `layer ${a}`;
}
// the KV cache streams from RAM only beyond its VRAM window
const kvWindow = (eng, ctx) => (+eng.kv_resident > 0 && +eng.kv_resident < ctx ? +eng.kv_resident : 0);
function gpuSegs(g, eng) {
  const p = g.parts || {}, draft = +eng.mtp ? "MTP" : "";
  return GPU_PARTS.filter((d) => (p[d.key] || 0) > 0 || d.key === "pool" || d.key === "kv")
    .map((d) => ({key: d.key, bytes: p[d.key] || 0, label: d.key === "drafter" && draft ? `Drafter (${draft})` : d.label}))
    .concat([{key: "free", label: "Free", bytes: g.free || 0}]);
}
// a GPU's NVML readings under its bar: load, power, temperature (warm 7 °C before the card slows itself, hot from there)
// and PCIe link
function GpuStats({r}) {
  if (!r) return null;
  const gen = r.pcie_gen_max || r.pcie_gen, mb = r.pcie_rx_mb;
  const heat = r.temp >= hotOf(r) ? "is-hot" : r.temp >= hotOf(r) - 7 ? "is-warm" : "";
  return html`<span class="gpustat num">
    ${r.util != null ? html`<span><b>${fmt(r.util)}%</b> load</span>` : null}
    ${r.power != null ? html`<span><b>${fmt(r.power)}</b>${r.power_limit ? ` / ${fmt(r.power_limit)}` : ""} W</span>` : null}
    ${r.temp != null ? html`<span class=${heat}><b>${fmt(r.temp)}</b> °C</span>` : null}
    ${gen ? html`<span>PCIe <b>Gen${gen}</b>${r.pcie_width ? ` x${r.pcie_width}` : ""}${mb == null ? "" : ` · ${rate(mb)}`}</span>` : null}</span>`;
}
function gpuDetail(g, segs, m) {
  const eng = m.engine || {}, live = m.live || {}, last = (m.requests || [])[0];
  const ctx = g.ctx || eng.max_context || 0;
  const inUse = live.state !== "idle" ? (live.prompt_tokens || 0) + (live.generated || 0)
              : last ? (last.prompt_tokens || 0) + (last.output_tokens || 0) : 0;
  const sub = {
    weights: "attention, shared experts and the other dense tensors",
    kv: (kvWindow(eng, ctx) ? `${ctxfmt(kvWindow(eng, ctx))} of ${ctxfmt(ctx)} positions here, the rest in RAM` : `${ctxfmt(ctx)} positions`) +
        (inUse ? ` · ${kfmt(inUse)} in use` : "") + (g.kv_ram ? ` · ${gb(g.kv_ram)} GB pinned in RAM` : ""),
    act: "one token's working buffers",
    prompt: "a long prompt's chunks: their working buffers and the ring the CPU lane's experts stream through",
    tp: g.tp_n > 1 ? `the copies a group of ${g.tp_n} GPUs needs: the tensors each of them holds whole, and its layers' KV cache` : "",
    drafter: [g.drafter ? `weights ${gb(g.drafter, 2)} GB` : "", g.window ? `verify window ${gb(g.window, 2)} GB` : ""].filter(Boolean).join(" · "),
    pool: [g.slots ? `${fmt(g.slots)} expert slots` : "", g.borrow ? `prompts borrow up to ${gb(g.borrow)} GB of it` : ""].filter(Boolean).join(" · "),
    helper: "separate helper expert pool; CPU backing available for fallback",
    vision: g.vision_lent ? "the pool's tail, while it encodes" : g.vision_own ? "the vision tower, in the engine's process" : "its own process",
    rest: "the driver's reserve and context, conversation snapshots and small buffers",
    other: "processes that are not Mantissa's",
    free: (g.free || 0) < 1.5 * GIB ? "kept free for the driver and the sampler" : "unused",
    used: "",
  };
  // (a sentence a part: under it with several GPUs, on hover beside the other card in a half-width one)
  return html`<div class="gpulegend">${segs.map((s) => html`<div class="gpulegend__item" data-k=${s.key} title=${sub[s.key] || undefined}>
    <i class=${`sw${s.key === "free" ? " sw--free" : ""}`} style=${`--gm-c:var(--gm-${s.key})`}></i><span>${s.label}</span>
    <b class="num">${gpuGb(s.bytes)}</b><span class="gpulegend__sub">${sub[s.key] || ""}</span></div>`)}</div>`;
}
// Free VRAM the next start's expert pool can use.  A tensor-parallel group's members hold the same expert slots, so
// only the group's least free (tp_room, serve/gpu_map.py) grows them, counted once a group; a member's room beyond
// it stays idle - a restart gives no experts there.
export function freeAdvice(frees, map, eng, where, pools, more) {
  const room = (g) => (g.tp_room != null ? Math.min(g.free, g.tp_room) : g.free);
  const grow = frees.filter((g) => room(g) >= 2 * GIB), idle = frees.filter((g) => g.free - room(g) >= 2 * GIB);
  const seen = new Set(), out = [];
  const n = grow.reduce((a, g) => { const k = g.tp_group ?? gpuKey(g); if (seen.has(k)) return a; seen.add(k); return a + more(g, room(g) - GIB); }, 0);
  if (grow.length) out.push(`${gb(grow.reduce((a, g) => a + room(g), 0))} GB of ${where(grow)} are free: a restart gives ${pools(grow)} about ${fmt(n)} more experts.`);
  if (idle.length) {
    out.push(`${gb(idle.reduce((a, g) => a + g.free - room(g), 0))} GB of ${where(idle)} sit idle: ` +
      `the members of a tensor-parallel group hold the same expert slots and ${idle.length > 1 ? "their partners are" : "its partner is"} full, so a restart gives no more experts there.`);
  }
  return out.join(" ");
}
function GpuMap({m}) {
  const [open, setOpen] = useState(store.get("gpu-open", null));   // the row opened (several GPUs), remembered here
  const [focus, setFocus] = useState(null), [tip, setTip] = useState(null);
  const card = useRef(null);
  let map = m.gpu_map;
  const reads = (m.hardware || {}).gpus || [];
  const plain = !map || !map.length;   // (no VRAM lines: NVML's memory in use, from five GPUs)
  if (plain && reads.length >= GPU_PLAIN_FROM) {
    const names = ((m.hardware_static || {}).gpu_name || "").split(" + ");
    map = reads.map((r, i) => ({index: r.index, name: names.length === reads.length ? names[i] : "", total: r.mem_total || 0,
                                free: Math.max(0, (r.mem_total || 0) - (r.mem_used || 0)), parts: {used: r.mem_used || 0}}));
  }
  if (!map || !map.length) return null;
  const eng = m.engine || {}, live = m.live || {}, one = map.length === 1, fold = !one && !plain;
  const byIndex = Object.fromEntries(reads.map((r) => [String(r.index), r]));
  const rows = map.map((g) => ({g, key: gpuKey(g), read: one ? null : byIndex[String(g.index)],
                                segs: plain ? [{key: "used", label: "In use", bytes: g.parts.used}, {key: "free", label: "Free", bytes: g.free}] : gpuSegs(g, eng)}));
  const isOpen = (r) => !plain && (one || r.key === open);
  const sum = (f) => map.reduce((a, g) => a + (f(g) || 0), 0);
  const total = sum((g) => g.total), used = sum((g) => g.total - (g.free || 0));
  const reading = live.state === "reading";
  // the key: each part's GB over all the GPUs
  const tot = {}, label = {};
  for (const r of rows) for (const s of r.segs) { tot[s.key] = (tot[s.key] || 0) + s.bytes; label[s.key] = s.label; }
  // what is happening now: a prompt borrows the pools' tails, the vision encoder GPU 0's
  const vis = map.find((g) => g.vision_lent);
  const lentNow = reading ? sum((g) => !g.vision_lent && g.borrow > 0 && (g.parts || {}).pool > 0 ? Math.min(g.borrow, g.parts.pool) : 0) : 0;
  const now = vis ? `The vision encoder has ${gb(vis.parts.vision || vis.lendable)} GB of ${one ? "the" : `${gpuLabel(vis)}'s`} expert pool while it encodes.`
            : lentNow ? `Reading a prompt: the expert pool${one ? " lends" : "s lend"} it up to ${gb(lentNow)} GB (hatched).` : "";
  // advice: memory the expert pool could have at the next start
  const complete = eng.expert_slots && eng.experts && eng.expert_slots >= eng.experts;
  const more = (g, b) => (g.slots && g.parts.pool ? Math.max(0, Math.floor(b / (g.parts.pool / g.slots))) : 0);
  const where = (gs) => (one ? "this GPU" : gpuList(gs));
  const pools = (gs) => (one ? "the expert pool" : gs.length > 1 ? "their expert pools" : "its expert pool");
  // A dedicated helper (or drafter-only device) has no primary pool to grow on restart.
  const hasPrimaryPool = (g) => g.slots > 0 && (g.parts.pool || 0) > 0;
  const others = complete || plain ? [] : map.filter((g) => hasPrimaryPool(g) && (g.parts.other || 0) >= 0.5 * GIB);
  const frees = complete || plain ? [] : map.filter((g) => hasPrimaryPool(g) && !g.vision_lent && (g.free || 0) >= 2 * GIB);
  let advice = "";
  if (others.length) {
    const b = others.reduce((a, g) => a + g.parts.other, 0), n = others.reduce((a, g) => a + more(g, g.parts.other), 0);
    advice = `Other programs hold ${gb(b)} GB on ${where(others)}: with them closed, a restart gives ${pools(others)} about ${fmt(n)} more experts.`;
  } else if (frees.length) {
    advice = freeAdvice(frees, map, eng, where, pools, more);
  }
  const pick = (k) => { const v = open === k ? null : k; setOpen(v); store.set("gpu-open", v); };
  const move = (e, r) => {
    const seg = e.target.closest(".gpubar__seg");
    const s = seg && r.segs.find((x) => x.key === seg.dataset.k);
    setFocus(s && s.key !== "free" ? s.key : null);
    if (!s) { setTip(null); return; }
    const c = card.current.getBoundingClientRect(), bar = seg.parentElement.getBoundingClientRect();
    setTip({x: Math.min(Math.max(e.clientX - c.left, 130), c.width - 130), y: bar.top - c.top,
            text: `${rows.length > 1 ? `${gpuLabel(r.g)} · ` : ""}${s.label} · ${gpuGb(s.bytes)} · ${fmt((100 * s.bytes) / (r.g.total || 1), 1)}% of the card`});
  };
  return html`<section ref=${card} class=${`card gpumap${one ? " is-one" : ""}`} aria-label=${plain ? "GPUs" : one ? "What fills the GPU" : "What fills the GPUs"}>
    <div class="card__head"><span class="card__title">${plain ? "GPUs" : one ? "What fills the GPU" : "What fills the GPUs"}</span>
      <span class="card__sub">${[one ? "" : `${map.length} GPUs`, `${gb(used)} of ${gb(total, 0)} GB in use`,
                                 map.some((g) => g.measured === "start") ? "as measured at the start" : ""].filter(Boolean).join(" · ")}</span></div>
    ${one || plain ? null : html`<div class="legend legend--sm" onPointerLeave=${() => setFocus(null)}>
      ${GPU_PARTS.map((d) => d.key).concat(["free"]).filter((k) => tot[k] > 0).map((k) => html`
        <span class="legend__item" onPointerOver=${() => setFocus(k === "free" ? null : k)}>
          <i class=${`sw${k === "free" ? " sw--free" : ""}`} style=${`--gm-c:var(--gm-${k})`}></i>${label[k]} <b class="num">${gpuGb(tot[k])}</b></span>`)}</div>`}
    <div class="gpurows" data-focus=${focus || undefined} onPointerLeave=${() => { setFocus(null); setTip(null); }}>
      ${rows.map((r) => {
        const g = r.g, p = g.parts || {}, o = isOpen(r);
        const lent = reading && !g.vision_lent && g.borrow > 0 && p.pool > 0 ? Math.min(100, (100 * g.borrow) / p.pool) : 0;
        const line = html`
          <span class="gpurow__name"><b>${gpuLabel(g)}</b><span>${[gpuName(g), gpuLayers(g)].filter(Boolean).join(" · ")}</span></span>
          <span class="gpurow__track"><span class="gpubar" role="img" onPointerMove=${(e) => move(e, r)}
              aria-label=${`${gpuLabel(g)}: ` + r.segs.map((s) => `${s.label} ${gpuGb(s.bytes)}`).join(", ")}>
              ${r.segs.map((s) => html`<span class="gpubar__seg" data-k=${s.key} style=${`--gm-c:var(--gm-${s.key});flex-grow:${s.bytes / (g.total || 1)}`}>
                ${s.key === "pool" ? html`<i class="gpubar__lent" style=${`width:${lent}%`}></i>` : null}</span>`)}</span>
            ${one ? null : html`<${GpuStats} r=${r.read}/>`}</span>
          <span class="gpurow__used num"><b>${gb(Math.max(0, g.total - (g.free || 0)))}</b><span> / ${gb(g.total, 0)} GB</span>
            ${fold ? html`<${Icon} name="chevron" sm cls=${o ? "chev" : "chev is-closed"}/>` : null}</span>`;
        return html`<div class=${`gpurow${o ? " is-open" : ""}`} key=${r.key}>
          ${fold ? html`<button type="button" class="gpurow__line" aria-expanded=${String(o)} onClick=${() => pick(r.key)}>${line}</button>`
                 : html`<div class="gpurow__line">${line}</div>`}
          ${o ? html`<div class="gpurow__detail">${gpuDetail(g, r.segs, m)}</div>` : null}</div>`;
      })}
    </div>
    ${now ? html`<p class="card__note"><${Icon} name="info" sm/><span>${now}</span></p>` : null}
    ${advice ? html`<p class="card__note card__note--tip"><${Icon} name="info" sm/><span>${advice}</span></p>` : null}
    ${tip ? html`<div class="gputip" role="tooltip" style=${`left:${tip.x}px;top:${tip.y}px`}>${tip.text}</div>` : null}
  </section>`;
}

// ------------------------------------------------------------------ this machine: a meter a reading
// Each reading a row: what it is (and a line under it), a meter where the reading has a top (a share, the card's VRAM,
// the power limit, the RAM; the GPU's heat on a 100 °C scale with ticks where it gets warm and where it slows itself),
// else its last minute - and the figure.  No NVIDIA card: its five rows are left out.
const METRICS = [
  {key: "gpu", label: "GPU active", icon: "gpu", series: "gpu_util", gpu: true,
   tip: "NVIDIA's counter: the share of time any GPU kernel is running. While Mantissa answers it reads 100% - between bursts of work the GPU waits (inside a kernel) for experts from RAM and the CPU. Power shows how hard it really works."},
  {key: "vram", label: "VRAM", icon: "memory", series: "gpu_mem_used", gpu: true},
  {key: "power", label: "Power", icon: "bolt", series: "gpu_power", gpu: true},
  {key: "temp", label: "GPU temp", icon: "thermometer", series: "gpu_temp", gpu: true},
  {key: "pcie", label: "PCIe", icon: "link", series: "gpu_pcie_rx_mb", gpu: true, tone: "info"},
  {key: "cpu", label: "CPU", icon: "cpu", series: "cpu"},
  {key: "ram", label: "System RAM", icon: "layers", series: "ram_used",
   tip: "The memory programs use. The file cache is not counted: model files the system keeps in RAM after a read (the n-gram table among them) are given back whenever a program needs the memory."},
  {key: "disk", label: "Disk read", icon: "disk", series: "disk_read_mb", tone: "info",
   tip: "What the drives read this second. A file the system already holds in RAM (its file cache) needs no read, so a model or n-gram table read before shows 0."},
];
// where a card slows itself to cool off: its own limit as its driver gives it (NVML), else 87 °C, where most do; warm
// from 7 °C before
const HOT = 87;
const hotOf = (r) => (r && r.temp_slow) || HOT;
// "Intel(R) Xeon(R) Processor @ 2.30GHz" -> "Intel Xeon"
const cpuName = (s) => String(s || "").replace(/\((R|TM)\)/gi, "").replace(/\s+@.*$/, "").replace(/\b(CPU|Processor)\b/g, "")
  .replace(/\s+\d+-Core.*$/i, "").replace(/\s+/g, " ").trim();
function Machine({m, gpuEach}) {
  const hw = m.hardware || {}, st = m.hardware_static || {}, eng = m.engine || {}, h = m.history || {};
  // the total (or the mean / the hottest) and its history; with several GPUs the line under it has every GPU's own value -
  // unless the GPU card's rows have them (gpuEach), each figure shown once
  const gpus = hw.gpus || [];
  const multi = gpus.length > 1, each = multi && !gpuEach;
  const hasGpu = !!st.gpu_name || hw.gpu_util != null || hw.gpu_mem_used != null || gpus.length > 0;
  const per = (f) => gpus.map((g) => `GPU ${g.index} ${f(g)}`.replace(/ /g, " ")).join(" · ");
  const gen = hw.gpu_pcie_gen_max || hw.gpu_pcie_gen;
  const link = (g) => `Gen${g.pcie_gen_max || g.pcie_gen || "?"}${g.pcie_width ? ` x${g.pcie_width}` : ""}`;
  const sameLink = gpus.every((g) => link(g) === link(gpus[0]));
  const big = hw.disk_read_mb != null && hw.disk_read_mb >= 1000;
  const frac = (a, b) => (a == null || !b ? null : Math.max(0, Math.min(1, a / b)));
  const gname = gpuName({name: (st.gpu_name || "").split(" + ")[0]});
  const hot = hotOf({temp_slow: hw.gpu_temp_slow});
  // [the figure, its decimals, its unit, the line under the label, the meter's fill (null: the minute's line instead)]
  const v = {
    gpu: [hw.gpu_util, 0, "%", each ? per((g) => (g.util == null ? "–" : `${fmt(g.util)}%`)) : multi ? `mean of ${gpus.length} cards` : gname, frac(hw.gpu_util, 100)],
    vram: [hw.gpu_mem_used == null ? null : hw.gpu_mem_used / GIB, 1, hw.gpu_mem_total ? `/ ${gb(hw.gpu_mem_total, 0)} GB` : "GB",
           each ? per((g) => (g.mem_used == null ? "–" : `${gb(g.mem_used)} GB`)) : (multi ? `${gpus.length} cards · ` : "") + (eng.expert_slots ? `${fmt(eng.expert_slots)} experts cached` : ""),
           frac(hw.gpu_mem_used, hw.gpu_mem_total)],
    power: [hw.gpu_power, 0, hw.gpu_power_limit ? `/ ${fmt(hw.gpu_power_limit)} W` : "W",
            each ? per((g) => (g.power == null ? "–" : `${fmt(g.power)}${g.power_limit ? `/${fmt(g.power_limit)}` : ""} W`))
                 : hw.gpu_power_limit ? `of its limit${multi ? ` (all ${gpus.length} cards)` : ""}` : "",
            frac(hw.gpu_power, hw.gpu_power_limit)],
    temp: [hw.gpu_temp, 0, "°C", each ? per((g) => (g.temp == null ? "–" : `${fmt(g.temp)}°`)) : `${multi ? `hottest of ${gpus.length} cards · ` : ""}${hw.gpu_temp_slow ? "slows itself" : "cards usually slow"} from ${hot} °C`,
           frac(hw.gpu_temp, 100)],
    pcie: [gen ? `Gen${gen}` : null, 0, hw.gpu_pcie_width ? `x${hw.gpu_pcie_width}` : "",
           each ? per((g) => `${sameLink ? "" : `${link(g)} `}${rate(g.pcie_rx_mb)}`)
                : hw.gpu_pcie_rx_mb == null ? "" : `to GPU ${rate(hw.gpu_pcie_rx_mb)}` + (hw.gpu_pcie_gen && gen && hw.gpu_pcie_gen < gen ? ` · idle Gen${hw.gpu_pcie_gen}` : ""), null],
    cpu: [hw.cpu, 0, "%", st.threads ? `${st.cores ? `${st.cores} cores · ` : ""}${st.threads} threads` : "", frac(hw.cpu, 100)],
    ram: [hw.ram_used == null ? null : hw.ram_used / GIB, 1, hw.ram_total ? `/ ${gb(hw.ram_total, 0)} GB` : "GB",
          eng.ram_gb ? `${fmt(+eng.ram_gb, 1)} GB pinned for experts` : "", frac(hw.ram_used, hw.ram_total)],
    disk: hw.disk_read_mb == null ? [null, 0, "", st.psutil ? "" : "needs psutil (setup installs it)", null]
      : [big ? hw.disk_read_mb / 1024 : hw.disk_read_mb, big ? 2 : hw.disk_read_mb < 10 ? 1 : 0, big ? "GB/s" : "MB/s",
         hw.disk_write_mb == null ? "" : `write ${fmt(hw.disk_write_mb, 1)} MB/s`, null],
  };
  const heat = hw.gpu_temp >= hot ? "is-hot" : hw.gpu_temp >= hot - 7 ? "is-warm" : "";
  const sub = [hasGpu ? gname + (multi ? ` ×${gpus.length}` : "") : "no NVIDIA GPU readings", cpuName(st.cpu_name),
               hw.ram_total ? `${gb(hw.ram_total, 0)} GB` : ""].filter(Boolean).join(" · ");
  return html`<section class="card machine" aria-label=${here("This machine", "Your PC")}>
    <div class="card__head"><span class="card__title">${here("This machine", "Your PC")}</span><span class="card__sub">${sub}</span></div>
    <div class="mrows">${METRICS.filter((x) => hasGpu || !x.gpu).map((x) => {
      const [val, d, unit, line, f] = v[x.key];
      return html`<div class=${`mrow mrow--${x.key}`} title=${x.tip}>
        <span class="mrow__ic"><${Icon} name=${x.icon} sm/></span>
        <span class="mrow__l"><b>${x.label}</b><small class=${each && x.gpu ? "is-each" : ""}>${line}</small></span>
        ${f != null ? html`<span class=${`meter2${x.key === "temp" ? ` meter2--temp ${heat}` : ""}`} aria-hidden="true"><i style=${`width:${(100 * f).toFixed(1)}%`}></i>
            ${x.key === "temp" ? html`<b style=${`left:${hot - 7}%`}></b><b class="is-hot" style=${`left:${Math.min(hot, 100)}%`}></b>` : null}</span>`
          : html`<${Spark} values=${(h[x.series] || []).slice(-SPAN)} tone=${x.tone || ""} cls="mrow__spark"/>`}
        <${Mn} v=${val} d=${d} unit=${unit} cls="mrow__v"/></div>`;
    })}</div>
  </section>`;
}

// ------------------------------------------------------------------ recent requests
const API_NAMES = {web: "Chat", openai: "OpenAI", anthropic: "Anthropic"};
const FINISH = {stop: ["ok", "Done"], length: ["ok", "Max tokens"], cancel: ["warn", "Stopped"], disconnect: ["warn", "Closed"], error: ["danger", "Error"]};
function totalsLine(t, lg = {}) {
  if (!t || !t.requests) return "";
  // the loop guard: the loops it saw and what it did about them (/metrics' mantissa:loop_guard_* counters, here only; the
  // request rows say where), or that it is off
  const did = [[lg.penalised, "cut with a short penalty"], [lg.thinking_closed, "closed the thinking"],
               [lg.stopped, "ended the answer"]].filter(([n]) => n > 0).map(([n, s]) => `${fmt(n)} ${s}`);
  // (and across turns: a tool call made again and again with the same result, a note after it)
  const tools = [lg.tool_repeats ? `${fmt(lg.tool_repeats)} repeated tool call${lg.tool_repeats === 1 ? "" : "s"} noted` : "",
                 lg.tool_blocked ? `${fmt(lg.tool_blocked)} blocked` : "",
                 lg.kept_going ? `${fmt(lg.kept_going)} kept going` : "",
                 lg.collapsed ? `${fmt(lg.collapsed)} prompt${lg.collapsed === 1 ? "" : "s"} without the repeats` : ""]
    .filter(Boolean).join(", ");
  const loops = lg.detected ? ` · loop guard: ${fmt(lg.detected)} loop${lg.detected === 1 ? "" : "s"} seen${did.length ? ` (${did.join(", ")})` : ""}${tools ? `, ${tools}` : ""}`
              : tools ? ` · loop guard: ${tools}` : lg.on === false ? " · loop guard off" : "";
  const since = new Date(t.since * 1000).toLocaleString([], {weekday: "short", hour: "2-digit", minute: "2-digit"});
  const read = t.prompt_tokens - t.reused;
  const pSpeed = t.prompt_ms > 0 && read > 0 ? ` at ${fmt(read / (t.prompt_ms / 1000))} tok/s` : "";
  const oSpeed = t.decode_ms > 0 && t.output_tokens > 0 ? ` at ${fmt(t.output_tokens / (t.decode_ms / 1000), 1)} tok/s` : "";
  // (the requests' count is the hero's Requests served)
  return `Since ${since}: ${fmt(read)} prompt tokens read${pSpeed} (${fmt(t.reused)} reused) · ${fmt(t.output_tokens)} written${oSpeed}${loops}`;
}
function Requests({m}) {
  const requests = m.requests || [], kept = m.requests_kept == null ? requests.length : m.requests_kept;
  const rows = requests.slice(0, reqAll.on ? requests.length : 12);
  return html`<section class="card" aria-label="Recent requests">
    <div class="card__head"><span class="card__title">Recent requests</span>
      ${kept > 12 ? html`<button type="button" class="btn btn--secondary btn--sm" onClick=${() => { reqAll.on = !reqAll.on; emit(); }}>
        ${reqAll.on ? "Show fewer" : `Show all ${kept}`}</button>` : null}</div>
    <div class=${`table-wrap${reqAll.on ? " is-all" : ""}`}><table class="table num">
      <thead><tr><th class="l">Time</th><th class="l">Status</th><th>Prompt</th><th title="Prompt tokens the conversation cache already held">Reused</th>
        <th title="Prompt tokens read per second (the reused ones not counted)">Prefill</th><th>Output</th>
        <th title="Answer tokens written per second">Decode</th><th title="While writing the answer: the share of the routed experts that were already in VRAM">VRAM hit</th><th>Took</th></tr></thead>
      <tbody>${rows.length ? rows.map((r) => {
        const [tone, text] = FINISH[r.finish] || ["muted", r.finish || "–"];
        const t = new Date(r.time * 1000).toLocaleTimeString([], {hour: "2-digit", minute: "2-digit", second: "2-digit"});
        const pre = r.prefill_tok_s != null ? r.prefill_tok_s
          : r.prompt_ms > 0 && r.prompt_tokens > (r.reused || 0) ? (r.prompt_tokens - (r.reused || 0)) / (r.prompt_ms / 1000) : null;
        return html`<tr><td class="l">${t}</td><td class="l nowrap"><${Badge} tone=${tone}>${text}<//>
            ${r.api ? html` <span class="table__api">${API_NAMES[r.api] || r.api}</span>` : null}
            ${r.loop_guard && r.loop_guard.length   /* (what the loop guard did in this answer: on hover) */
              ? html` <span class="badge badge--warn" title=${r.loop_guard.join("\n")}>Loop guard</span>` : null}</td>
          <td>${fmt(r.prompt_tokens)}</td><td>${fmt(r.reused)}</td><td>${fmt(pre)}</td><td>${fmt(r.output_tokens)}</td>
          <td class="strong"><${Mn} v=${r.decode_tok_s} d=${1}/></td><td>${r.hit_rate == null ? "–" : `${(r.hit_rate * 100).toFixed(1)}%`}</td>
          <td>${fmt(r.duration_s, 1)} s</td></tr>`;
      }) : html`<tr><td colspan="9" class="l muted">${m.live && (m.live.state === "reading" || m.live.state === "generating")
        ? "None finished yet: the answer being written is listed when it ends" : "No requests yet"}</td></tr>`}</tbody>
    </table></div>
    ${m.totals && m.totals.requests ? html`<p class="card__note">${totalsLine(m.totals, m.loop_guard || {})}</p>` : null}
  </section>`;
}

// ------------------------------------------------------------------ the page
export function MonitorPage() {
  const m = S.metrics;
  const st = status(true), phone = isPhone(), live = (m && m.live) || {};
  const copy = async () => {
    try { await copyText(await fetchReport(), true); toast("success", "Report copied", "Paste it into a GitHub issue - read it first."); }
    catch (e) { toast("error", "No report", e.message, 5000); }
  };
  // the GPU card's rows carry each GPU's readings (several GPUs): the hardware rows then keep their totals
  const reads = (m && (m.hardware || {}).gpus) || [];
  const rowsN = (m && m.gpu_map && m.gpu_map.length) || (reads.length >= GPU_PLAIN_FROM ? reads.length : 0);
  const gpuEach = rowsN > 1 && reads.length > 1;
  // (the status, and how long the request has run)
  const busy = (live.state === "reading" || live.state === "generating") && live.elapsed_s != null && !S.reload;
  return html`<main class="mon">
    ${phone ? html`<header class="chat-head chat-head--float">
        <button type="button" class="glass-btn" aria-label="Chats" onClick=${() => { S.drawer = true; emit(); }}><${Icon} name="menu"/></button>
        <span class="model-btn model-btn--phone">Monitor</span>
        <button type="button" class="glass-btn" aria-label="New chat" onClick=${newChat}><${Icon} name="new-chat"/></button></header>`
      : !S.sideOpen ? html`<header class="chat-head"><div class="chat-head__left">
        <button type="button" class="icon-btn" aria-label="Open the sidebar" title="Open the sidebar" onClick=${() => setSide(true)}><${Icon} name="panel-left"/></button>
        <button type="button" class="icon-btn" aria-label="New chat" title="New chat" onClick=${newChat}><${Icon} name="new-chat"/></button></div></header>` : null}
    <div class="mon__scroll"><div class="mon__page">
      <div class="mon__head">
        <div><h1>Monitor</h1><p>The model, its experts and ${here("this machine", "your PC")}, live.</p></div>
        <div class="mon__acts"><span class=${`pill pill--${st.tone}`} role="status"><i class="status__dot"></i>${st.text}${busy ? ` · ${took(live.elapsed_s)}` : ""}</span>
          <button type="button" class="btn btn--secondary btn--sm" onClick=${copy}><${Icon} name="report" sm/>Copy report</button></div>
      </div>
      ${m ? html`
        <${Banners} m=${m}/>
        <${Readout} m=${m}/>
        <div class="mon__mid"><${Minute} m=${m}/><${RightNow} m=${m}/></div>
        <${ContextCard} m=${m}/>
        <${Machine} m=${m} gpuEach=${gpuEach}/>
        <div class="mon__two"><${Tiers} t=${m.tiers} eng=${m.engine || {}}/><${GpuMap} m=${m}/></div>
        <${Requests} m=${m}/>`
      : html`<div class="card mon__wait">${S.conn === "down" ? "The server is not reachable. It may be starting, or stopped."
                                        : S.conn === "key" ? "This server needs its API key: add it in Settings › Connect your tools."
                                        : "Waiting for the first reading…"}</div>`}
    </div></div>
  </main>`;
}
