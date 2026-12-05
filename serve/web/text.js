// Mantissa's text renderer: Markdown and TeX (as MathML), from Lumo - github.com/Rccrd12/Lumo, MIT
// (Copyright (c) 2026 Louis Raillé, Riccardo Gentili; serve/text/lumo/LICENSE). Built by serve/text/build.mjs: don't edit, rebuild.
var __defProp = Object.defineProperty;
var __defNormalProp = (obj, key, value) => key in obj ? __defProp(obj, key, { enumerable: true, configurable: true, writable: true, value }) : obj[key] = value;
var __publicField = (obj, key, value) => __defNormalProp(obj, typeof key !== "symbol" ? key + "" : key, value);

// serve/text/shims/bridge.ts
var Bridge = {
  openUrl(url) {
    if (/^https?:\/\//i.test(url)) window.open(url, "_blank", "noopener,noreferrer");
  }
};

// serve/text/shims/i18n.ts
var N_ = (key) => key;
function t(key, vars) {
  return vars ? key.replace(/\{(\w+)\}/g, (all, name) => name in vars ? String(vars[name]) : all) : key;
}
var Msg = class {
  constructor(key, vars) {
    __publicField(this, "key");
    __publicField(this, "vars");
    this.key = key;
    this.vars = vars;
  }
  toString() {
    return t(this.key, this.vars);
  }
};
function onLanguageChange(_listener) {
  return () => {
  };
}

// serve/text/lumo/views/dom.ts
var bindings = /* @__PURE__ */ new Set();
var sincePrune = 0;
function read(node, attr) {
  if (attr === "text") return node.nodeType === 3 ? node.data : node.textContent;
  return node.getAttribute(attr);
}
function write(node, attr, value) {
  if (attr === "text") {
    if (node.nodeType === 3) node.data = value;
    else node.textContent = value;
  } else {
    node.setAttribute(attr, value);
  }
}
function bind(node, attr, msg, shown2) {
  bindings.add({ node: new WeakRef(node), attr, msg, shown: shown2 });
  if (++sincePrune >= 500) {
    sincePrune = 0;
    for (const b of bindings) if (!b.node.deref()) bindings.delete(b);
  }
}
function relabel() {
  for (const b of bindings) {
    const node = b.node.deref();
    if (!node || read(node, b.attr) !== b.shown) {
      bindings.delete(b);
      continue;
    }
    const next = String(b.msg);
    if (next !== b.shown) {
      write(node, b.attr, next);
      b.shown = next;
    }
  }
}
onLanguageChange(() => relabel());
function h(tag, attrs = {}, ...children) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v == null || v === false) continue;
    if (v instanceof Msg) {
      const text = String(v);
      write(el, k, text);
      bind(el, k, v, text);
      continue;
    }
    if (k === "class") el.className = String(v);
    else if (k === "text") el.textContent = String(v);
    else if (k.startsWith("on") && typeof v === "function") {
      el.addEventListener(k.slice(2).toLowerCase(), v);
    } else if (k === "style") el.setAttribute("style", String(v));
    else el.setAttribute(k, v === true ? "" : String(v));
  }
  for (const c of children) {
    if (c == null || c === false) continue;
    if (c instanceof Msg) {
      const node = document.createTextNode(String(c));
      bind(node, "text", c, String(c));
      el.append(node);
      continue;
    }
    el.append(typeof c === "string" ? document.createTextNode(c) : c);
  }
  return el;
}
function svg(path, size = 14, opts = {}) {
  const el = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  el.setAttribute("viewBox", "0 0 24 24");
  el.setAttribute("width", String(size));
  el.setAttribute("height", String(size));
  if (size >= 10) {
    el.style.width = el.style.height = `calc(${size}px * var(--icon-scale, 1))`;
    el.style.flex = "none";
  }
  el.setAttribute("aria-hidden", "true");
  const p = document.createElementNS("http://www.w3.org/2000/svg", "path");
  p.setAttribute("d", path);
  if (opts.stroke) {
    p.setAttribute("fill", "none");
    p.setAttribute("stroke", "currentColor");
    p.setAttribute("stroke-width", String(opts.stroke));
    p.setAttribute("stroke-linecap", "round");
    p.setAttribute("stroke-linejoin", "round");
  } else {
    p.setAttribute("fill", opts.fill ?? "currentColor");
    if (opts.evenOdd) p.setAttribute("fill-rule", "evenodd");
  }
  el.append(p);
  return el;
}

// serve/text/lumo/views/icons.ts
var ICONS = {
  // minus (stroke): hides the island into its edge
  minus: "M6.5 12h11",
  // leaf (stroke): the energy-saving leaf, its vein running out as the stem
  leaf: "M20 4c-9 0-15 4-15 10 0 3 2 5 5 5 6 0 10-6 10-15zM4 20l9-9",
  // bubble.left.fill
  bubble: "M12 3.6c-5 0-9 3.3-9 7.4 0 2.3 1.3 4.4 3.3 5.7-.2 1.2-.8 2.4-1.7 3.4 1.9-.2 3.6-.9 4.9-1.9 .8.2 1.6.3 2.5.3 5 0 9-3.3 9-7.5s-4-7.4-9-7.4z",
  // paperclip (stroke)
  paperclip: "M20 11.5 12.2 19.3a5 5 0 0 1-7.1-7.1l8.2-8.2a3.3 3.3 0 0 1 4.7 4.7l-8.2 8.2a1.7 1.7 0 0 1-2.4-2.4l7.4-7.4",
  // chevron.left.forwardslash.chevron.right (stroke)
  code: "M8.5 7 3.5 12l5 5M15.5 7l5 5-5 5M13.5 4.5l-3 15",
  // power (stroke)
  power: "M12 3.5v8M7.1 6.6a7.5 7.5 0 1 0 9.8 0",
  // clock (stroke)
  clock: "M12 3.5a8.5 8.5 0 1 0 0 17 8.5 8.5 0 0 0 0-17zM12 7.5V12l3 2",
  // folder (stroke): what goes with the chat's next question
  folder: "M3.5 7.5V18a1.5 1.5 0 0 0 1.5 1.5h14a1.5 1.5 0 0 0 1.5-1.5V9.5A1.5 1.5 0 0 0 19 8h-7l-2-2.5H5A1.5 1.5 0 0 0 3.5 7v.5z",
  // dot.radiowaves.left.and.right (stroke): what Lumo is listening to
  waves: "M12 10.7a1.3 1.3 0 1 1 0 2.6 1.3 1.3 0 0 1 0-2.6zM8.2 8.2a5.4 5.4 0 0 0 0 7.6M15.8 8.2a5.4 5.4 0 0 1 0 7.6M5.3 5.3a9.5 9.5 0 0 0 0 13.4M18.7 5.3a9.5 9.5 0 0 1 0 13.4",
  // calendar (stroke): the calendar and the services Lumo can listen to
  calendar: "M4.5 6h15v13.5h-15zM4.5 10h15M8.5 3.5v4M15.5 3.5v4",
  // trash (stroke)
  trash: "M4.5 6.5h15M9.5 6.5V4.5h5v2M6.5 6.5l1 13h9l1-13M10.2 10v6.5M13.8 10v6.5",
  // plus
  plus: "M11 4h2v7h7v2h-7v7h-2v-7H4v-2h7V4z",
  // gearshape
  gear: "M12 8.6a3.4 3.4 0 1 0 0 6.8 3.4 3.4 0 0 0 0-6.8zm0 1.8a1.6 1.6 0 1 1 0 3.2 1.6 1.6 0 0 1 0-3.2zM10.9 2h2.2l.35 2.1c.6.17 1.16.4 1.67.71l1.9-1 1.55 1.55-1 1.9c.3.5.54 1.07.7 1.67l2.13.35v2.2l-2.12.35c-.17.6-.4 1.16-.71 1.67l1 1.9-1.55 1.55-1.9-1c-.5.3-1.07.54-1.67.7L13.1 22h-2.2l-.35-2.12c-.6-.17-1.16-.4-1.67-.71l-1.9 1L5.43 18.6l1-1.9c-.3-.5-.54-1.07-.7-1.67L3.6 14.7v-2.2l2.12-.35c.17-.6.4-1.16.71-1.67l-1-1.9 1.55-1.55 1.9 1c.5-.3 1.07-.54 1.67-.7L10.9 2z",
  gearFill: "M10.9 2h2.2l.35 2.1c.6.17 1.16.4 1.67.71l1.9-1 1.55 1.55-1 1.9c.3.5.54 1.07.7 1.67l2.13.35v2.2l-2.12.35c-.17.6-.4 1.16-.71 1.67l1 1.9-1.55 1.55-1.9-1c-.5.3-1.07.54-1.67.7L13.1 22h-2.2l-.35-2.12c-.6-.17-1.16-.4-1.67-.71l-1.9 1L5.43 18.6l1-1.9c-.3-.5-.54-1.07-.7-1.67L3.6 14.7v-2.2l2.12-.35c.17-.6.4-1.16.71-1.67l-1-1.9 1.55-1.55 1.9 1c.5-.3 1.07-.54 1.67-.7L10.9 2zM12 8.2a3.8 3.8 0 1 0 0 7.6 3.8 3.8 0 0 0 0-7.6z",
  // speaker.wave.2
  speakerOn: "M11 4.5 6.5 8.2H3.4v7.6h3.1L11 19.5v-15zm3.2 3a5.3 5.3 0 0 1 0 9 .9.9 0 0 0 .9 1.55 7.1 7.1 0 0 0 0-12.1.9.9 0 0 0-.9 1.55zm2.6-3.1a8.9 8.9 0 0 1 0 15.2.9.9 0 0 0 .92 1.55 10.7 10.7 0 0 0 0-18.3.9.9 0 0 0-.92 1.55z",
  // speaker.slash
  speakerOff: "M11 4.5 6.5 8.2H3.4v7.6h3.1L11 19.5v-15zm3.6 4.1 1.27-1.27 2.33 2.33 2.33-2.33 1.27 1.27L19.47 11l2.33 2.33-1.27 1.27-2.33-2.33-2.33 2.33-1.27-1.27L16.93 11 14.6 8.6z",
  // arrow.up.right
  arrowUpRight: "M8.5 7h8.5v8.5h-2V10.4l-7.1 7.1-1.4-1.4 7.1-7.1H8.5V7z",
  // arrow.clockwise (stroke)
  arrowClockwise: "M19 12a7 7 0 1 1-2.05-4.95M19 4.5V8h-3.5",
  // chevron.right
  chevronRight: "M9 5.5 15.5 12 9 18.5",
  chevronLeft: "M15 5.5 8.5 12 15 18.5",
  // chevron.up
  chevronUp: "M5.5 15 12 8.5 18.5 15",
  // chevron.down
  chevronDown: "M5.5 9 12 15.5 18.5 9",
  // checkmark
  check: "M5 12.5 9.5 17 19 7.5",
  // arrow.up (send)
  arrowUp: "M12 4.5 5.5 11l1.5 1.5 4-4V19.5h2V8.5l4 4L18.5 11 12 4.5z",
  // arrow.down (back to the end of the chat)
  arrowDown: "M12 19.5 18.5 13 17 11.5l-4 4V4.5h-2v11l-4-4L5.5 13 12 19.5z",
  // exclamationmark.triangle (stroke): a problem worth a look, not a failure
  warning: "M10.3 4.4 2.7 17.9a2 2 0 0 0 1.7 3h15.2a2 2 0 0 0 1.7-3L13.7 4.4a2 2 0 0 0-3.4 0zM12 9.5v4M12 17.3v.1",
  // exclamationmark
  bang: "M11 4h2v10h-2V4zm0 12.2h2v2.2h-2v-2.2z",
  // xmark
  xmark: "M6.4 5 12 10.6 17.6 5 19 6.4 13.4 12 19 17.6 17.6 19 12 13.4 6.4 19 5 17.6 10.6 12 5 6.4 6.4 5z",
  // timer
  timer: "M12 4.2a7.8 7.8 0 1 0 0 15.6 7.8 7.8 0 0 0 0-15.6zm0 1.9a5.9 5.9 0 1 1 0 11.8 5.9 5.9 0 0 1 0-11.8zm-.95 2.3v4.2l3.3 2 .95-1.55-2.4-1.45V8.4h-1.85zM9.2 2h5.6v1.7H9.2V2z",
  // ellipsis
  ellipsis: "M6 10.4a1.6 1.6 0 1 0 0 3.2 1.6 1.6 0 0 0 0-3.2zm6 0a1.6 1.6 0 1 0 0 3.2 1.6 1.6 0 0 0 0-3.2zm6 0a1.6 1.6 0 1 0 0 3.2 1.6 1.6 0 0 0 0-3.2z",
  // star.fill
  star: "M12 3.2l2.6 5.55 5.9.82-4.3 4.3 1.05 6.13L12 17.1l-5.25 2.9L7.8 13.87 3.5 9.57l5.9-.82L12 3.2z",
  // square.stack.fill
  stack: "M5 8h14v11.5H5V8zm1.8-3h10.4v1.6H6.8V5zm1.6-2.6h7.2V4H8.4V2.4z",
  // doc.on.doc (copy)
  copy: "M9 3.5h8.5L21 7v10.5H9v-14zm1.8 1.8v10.4h8.4V7.8l-2.5-2.5h-5.9zM3 7.5h4.2v1.8H4.8v10.4h8.4v-2.2H15v4H3v-14z",
  // chevron.up.chevron.down
  chevronUpDown: "M8 9.5 12 5.5l4 4M8 14.5l4 4 4-4",
  // arrow.triangle.pull (stroked)
  pull: "M6 3a2.2 2.2 0 1 1 0 4.4A2.2 2.2 0 0 1 6 3zM6 7.4v9.2M6 16.6a2.2 2.2 0 1 1 0 4.4 2.2 2.2 0 0 1 0-4.4zM18 16.6a2.2 2.2 0 1 1 0 4.4 2.2 2.2 0 0 1 0-4.4zM18 16.6V9a3 3 0 0 0-3-3h-4.5M13 3.5 10.5 6 13 8.5",
  // eye (stroked)
  eye: "M2 12s3.6-6.5 10-6.5S22 12 22 12s-3.6 6.5-10 6.5S2 12 2 12zM12 9a3 3 0 1 0 0 6 3 3 0 0 0 0-6z",
  // checkmark.seal.fill (even-odd)
  seal: "M12 1.8 14.23 3.69 17.1 3.17 18.08 5.92 20.83 6.9 20.31 9.77 22.2 12 20.31 14.23 20.83 17.1 18.08 18.08 17.1 20.83 14.23 20.31 12 22.2 9.77 20.31 6.9 20.83 5.92 18.08 3.17 17.1 3.69 14.23 1.8 12 3.69 9.77 3.17 6.9 5.92 5.92 6.9 3.17 9.77 3.69zM7.4 12.3 8.8 10.9 10.7 12.8 15.2 8.3 16.6 9.7 10.7 15.6z",
  // xmark.octagon.fill (even-odd)
  octagonX: "M21.61 15.98 15.98 21.61 8.02 21.61 2.39 15.98 2.39 8.02 8.02 2.39 15.98 2.39 21.61 8.02zM8.53 7.66 12 11.13 15.47 7.66 16.34 8.53 12.87 12 16.34 15.47 15.47 16.34 12 12.87 8.53 16.34 7.66 15.47 11.13 12 7.66 8.53z",
  // doc.text
  /** A file, drawn as a stroke (the bubble's icons for what went with a question). */
  docLine: "M7 3h7l4 4v14H7zM14 3v4h4M10 12.5h5M10 16h5",
  /** A picture, drawn as a stroke, for a picture file whose own picture isn't there. */
  photo: "M4 5h16v14H4zM4 16l4.5-4.5 4 4 2.5-2.5L20 18M15.5 9.5h.01",
  doc: "M6.5 2.6h7l4 4v14.8h-11V2.6zm6.6 1.6v3.3h3.3l-3.3-3.3zM8.6 11h6.8v1.5H8.6V11zm0 3.4h6.8v1.5H8.6v-1.5z",
  // display (stroke) — the chat's screen button
  display: "M3.5 4.5h17v11.5h-17zM12 16v3.5M8 19.5h8",
  // macwindow (stroke) — a window shared with the chat
  window: "M3.5 5h17v14h-17zM3.5 9h17",
  // globe (stroke) — a browser tab shared with the chat
  globe: "M12 3.5a8.5 8.5 0 1 0 0 17 8.5 8.5 0 0 0 0-17zM3.5 12h17M12 3.5c-2.3 2.4-3.4 5.2-3.4 8.5s1.1 6.1 3.4 8.5M12 3.5c2.3 2.4 3.4 5.2 3.4 8.5s-1.1 6.1-3.4 8.5",
  // lock (stroke) — the address of an agent's browser tab (views/browser-watch.ts)
  lock: "M6.5 11h11v9h-11zM8.8 11V8a3.2 3.2 0 0 1 6.4 0v3",
  // arrow.up.left.and.arrow.down.right (stroke) — a picture opened larger
  expand: "M14.5 4.5h5v5M9.5 19.5h-5v-5M19.5 4.5l-6 6M4.5 19.5l6-6",
  // cursorarrow.click (stroke) — an agent's click, in the agents' browser
  pointer: "M9 9l5 12 1.8-5.2L21 14zM7.2 2.2 8 5.1M5.1 8 2.2 7.2M14 4.1 12 6.1M6.1 12l-2 2",
  // keyboard (stroke) — an agent typing, in the agents' browser
  keyboard: "M3.5 6.5h17v11h-17zM7 10h.01M10.3 10h.01M13.7 10h.01M17 10h.01M7.5 14h9",
  // arrow.down (stroke) — an agent scrolling, in the agents' browser
  scrollDown: "M12 4.5v15M6.5 14l5.5 5.5 5.5-5.5",
  // text.alignleft (stroke) — text selected in another app
  textLines: "M5 6.5h14M5 10.5h14M5 14.5h14M5 18.5h8",
  // Permissions: a shield, outlined like the display and the paperclip.
  shield: "M12 3.2 5 6v5.6c0 4.3 2.9 7.9 7 9.2 4.1-1.3 7-4.9 7-9.2V6l-7-2.8z",
  // stop.fill — the chat's send button while an answer is being written
  stop: "M8 6.5h8A1.5 1.5 0 0 1 17.5 8v8a1.5 1.5 0 0 1-1.5 1.5H8A1.5 1.5 0 0 1 6.5 16V8A1.5 1.5 0 0 1 8 6.5z",
  // pencil (stroke) — edit a message of the chat
  pencil: "M4.5 19.5l1-4.2L15.8 5a1.8 1.8 0 0 1 2.5 0l.7.7a1.8 1.8 0 0 1 0 2.5L8.7 18.5l-4.2 1zM13.8 7l3.2 3.2",
  // mic (stroke) — talk with Gemini Live
  /** Extended Thinking in Gemini Live (views/live.ts). */
  lightbulb: "M9.5 18h5M10.5 21h3M12 3a6 6 0 0 0-3.5 10.9c.7.5 1 1.2 1 2V16h5v-.1c0-.8.3-1.5 1-2A6 6 0 0 0 12 3z",
  mic: "M12 3.5a2.8 2.8 0 0 0-2.8 2.8v5.4a2.8 2.8 0 0 0 5.6 0V6.3A2.8 2.8 0 0 0 12 3.5zM6.5 11.2a5.5 5.5 0 0 0 11 0M12 16.7v3.8",
  // mic.slash (stroke) — the call's microphone, turned off
  micOff: "M14.8 9.6V6.3a2.8 2.8 0 0 0-5.5-.7M9.2 9.2v2.5a2.8 2.8 0 0 0 4.6 2.1M17.5 11.2a5.5 5.5 0 0 1-.7 2.7M6.5 11.2a5.5 5.5 0 0 0 8.9 4.3M12 16.7v3.8M4.5 4.5l15 15",
  // phone.down.fill — end the call
  phoneDown: "M12 9c-3.3 0-6.4 1-8.6 2.8-.6.5-.7 1.3-.3 2l1.2 1.8c.4.6 1.2.8 1.9.5l2.4-1.1c.5-.2.8-.7.8-1.3v-1.6c.8-.3 1.7-.4 2.6-.4s1.8.1 2.6.4v1.6c0 .6.3 1.1.8 1.3l2.4 1.1c.7.3 1.5.1 1.9-.5l1.2-1.8c.4-.7.3-1.5-.3-2C18.4 10 15.3 9 12 9z",
  // play.fill / pause.fill / forward.fill / backward.fill (the closed island's music).
  play: "M7.5 4.8v14.4a.8.8 0 0 0 1.2.7l11.4-7.2a.8.8 0 0 0 0-1.4L8.7 4.1a.8.8 0 0 0-1.2.7z",
  pause: "M6.5 4.5h3.6v15H6.5zM13.9 4.5h3.6v15h-3.6z",
  forward: "M3 6.2v11.6a.7.7 0 0 0 1.1.6L12 13v4.8a.7.7 0 0 0 1.1.6l8.2-5.8a.7.7 0 0 0 0-1.2l-8.2-5.8a.7.7 0 0 0-1.1.6V11L4.1 5.6a.7.7 0 0 0-1.1.6z",
  backward: "M21 6.2v11.6a.7.7 0 0 1-1.1.6L12 13v4.8a.7.7 0 0 1-1.1.6l-8.2-5.8a.7.7 0 0 1 0-1.2l8.2-5.8a.7.7 0 0 1 1.1.6V11l7.9-5.4a.7.7 0 0 1 1.1.6z",
  // square.grid.2x2 (the live activities, folded).
  activities: "M4.5 4.5h6v6h-6zM13.5 4.5h6v6h-6zM4.5 13.5h6v6h-6zM13.5 13.5h6v6h-6z",
  // list.bullet.clipboard (the agent's plan, folded).
  plan: "M8.5 5H6.5A1.5 1.5 0 0 0 5 6.5v12A1.5 1.5 0 0 0 6.5 20h11a1.5 1.5 0 0 0 1.5-1.5v-12A1.5 1.5 0 0 0 17.5 5h-2M9 3.8h6v2.7H9zM8.5 11l1.2 1.2 2-2.2M13.5 11.3h2.5M8.5 15.5h.01M11.5 15.5h4.5",
  // envelope (a new email).
  envelope: "M3.5 6h17v12h-17zM3.8 6.4 12 13l8.2-6.6",
  // wrench (stroke): a tool of the user's own (the Tools tab).
  wrench: "M14.7 6.3a1 1 0 0 0 0 1.4l1.6 1.6a1 1 0 0 0 1.4 0l3.8-3.8a6 6 0 0 1-7.9 7.9l-6.9 6.9a2.1 2.1 0 0 1-3-3l6.9-6.9a6 6 0 0 1 7.9-7.9z",
  // Claude Code in the terminal: a prompt and its cursor.
  terminal: "M4.5 7l5 5-5 5M12 17.5h7.5"
};

// serve/text/lumo/views/math.ts
var SYMBOLS = {
  // Greek
  alpha: "\u03B1",
  beta: "\u03B2",
  gamma: "\u03B3",
  delta: "\u03B4",
  epsilon: "\u03F5",
  varepsilon: "\u03B5",
  zeta: "\u03B6",
  eta: "\u03B7",
  theta: "\u03B8",
  vartheta: "\u03D1",
  iota: "\u03B9",
  kappa: "\u03BA",
  lambda: "\u03BB",
  mu: "\u03BC",
  nu: "\u03BD",
  xi: "\u03BE",
  pi: "\u03C0",
  varpi: "\u03D6",
  rho: "\u03C1",
  varrho: "\u03F1",
  sigma: "\u03C3",
  varsigma: "\u03C2",
  tau: "\u03C4",
  upsilon: "\u03C5",
  phi: "\u03D5",
  varphi: "\u03C6",
  chi: "\u03C7",
  psi: "\u03C8",
  omega: "\u03C9",
  Gamma: "\u0393",
  Delta: "\u0394",
  Theta: "\u0398",
  Lambda: "\u039B",
  Xi: "\u039E",
  Pi: "\u03A0",
  Sigma: "\u03A3",
  Upsilon: "\u03A5",
  Phi: "\u03A6",
  Psi: "\u03A8",
  Omega: "\u03A9",
  // Operators and relations
  cdot: "\u22C5",
  times: "\xD7",
  div: "\xF7",
  pm: "\xB1",
  mp: "\u2213",
  ast: "\u2217",
  star: "\u22C6",
  circ: "\u2218",
  bullet: "\u2022",
  leq: "\u2264",
  le: "\u2264",
  geq: "\u2265",
  ge: "\u2265",
  neq: "\u2260",
  ne: "\u2260",
  approx: "\u2248",
  sim: "\u223C",
  simeq: "\u2243",
  cong: "\u2245",
  equiv: "\u2261",
  propto: "\u221D",
  ll: "\u226A",
  gg: "\u226B",
  prec: "\u227A",
  succ: "\u227B",
  in: "\u2208",
  notin: "\u2209",
  ni: "\u220B",
  subset: "\u2282",
  supset: "\u2283",
  subseteq: "\u2286",
  supseteq: "\u2287",
  cup: "\u222A",
  cap: "\u2229",
  setminus: "\u2216",
  emptyset: "\u2205",
  varnothing: "\u2205",
  forall: "\u2200",
  exists: "\u2203",
  nexists: "\u2204",
  neg: "\xAC",
  lnot: "\xAC",
  land: "\u2227",
  wedge: "\u2227",
  lor: "\u2228",
  vee: "\u2228",
  oplus: "\u2295",
  otimes: "\u2297",
  odot: "\u2299",
  ominus: "\u2296",
  perp: "\u22A5",
  leqslant: "\u2A7D",
  geqslant: "\u2A7E",
  lesssim: "\u2272",
  gtrsim: "\u2273",
  nleq: "\u2270",
  ngeq: "\u2271",
  triangleq: "\u225C",
  doteq: "\u2250",
  coloneqq: "\u2254",
  asymp: "\u224D",
  models: "\u22A8",
  vdash: "\u22A2",
  dashv: "\u22A3",
  therefore: "\u2234",
  because: "\u2235",
  subsetneq: "\u228A",
  supsetneq: "\u228B",
  nsubseteq: "\u2288",
  sqsubseteq: "\u2291",
  sqcup: "\u2294",
  sqcap: "\u2293",
  uplus: "\u228E",
  owns: "\u220B",
  complement: "\u2201",
  bigcup: "\u22C3",
  bigcap: "\u22C2",
  bigoplus: "\u2A01",
  bigotimes: "\u2A02",
  bigodot: "\u2A00",
  biguplus: "\u2A04",
  bigsqcup: "\u2A06",
  bigvee: "\u22C1",
  bigwedge: "\u22C0",
  diamond: "\u22C4",
  lozenge: "\u25CA",
  blacksquare: "\u25A0",
  Box: "\u25A1",
  wp: "\u2118",
  imath: "\u0131",
  jmath: "\u0237",
  varkappa: "\u03F0",
  digamma: "\u03DD",
  colon: ":",
  cdotp: "\xB7",
  ldotp: ".",
  backslash: "\u2216",
  lvert: "|",
  rvert: "|",
  lVert: "\u2016",
  rVert: "\u2016",
  lbrack: "[",
  rbrack: "]",
  sharp: "\u266F",
  flat: "\u266D",
  natural: "\u266E",
  bowtie: "\u22C8",
  amalg: "\u2A3F",
  wr: "\u2240",
  oslash: "\u2298",
  parallel: "\u2225",
  mid: "\u2223",
  nmid: "\u2224",
  top: "\u22A4",
  bot: "\u22A5",
  // Calculus and the rest
  infty: "\u221E",
  partial: "\u2202",
  nabla: "\u2207",
  sum: "\u2211",
  prod: "\u220F",
  coprod: "\u2210",
  int: "\u222B",
  iint: "\u222C",
  iiint: "\u222D",
  oint: "\u222E",
  sqrt: "\u221A",
  ell: "\u2113",
  hbar: "\u210F",
  Re: "\u211C",
  Im: "\u2111",
  aleph: "\u2135",
  angle: "\u2220",
  degree: "\xB0",
  prime: "\u2032",
  dagger: "\u2020",
  triangle: "\u25B3",
  square: "\u25A1",
  checkmark: "\u2713",
  // Arrows
  to: "\u2192",
  rightarrow: "\u2192",
  leftarrow: "\u2190",
  gets: "\u2190",
  leftrightarrow: "\u2194",
  Rightarrow: "\u21D2",
  Leftarrow: "\u21D0",
  Leftrightarrow: "\u21D4",
  implies: "\u27F9",
  impliedby: "\u27F8",
  iff: "\u27FA",
  mapsto: "\u21A6",
  longrightarrow: "\u27F6",
  longleftarrow: "\u27F5",
  uparrow: "\u2191",
  downarrow: "\u2193",
  nearrow: "\u2197",
  searrow: "\u2198",
  hookrightarrow: "\u21AA",
  rightharpoonup: "\u21C0",
  Longrightarrow: "\u27F9",
  Longleftarrow: "\u27F8",
  Longleftrightarrow: "\u27FA",
  longleftrightarrow: "\u27F7",
  longmapsto: "\u27FC",
  Uparrow: "\u21D1",
  Downarrow: "\u21D3",
  updownarrow: "\u2195",
  nwarrow: "\u2196",
  swarrow: "\u2199",
  leadsto: "\u21DD",
  rightleftharpoons: "\u21CC",
  leftharpoonup: "\u21BC",
  hookleftarrow: "\u21A9",
  rightrightarrows: "\u21C9",
  circlearrowright: "\u21BB",
  // Dots, brackets, spaces
  dots: "\u2026",
  ldots: "\u2026",
  dotsc: "\u2026",
  dotsb: "\u22EF",
  dotsm: "\u22EF",
  dotsi: "\u22EF",
  dotso: "\u2026",
  cdots: "\u22EF",
  vdots: "\u22EE",
  ddots: "\u22F1",
  langle: "\u27E8",
  rangle: "\u27E9",
  lfloor: "\u230A",
  rfloor: "\u230B",
  lceil: "\u2308",
  rceil: "\u2309",
  lbrace: "{",
  rbrace: "}",
  vert: "|",
  Vert: "\u2016",
  "|": "\u2016",
  "{": "{",
  "}": "}",
  "%": "%",
  "$": "$",
  "&": "&",
  "#": "#",
  _: "_",
  quad: "\u2003",
  qquad: "\u2003\u2003",
  ",": "\u2009",
  ":": "\u205F",
  ";": "\u2004",
  "!": "",
  " ": " ",
  enspace: "\u2002",
  thinspace: "\u2009",
  medspace: "\u205F",
  thickspace: "\u2004",
  ">": "\u205F",
  negthinspace: "",
  // The number sets that notes define as macros of their own: \R, \N…
  R: "\u211D",
  N: "\u2115",
  Z: "\u2124",
  Q: "\u211A",
  C: "\u2102",
  // More Greek: the capitals that look Latin, the slanted capitals, Hebrew.
  Alpha: "A",
  Beta: "B",
  Epsilon: "E",
  Zeta: "Z",
  Eta: "H",
  Iota: "I",
  Kappa: "K",
  Mu: "M",
  Nu: "N",
  Omicron: "O",
  omicron: "\u03BF",
  Rho: "P",
  Tau: "T",
  Chi: "X",
  varGamma: "\u{1D6E4}",
  varDelta: "\u{1D6E5}",
  varTheta: "\u{1D6E9}",
  varLambda: "\u{1D6EC}",
  varXi: "\u{1D6EF}",
  varPi: "\u{1D6F1}",
  varSigma: "\u{1D6F4}",
  varUpsilon: "\u{1D6F6}",
  varPhi: "\u{1D6F7}",
  varPsi: "\u{1D6F9}",
  varOmega: "\u{1D6FA}",
  beth: "\u2136",
  gimel: "\u2137",
  daleth: "\u2138",
  // Letter-like symbols
  hslash: "\u210F",
  eth: "\xF0",
  mho: "\u2127",
  Finv: "\u2132",
  Game: "\u2141",
  Bbbk: "\u{1D55C}",
  backprime: "\u2035",
  // Operations
  ddagger: "\u2021",
  ddag: "\u2021",
  dag: "\u2020",
  Dagger: "\u2021",
  centerdot: "\u22C5",
  bigcirc: "\u25EF",
  bigtriangleup: "\u25B3",
  bigtriangledown: "\u25BD",
  triangleleft: "\u25C3",
  triangleright: "\u25B9",
  lhd: "\u22B2",
  rhd: "\u22B3",
  unlhd: "\u22B4",
  unrhd: "\u22B5",
  boxplus: "\u229E",
  boxminus: "\u229F",
  boxtimes: "\u22A0",
  boxdot: "\u22A1",
  circledast: "\u229B",
  circledcirc: "\u229A",
  circleddash: "\u229D",
  curlyvee: "\u22CE",
  curlywedge: "\u22CF",
  divideontimes: "\u22C7",
  dotplus: "\u2214",
  doublebarwedge: "\u2A5E",
  intercal: "\u22BA",
  leftthreetimes: "\u22CB",
  rightthreetimes: "\u22CC",
  ltimes: "\u22C9",
  rtimes: "\u22CA",
  smallsetminus: "\u2216",
  veebar: "\u22BB",
  barwedge: "\u22BC",
  Cap: "\u22D2",
  Cup: "\u22D3",
  minus: "\u2212",
  bigsqcap: "\u2A05",
  gt: ">",
  lt: "<",
  // Relations, and their negations
  approxeq: "\u224A",
  backsim: "\u223D",
  backsimeq: "\u22CD",
  bumpeq: "\u224F",
  Bumpeq: "\u224E",
  circeq: "\u2257",
  curlyeqprec: "\u22DE",
  curlyeqsucc: "\u22DF",
  doteqdot: "\u2251",
  Doteq: "\u2251",
  eqcirc: "\u2256",
  eqsim: "\u2242",
  eqslantgtr: "\u2A96",
  eqslantless: "\u2A95",
  fallingdotseq: "\u2252",
  risingdotseq: "\u2253",
  geqq: "\u2267",
  leqq: "\u2266",
  ggg: "\u22D9",
  gggtr: "\u22D9",
  lll: "\u22D8",
  llless: "\u22D8",
  gnapprox: "\u2A8A",
  gneq: "\u2A88",
  gneqq: "\u2269",
  gnsim: "\u22E7",
  gtrapprox: "\u2A86",
  gtrdot: "\u22D7",
  gtreqless: "\u22DB",
  gtreqqless: "\u2A8C",
  gtrless: "\u2277",
  lessapprox: "\u2A85",
  lessdot: "\u22D6",
  lesseqgtr: "\u22DA",
  lesseqqgtr: "\u2A8B",
  lessgtr: "\u2276",
  lnapprox: "\u2A89",
  lneq: "\u2A87",
  lneqq: "\u2268",
  lnsim: "\u22E6",
  ncong: "\u2247",
  ngtr: "\u226F",
  nless: "\u226E",
  nprec: "\u2280",
  nsucc: "\u2281",
  npreceq: "\u22E0",
  nsucceq: "\u22E1",
  nsim: "\u2241",
  nparallel: "\u2226",
  nshortmid: "\u2224",
  nshortparallel: "\u2226",
  nsupseteq: "\u2289",
  nsubset: "\u2284",
  nsupset: "\u2285",
  ntriangleleft: "\u22EA",
  ntriangleright: "\u22EB",
  ntrianglelefteq: "\u22EC",
  ntrianglerighteq: "\u22ED",
  nvdash: "\u22AC",
  nvDash: "\u22AD",
  nVdash: "\u22AE",
  nVDash: "\u22AF",
  precapprox: "\u2AB7",
  preccurlyeq: "\u227C",
  preceq: "\u2AAF",
  precsim: "\u227E",
  precnsim: "\u22E8",
  precneqq: "\u2AB5",
  succapprox: "\u2AB8",
  succcurlyeq: "\u227D",
  succeq: "\u2AB0",
  succsim: "\u227F",
  succnsim: "\u22E9",
  succneqq: "\u2AB6",
  sqsubset: "\u228F",
  sqsupset: "\u2290",
  sqsupseteq: "\u2292",
  Subset: "\u22D0",
  Supset: "\u22D1",
  subseteqq: "\u2AC5",
  supseteqq: "\u2AC6",
  subsetneqq: "\u2ACB",
  supsetneqq: "\u2ACC",
  thicksim: "\u223C",
  thickapprox: "\u2248",
  trianglelefteq: "\u22B4",
  trianglerighteq: "\u22B5",
  vartriangle: "\u25B3",
  vartriangleleft: "\u22B2",
  vartriangleright: "\u22B3",
  vDash: "\u22A8",
  Vdash: "\u22A9",
  Vvdash: "\u22AA",
  smile: "\u2323",
  frown: "\u2322",
  between: "\u226C",
  pitchfork: "\u22D4",
  shortmid: "\u2223",
  shortparallel: "\u2225",
  varpropto: "\u221D",
  backepsilon: "\u03F6",
  notni: "\u220C",
  nni: "\u220C",
  multimap: "\u22B8",
  eqqcolon: "\u2255",
  coloneq: "\u2254",
  Coloneqq: "\u2A74",
  eqcolon: "\u2255",
  lesseqslant: "\u2A7D",
  nleqslant: "\u2A7D\u0338",
  ngeqslant: "\u2A7E\u0338",
  nleqq: "\u2270",
  ngeqq: "\u2271",
  gtreqslant: "\u2A96",
  nmodels: "\u22AD",
  sqsubsetneq: "\u22E4",
  // Arrows
  Lleftarrow: "\u21DA",
  Rrightarrow: "\u21DB",
  Lsh: "\u21B0",
  Rsh: "\u21B1",
  curvearrowleft: "\u21B6",
  curvearrowright: "\u21B7",
  circlearrowleft: "\u21BA",
  downdownarrows: "\u21CA",
  upuparrows: "\u21C8",
  leftleftarrows: "\u21C7",
  leftrightarrows: "\u21C6",
  rightleftarrows: "\u21C4",
  leftrightharpoons: "\u21CB",
  leftrightsquigarrow: "\u21AD",
  rightsquigarrow: "\u21DD",
  looparrowleft: "\u21AB",
  looparrowright: "\u21AC",
  twoheadleftarrow: "\u219E",
  twoheadrightarrow: "\u21A0",
  leftarrowtail: "\u21A2",
  rightarrowtail: "\u21A3",
  downharpoonleft: "\u21C3",
  downharpoonright: "\u21C2",
  upharpoonleft: "\u21BF",
  upharpoonright: "\u21BE",
  restriction: "\u21BE",
  leftharpoondown: "\u21BD",
  rightharpoondown: "\u21C1",
  nleftarrow: "\u219A",
  nrightarrow: "\u219B",
  nLeftarrow: "\u21CD",
  nRightarrow: "\u21CF",
  nleftrightarrow: "\u21AE",
  nLeftrightarrow: "\u21CE",
  Updownarrow: "\u21D5",
  dashrightarrow: "\u21E2",
  dashleftarrow: "\u21E0",
  mapsfrom: "\u21A4",
  Longmapsto: "\u27FE",
  longmapsfrom: "\u27FB",
  righttoleftarrow: "\u21C4",
  // Big operators and integrals
  iiiint: "\u2A0C",
  oiint: "\u222F",
  oiiint: "\u2230",
  intop: "\u222B",
  smallint: "\u222B",
  bigplus: "\u2A01",
  // Brackets
  llbracket: "\u27E6",
  rrbracket: "\u27E7",
  lgroup: "\u27EE",
  rgroup: "\u27EF",
  ulcorner: "\u231C",
  urcorner: "\u231D",
  llcorner: "\u231E",
  lrcorner: "\u231F",
  lmoustache: "\u23B0",
  rmoustache: "\u23B1",
  lparen: "(",
  rparen: ")",
  // Shapes, suits and the rest
  measuredangle: "\u2221",
  sphericalangle: "\u2222",
  bigstar: "\u2605",
  blacklozenge: "\u29EB",
  blacktriangle: "\u25B2",
  blacktriangledown: "\u25BC",
  blacktriangleleft: "\u25C0",
  blacktriangleright: "\u25B6",
  triangledown: "\u25BF",
  clubsuit: "\u2663",
  diamondsuit: "\u2662",
  heartsuit: "\u2661",
  spadesuit: "\u2660",
  varclubsuit: "\u2667",
  vardiamondsuit: "\u2666",
  varheartsuit: "\u2665",
  varspadesuit: "\u2664",
  Diamond: "\u25CA",
  maltese: "\u2720",
  surd: "\u221A",
  copyright: "\xA9",
  textcopyright: "\xA9",
  pounds: "\xA3",
  yen: "\xA5",
  euro: "\u20AC",
  S: "\xA7",
  P: "\xB6",
  textdegree: "\xB0",
  circledR: "\xAE",
  circledS: "\u24C8",
  hdots: "\u2026",
  iddots: "\u22F0",
  adots: "\u22F0",
  And: "&",
  infin: "\u221E",
  diameter: "\u2300",
  Diamondblack: "\u25C6",
  textasciitilde: "~",
  textbackslash: "\\",
  textbar: "|",
  textendash: "\u2013",
  textemdash: "\u2014"
};
var FUNCTIONS = /* @__PURE__ */ new Set([
  "sin",
  "cos",
  "tan",
  "cot",
  "sec",
  "csc",
  "arcsin",
  "arccos",
  "arctan",
  "sinh",
  "cosh",
  "tanh",
  "log",
  "ln",
  "lg",
  "exp",
  "lim",
  "liminf",
  "limsup",
  "max",
  "min",
  "sup",
  "inf",
  "det",
  "dim",
  "ker",
  "deg",
  "gcd",
  "arg",
  "Pr",
  "mod",
  "rank",
  "tr",
  "sgn",
  "hom",
  "lcm",
  "Tr",
  "diag",
  "argmax",
  "argmin",
  "span",
  "Var",
  "Cov",
  "erf",
  "csch",
  "sech",
  "coth",
  "arccot",
  "arcsec",
  "arccsc",
  "sh",
  "ch",
  "th",
  "tg",
  "ctg",
  "cth",
  "arctg",
  "arcctg",
  "injlim",
  "projlim",
  "codim",
  "id",
  "sign",
  "ord",
  "lub",
  "glb",
  "Ker",
  "Im",
  "End",
  "Aut",
  "Hom",
  "supp",
  "dom",
  "cod",
  "card",
  "rk",
  "Res",
  "vol",
  "corr",
  "plim",
  "esssup",
  "essinf",
  "adj",
  "proj"
]);
var ACCENTS = {
  vec: "\u2192",
  hat: "\u02C6",
  tilde: "\u02DC",
  dot: "\u02D9",
  ddot: "\xA8",
  dddot: "\u22EF",
  acute: "\xB4",
  grave: "`",
  check: "\u02C7",
  breve: "\u02D8",
  bar: "\xAF",
  mathring: "\u02DA"
};
var WIDE_ACCENTS = {
  widehat: "\u0302",
  widetilde: "\u0303",
  widecheck: "\u030C",
  overrightarrow: "\u2192",
  overleftarrow: "\u2190",
  overleftrightarrow: "\u2194",
  Overrightarrow: "\u21D2",
  overgroup: "\u23E0",
  overlinesegment: "\u2194"
};
var WIDE_DRAWN = { "\u0303": "mx-widetilde", "\u030C": "mx-widecheck" };
var UNDER_ACCENTS = {
  underrightarrow: "\u2192",
  underleftarrow: "\u2190",
  underleftrightarrow: "\u2194",
  undergroup: "\u23E1",
  utilde: "\u02DC"
};
var DOUBLE = {
  C: "\u2102",
  H: "\u210D",
  N: "\u2115",
  P: "\u2119",
  Q: "\u211A",
  R: "\u211D",
  Z: "\u2124"
};
function doubleStruck(c) {
  if (DOUBLE[c]) return DOUBLE[c];
  if (/[A-Z]/.test(c)) return String.fromCodePoint(120120 + c.charCodeAt(0) - 65);
  if (/[a-z]/.test(c)) return String.fromCodePoint(120146 + c.charCodeAt(0) - 97);
  if (/[0-9]/.test(c)) return String.fromCodePoint(120792 + c.charCodeAt(0) - 48);
  return c;
}
function script(c) {
  const special = { B: "\u212C", E: "\u2130", F: "\u2131", H: "\u210B", I: "\u2110", L: "\u2112", M: "\u2133", R: "\u211B" };
  if (special[c]) return special[c];
  if (/[A-Z]/.test(c)) return String.fromCodePoint(119964 + c.charCodeAt(0) - 65);
  return c;
}
function fraktur(c) {
  const special = { C: "\u212D", H: "\u210C", I: "\u2111", R: "\u211C", Z: "\u2128" };
  if (special[c]) return special[c];
  if (/[A-Z]/.test(c)) return String.fromCodePoint(120068 + c.charCodeAt(0) - 65);
  if (/[a-z]/.test(c)) return String.fromCodePoint(120094 + c.charCodeAt(0) - 97);
  return c;
}
var DELIMS = {
  "(": "(",
  ")": ")",
  "[": "[",
  "]": "]",
  "|": "|",
  "/": "/",
  "<": "\u27E8",
  ">": "\u27E9",
  "\\{": "{",
  "\\}": "}",
  "\\|": "\u2016",
  "\\lbrace": "{",
  "\\rbrace": "}",
  "\\langle": "\u27E8",
  "\\rangle": "\u27E9",
  "\\vert": "|",
  "\\Vert": "\u2016",
  "\\lvert": "|",
  "\\rvert": "|",
  "\\lVert": "\u2016",
  "\\rVert": "\u2016",
  "\\lfloor": "\u230A",
  "\\rfloor": "\u230B",
  "\\lceil": "\u2308",
  "\\rceil": "\u2309",
  "\\lbrack": "[",
  "\\rbrack": "]",
  "\\backslash": "\u2216",
  "\\uparrow": "\u2191",
  "\\downarrow": "\u2193",
  "\\.": "",
  ".": ""
};
var BIG_SIZES = {
  big: 1.2,
  bigl: 1.2,
  bigr: 1.2,
  bigm: 1.2,
  Big: 1.6,
  Bigl: 1.6,
  Bigr: 1.6,
  Bigm: 1.6,
  bigg: 2,
  biggl: 2,
  biggr: 2,
  biggm: 2,
  Bigg: 2.4,
  Biggl: 2.4,
  Biggr: 2.4,
  Biggm: 2.4
};
var ENVIRONMENTS = {
  matrix: { open: "", close: "", kind: "matrix" },
  smallmatrix: { open: "", close: "", kind: "matrix" },
  array: { open: "", close: "", kind: "matrix" },
  subarray: { open: "", close: "", kind: "matrix" },
  pmatrix: { open: "(", close: ")", kind: "matrix" },
  bmatrix: { open: "[", close: "]", kind: "matrix" },
  Bmatrix: { open: "{", close: "}", kind: "matrix" },
  vmatrix: { open: "|", close: "|", kind: "matrix" },
  Vmatrix: { open: "\u2016", close: "\u2016", kind: "matrix" },
  cases: { open: "{", close: "", kind: "cases", align: "l" },
  dcases: { open: "{", close: "", kind: "cases", align: "l" },
  rcases: { open: "", close: "}", kind: "cases", align: "l" },
  aligned: { open: "", close: "", kind: "aligned", align: "rl" },
  align: { open: "", close: "", kind: "aligned", align: "rl" },
  alignat: { open: "", close: "", kind: "aligned", align: "rl" },
  alignedat: { open: "", close: "", kind: "aligned", align: "rl" },
  flalign: { open: "", close: "", kind: "aligned", align: "rl" },
  eqnarray: { open: "", close: "", kind: "aligned", align: "rcl" },
  split: { open: "", close: "", kind: "aligned", align: "rl" },
  gather: { open: "", close: "", kind: "aligned", align: "c" },
  gathered: { open: "", close: "", kind: "aligned", align: "c" },
  equation: { open: "", close: "", kind: "aligned", align: "c" },
  multline: { open: "", close: "", kind: "aligned", align: "c" }
};
var BIG_OPERATORS = /* @__PURE__ */ new Set(["\u2211", "\u220F", "\u2210", "\u22C3", "\u22C2", "\u2A01", "\u2A02", "\u2A00", "\u2A04", "\u2A06", "\u2A05", "\u22C1", "\u22C0"]);
var LIMIT_FUNCTIONS = /* @__PURE__ */ new Set(["lim", "liminf", "limsup", "max", "min", "sup", "inf", "argmax", "argmin", "injlim", "projlim", "det", "gcd", "Pr", "plim", "esssup", "essinf"]);
function environmentEnd(s, from) {
  const re = /\\(begin|end)\s*\{[^}]*\}/g;
  re.lastIndex = from;
  let depth2 = 1;
  let m2;
  while (m2 = re.exec(s)) {
    depth2 += m2[1] === "begin" ? 1 : -1;
    if (depth2 === 0) return { start: m2.index, end: m2.index + m2[0].length };
  }
  return null;
}
function splitTop(body, at) {
  const parts = [];
  let depth2 = 0;
  let from = 0;
  for (let i = 0; i < body.length; i++) {
    const c = body[i];
    if (c === "{") depth2++;
    else if (c === "}") depth2--;
    else if (c === "\\") {
      if (body.startsWith("\\begin", i)) depth2++;
      else if (body.startsWith("\\end", i)) depth2--;
      if (body[i + 1] === "\\" && at === "row" && depth2 === 0) {
        parts.push(body.slice(from, i));
        i += 2;
        const space = /^\s*\[[^\]]*\]/.exec(body.slice(i));
        if (space) i += space[0].length;
        from = i;
        i--;
        continue;
      }
      i++;
    } else if (c === "&" && at === "cell" && depth2 === 0) {
      parts.push(body.slice(from, i));
      from = i + 1;
    }
  }
  parts.push(body.slice(from));
  return parts;
}
var Parser = class _Parser {
  constructor(s) {
    __publicField(this, "i", 0);
    /** How many one-argument \braket{a} drew their argument twice. */
    __publicField(this, "doubled", 0);
    __publicField(this, "s");
    /** How many \left are open: only then does \right end what is being read. */
    __publicField(this, "fences", 0);
    this.s = s;
  }
  parse() {
    const out = [];
    while (this.i < this.s.length) {
      const c = this.s[this.i];
      if (c === "}") break;
      if (/\s/.test(c)) {
        this.i++;
        continue;
      }
      if (this.fences > 0 && /^\\right(?![A-Za-z])/.test(this.s.slice(this.i, this.i + 7))) break;
      if (c === "^" || c === "_") {
        this.i++;
        const arg = this.atom();
        const last = out.pop() ?? null;
        if (c === "^" && last?.t !== "sup" && isPrimes(arg)) {
          if (last) out.push(last);
          out.push(...primes(arg));
          continue;
        }
        const node = last && last.t === "sup" && (c === "^" ? !last.sup : !last.sub) ? last : { t: "sup", base: last, sup: null, sub: null };
        if (c === "^") node.sup = arg;
        else node.sub = arg;
        out.push(node);
        continue;
      }
      const atom = this.atom();
      if (atom) out.push(atom);
    }
    return out;
  }
  /** The whole formula: a "}" with no "{" is skipped, not the end of it. */
  parseAll() {
    const out = this.parse();
    while (this.i < this.s.length) {
      this.i++;
      out.push(...this.parse());
    }
    return out;
  }
  group() {
    this.i++;
    const fences = this.fences;
    this.fences = 0;
    const c = this.parse();
    this.fences = fences;
    if (this.s[this.i] === "}") this.i++;
    return { t: "group", c };
  }
  /** One argument: a group, a command, or one character. */
  atom() {
    const s = this.s;
    while (/\s/.test(s[this.i] ?? "")) this.i++;
    if (this.i >= s.length) return null;
    const c = s[this.i];
    if (c === "{") return this.group();
    if (c === "\\") return this.command();
    if (c === "'") {
      this.i++;
      return { t: "sym", v: "\u2032", upright: true };
    }
    this.i++;
    if (c === "~") return { t: "sym", v: " ", upright: true };
    if (c === "&") return null;
    if (c === "-") return { t: "sym", v: "\u2212", upright: true };
    return { t: "sym", v: c, upright: !/[A-Za-z]/.test(c) };
  }
  name() {
    const s = this.s;
    this.i++;
    const m2 = /^[A-Za-z]+/.exec(s.slice(this.i));
    if (m2) {
      this.i += m2[0].length;
      if (s[this.i] === "*") this.i++;
      return m2[0];
    }
    return s[this.i++] ?? "";
  }
  /** A delimiter after \left, \right, \middle or \big: "(" or "\langle", "." for none. */
  delimiter() {
    while (/\s/.test(this.s[this.i] ?? "")) this.i++;
    const s = this.s;
    if (s[this.i] === "\\") {
      const m2 = /^\\([A-Za-z]+|.)/.exec(s.slice(this.i));
      if (!m2) return "";
      this.i += m2[0].length;
      return DELIMS[m2[0]] ?? SYMBOLS[m2[1]] ?? "";
    }
    const c = s[this.i++] ?? "";
    return DELIMS[c] ?? c;
  }
  /** A braced argument read as words, unparsed: \color{red}, \hspace{1em}… */
  raw() {
    while (/\s/.test(this.s[this.i] ?? "")) this.i++;
    if (this.s[this.i] !== "{") return "";
    let depth2 = 0;
    const start = this.i + 1;
    for (; this.i < this.s.length; this.i++) {
      if (this.s[this.i] === "{") depth2++;
      else if (this.s[this.i] === "}" && --depth2 === 0) break;
    }
    const words = this.s.slice(start, this.i);
    this.i++;
    return words;
  }
  command() {
    const name = this.name();
    const arg = () => this.atom() ?? { t: "group", c: [] };
    switch (name) {
      case "frac":
      case "cfrac":
        return { t: "frac", num: arg(), den: arg() };
      case "dfrac":
      case "tfrac":
        return { t: "frac", num: arg(), den: arg(), size: name === "dfrac" ? "display" : "text" };
      case "binom":
      case "dbinom":
      case "tbinom": {
        const top = arg();
        const bottom = arg();
        const size = name === "dbinom" ? "display" : name === "tbinom" ? "text" : void 0;
        return { t: "fence", open: "(", body: [{ t: "frac", num: top, den: bottom, line: false, size }], close: ")" };
      }
      case "pmod":
        return { t: "group", c: [{ t: "sym", v: "\u2003", upright: true }, this.fenced("(", { t: "group", c: [{ t: "op", name: "mod" }, arg()] }, ")")] };
      case "bmod":
        return { t: "group", c: [{ t: "sym", v: "\u205F", upright: true }, { t: "op", name: "mod" }, { t: "sym", v: "\u205F", upright: true }] };
      case "cancel":
      case "bcancel":
      case "xcancel":
      case "sout":
        return { t: "cancel", kind: name, body: arg() };
      case "substack": {
        const rows = splitTop(this.raw(), "row").map((r) => [{ t: "group", c: new _Parser(r.trim()).parseAll() }]);
        return { t: "matrix", rows, open: "", close: "", align: ["c"], kind: "matrix", small: true };
      }
      case "displaystyle":
      case "textstyle": {
        const body = { t: "group", c: this.parse() };
        return { t: "style", style: name === "displaystyle" ? "display" : "textstyle", body };
      }
      case "sqrt": {
        let index = null;
        if (this.s[this.i] === "[") {
          const end = this.s.indexOf("]", this.i);
          if (end > 0) {
            index = { t: "group", c: new _Parser(this.s.slice(this.i + 1, end)).parse() };
            this.i = end + 1;
          }
        }
        return { t: "sqrt", body: arg(), index };
      }
      case "overline":
        return { t: "over", body: arg() };
      case "underline":
        return { t: "over", body: arg(), under: true };
      // \vect{v} and \vv{v}: the vector macros of many notes and packages.
      case "vect":
      case "vv":
      case "Vec":
        return { t: "accent", mark: ACCENTS.vec, body: arg() };
      case "overbrace":
        return { t: "stack", top: { t: "sym", v: "\u23DE", upright: true }, body: arg(), bottom: null };
      case "underbrace":
        return { t: "stack", top: null, body: arg(), bottom: { t: "sym", v: "\u23DF", upright: true } };
      case "overset":
      case "stackrel": {
        const top = arg();
        return { t: "stack", top, body: arg(), bottom: null };
      }
      case "underset": {
        const bottom = arg();
        return { t: "stack", top: null, body: arg(), bottom };
      }
      case "xrightarrow":
      case "xleftarrow":
      case "xRightarrow":
      case "xLeftarrow":
      case "xleftrightarrow": {
        const below = this.optional();
        const arrows = { xrightarrow: "\u27F6", xleftarrow: "\u27F5", xRightarrow: "\u27F9", xLeftarrow: "\u27F8", xleftrightarrow: "\u27F7" };
        return { t: "stack", top: arg(), body: { t: "sym", v: arrows[name], upright: true }, bottom: below };
      }
      case "boxed":
      case "fbox":
        return { t: "box", body: arg() };
      case "mathbb":
      case "Bbb":
        return this.mapped(arg(), doubleStruck);
      case "mathcal":
      case "mathscr":
        return this.mapped(arg(), script);
      case "mathfrak":
        return this.mapped(arg(), fraktur);
      case "mathbf":
      case "bf":
      case "vb":
      case "vectorbold":
      case "textbf":
        return name === "textbf" ? this.text("bold") : { t: "style", style: "bold", body: arg() };
      case "boldsymbol":
      case "bm":
      case "pmb":
        return { t: "style", style: "boldit", body: arg() };
      case "mathit":
      case "it":
        return { t: "style", style: "italic", body: arg() };
      case "mathrm":
      case "operatorname":
      case "mathsf":
      case "mathtt":
      case "rm":
      case "mathup":
        return { t: "style", style: "upright", body: arg() };
      case "text":
      case "textrm":
      case "textit":
      case "mbox":
      case "textnormal":
      case "textsf":
      case "texttt":
      case "hbox":
        return this.text("text");
      case "left": {
        const open = this.delimiter();
        this.fences++;
        const body = this.parse();
        this.fences--;
        let close = "";
        if (this.s.startsWith("\\right", this.i)) {
          this.i += "\\right".length;
          close = this.delimiter();
        }
        return { t: "fence", open, body, close };
      }
      case "right": {
        const d = this.delimiter();
        return d ? { t: "sym", v: d, upright: true } : null;
      }
      case "middle":
        return { t: "delim", v: this.delimiter() };
      case "begin":
        return this.environment();
      case "end": {
        arg();
        return null;
      }
      case "\\":
      case "newline":
      case "cr": {
        const space = /^\s*\[[^\]]*\]/.exec(this.s.slice(this.i));
        if (space) this.i += space[0].length;
        return null;
      }
      case "scriptstyle":
      case "scriptscriptstyle":
      case "limits":
      case "nolimits":
      case "notag":
      case "nonumber":
      case "hline":
      case "hdashline":
      case "nobreak":
      case "allowbreak":
      case "relax":
      case "strut":
      case "centering":
      case "small":
      case "large":
      case "Large":
      case "normalsize":
      case "footnotesize":
      case "tiny":
      case "huge":
      case "Huge":
        return null;
      case "label":
      case "hspace":
      case "vspace":
      case "phantom":
      case "vphantom":
      case "hphantom":
      case "kern":
      case "mkern":
      case "hskip":
      case "mskip":
        if (/^\s*\{/.test(this.s.slice(this.i))) this.raw();
        else this.dimension();
        return name === "hspace" || name === "phantom" || name === "hphantom" ? { t: "sym", v: " ", upright: true } : null;
      case "color":
        this.raw();
        return null;
      case "textcolor":
      case "colorbox":
        this.raw();
        return arg();
      case "tag":
        return { t: "style", style: "upright", body: { t: "sym", v: `  (${this.raw()})`, upright: true } };
      // The physics package's notation, which answers copy from LaTeX sources:
      // \dd x, \dv{f}{x}, \pdv{f}{x}, \abs{x}, \norm{v}, \vb{F}, bra-kets…
      case "dd":
      case "differential": {
        const order = this.optional();
        const d = order ? { t: "sup", base: { t: "sym", v: "d", upright: true }, sup: order, sub: null } : { t: "sym", v: "d", upright: true };
        return this.s[this.i] === "{" ? { t: "group", c: [d, arg()] } : d;
      }
      case "dv":
      case "derivative":
        return this.derivative("d");
      case "pdv":
      case "partialderivative":
        return this.derivative("\u2202");
      case "abs":
      case "absolutevalue":
        return this.fenced("|", arg(), "|");
      case "norm":
        return this.fenced("\u2016", arg(), "\u2016");
      case "ev":
      case "expval":
      case "expectationvalue":
        return this.fenced("\u27E8", arg(), "\u27E9");
      case "bra":
        return this.fenced("\u27E8", arg(), "|");
      case "ket":
        return this.fenced("|", arg(), "\u27E9");
      case "braket": {
        const before = this.doubled;
        const a = arg();
        let b;
        if (this.s[this.i] === "{") b = arg();
        else if (this.doubled > before) b = { t: "sym", v: "\u2026", upright: true };
        else {
          b = a;
          this.doubled++;
        }
        return this.fenced("\u27E8", { t: "group", c: [a, { t: "sym", v: "|", upright: true }, b] }, "\u27E9");
      }
      case "vu":
      case "vectorunit":
        return { t: "style", style: "bold", body: { t: "accent", mark: ACCENTS.hat, body: arg() } };
      case "grad":
      case "gradient":
        return { t: "sym", v: "\u2207", upright: true };
      case "curl":
        return { t: "sym", v: "\u2207\xD7", upright: true };
      case "divergence":
        return { t: "sym", v: "\u2207\xB7", upright: true };
      case "order":
        return { t: "group", c: [{ t: "sym", v: "O", upright: false }, this.fenced("(", arg(), ")")] };
      case "qty":
      case "quantity":
        return this.s[this.i] === "{" ? this.fenced("{", arg(), "}") : null;
      case "not": {
        const next = this.atom();
        if (next && next.t === "sym") return { t: "sym", v: `${next.v}\u0338`, upright: true };
        return next;
      }
    }
    if (name in BIG_SIZES) {
      const v = this.delimiter();
      return v ? { t: "big", v, scale: BIG_SIZES[name] } : null;
    }
    if (ACCENTS[name]) return { t: "accent", mark: ACCENTS[name], body: arg() };
    if (WIDE_ACCENTS[name]) return { t: "accent", mark: WIDE_ACCENTS[name], body: arg(), stretchy: true };
    if (UNDER_ACCENTS[name]) return { t: "accent", mark: UNDER_ACCENTS[name], body: arg(), stretchy: true, under: true };
    if (FUNCTIONS.has(name)) return { t: "op", name };
    if (name in SYMBOLS) return { t: "sym", v: SYMBOLS[name], upright: true };
    while (this.s[this.i] === " ") this.i++;
    if (this.s[this.i] === "{") return arg();
    return { t: "sym", v: name, upright: true };
  }
  /** A TeX length right here (\kern 2pt, \hskip-1mu), skipped. */
  dimension() {
    const m2 = /^\s*-?[\d.]+\s*[a-z]{2}/.exec(this.s.slice(this.i));
    if (m2) this.i += m2[0].length;
  }
  /** `[…]` right here, if there is one: \dd[3]{x}, \dv[2]{f}{x}. */
  optional() {
    if (this.s[this.i] !== "[") return null;
    const end = this.s.indexOf("]", this.i);
    if (end < 0) return null;
    const inside = new _Parser(this.s.slice(this.i + 1, end)).parse();
    this.i = end + 1;
    return { t: "group", c: inside };
  }
  /** `open` body `close`, upright. */
  fenced(open, body, close) {
    return { t: "group", c: [{ t: "sym", v: open, upright: true }, body, { t: "sym", v: close, upright: true }] };
  }
  /** \dv{f}{x} as df/dx, \dv{x} as d/dx, \dv[2]{f}{x} as d²f/dx²; `d` is "d" or "∂". */
  derivative(d) {
    const order = this.optional();
    const mark = () => order ? { t: "sup", base: { t: "sym", v: d, upright: true }, sup: order, sub: null } : { t: "sym", v: d, upright: true };
    const first = this.atom() ?? { t: "group", c: [] };
    while (this.s[this.i] === " ") this.i++;
    if (this.s[this.i] !== "{") {
      const by2 = order ? { t: "sup", base: first, sup: order, sub: null } : first;
      return { t: "frac", num: mark(), den: { t: "group", c: [{ t: "sym", v: d, upright: true }, by2] } };
    }
    const by = this.atom() ?? { t: "group", c: [] };
    const den = { t: "group", c: [{ t: "sym", v: d, upright: true }, order ? { t: "sup", base: by, sup: order, sub: null } : by] };
    return { t: "frac", num: { t: "group", c: [mark(), first] }, den };
  }
  /** \text{…}: what is inside, as words; $…$ in it is math again. */
  text(style) {
    while (this.s[this.i] === " ") this.i++;
    if (this.s[this.i] !== "{") return { t: "group", c: [] };
    const words = this.raw();
    const parts = words.split(/(?<!\\)\$((?:\\\$|[^$])*?)(?<!\\)\$/).map(
      (part, k) => k % 2 ? { t: "group", c: new _Parser(part).parseAll() } : { t: "sym", v: part.replace(/\\([{}$%&#_ ])/g, "$1"), upright: true }
    );
    const body = parts.length === 1 ? parts[0] : { t: "group", c: parts };
    if (style === "bold") return { t: "style", style: "text", body: { t: "style", style: "bold", body } };
    return { t: "style", style: "text", body };
  }
  mapped(node, f) {
    const flat = flatten(node);
    return { t: "sym", v: [...flat].map(f).join(""), upright: true };
  }
  /** \begin{pmatrix} a & b \\ c & d \end{pmatrix}, cases, aligned, array… */
  environment() {
    const env = this.raw().trim();
    const base = env.replace(/\*$/, "");
    const spec = ENVIRONMENTS[base] ?? { open: "", close: "", kind: "matrix" };
    let columns = spec.align ?? "";
    if (base === "array" || base === "subarray") columns = this.raw().replace(/[^lcr]/g, "");
    else if (base === "alignat" || base === "alignedat") this.raw();
    else if (env.endsWith("*") && this.s[this.i] === "[") {
      const end2 = this.s.indexOf("]", this.i);
      if (end2 > 0) {
        columns = this.s.slice(this.i + 1, end2).replace(/[^lcr]/g, "");
        this.i = end2 + 1;
      }
    }
    const end = environmentEnd(this.s, this.i);
    const body = this.s.slice(this.i, end ? end.start : void 0);
    this.i = end ? end.end : this.s.length;
    const rows = splitTop(body, "row").filter((r, k, all) => r.trim() !== "" || k < all.length - 1).map((r) => splitTop(r, "cell").map((cell) => ({ t: "group", c: new _Parser(cell.trim()).parseAll() })));
    const cols = Math.max(1, ...rows.map((r) => r.length));
    const align = [];
    for (let k = 0; k < cols; k++) {
      if (spec.kind === "aligned" && columns === "rl") align.push(k % 2 ? "l" : "r");
      else align.push(columns[k] ?? columns[columns.length - 1] ?? "c");
    }
    return { t: "matrix", rows, open: spec.open, close: spec.close, align, kind: spec.kind };
  }
};
function flatten(node) {
  switch (node.t) {
    case "sym":
      return node.v;
    case "group":
      return node.c.map(flatten).join("");
    case "style":
      return flatten(node.body);
    default:
      return "";
  }
}
var MATHML = "http://www.w3.org/1998/Math/MathML";
function m(tag, attrs = {}, ...children) {
  const el = document.createElementNS(MATHML, tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") el.className = v;
    else el.setAttribute(k, v);
  }
  for (const c of children) if (c != null) el.append(c);
  return el;
}
var RELATIONS = /* @__PURE__ */ new Set([..."=<>\u2264\u2265\u2260\u2248\u223C\u2243\u2245\u2261\u221D\u226A\u226B\u227A\u227B\u2208\u2209\u220B\u2282\u2283\u2286\u2287\u228A\u228B\u2288\u2291\u2192\u2190\u2194\u21D2\u21D0\u21D4\u27F9\u27F8\u27FA\u21A6\u27F6\u27F5\u27F7\u27FC\u21DD\u21CC\u2225\u22A5\u225C\u2250\u2254\u224D\u22A8\u22A2\u22A3\u2272\u2273\u2A7D\u2A7E\u2270\u2271"]);
var BINARY = /* @__PURE__ */ new Set([..."+\u2212\xD7\xF7\xB1\u2213\xB7\u22C5\u2217\u22C6\u2218\u222A\u2229\u2216\u2227\u2228\u2295\u2296\u2297\u2299\u2298\u228E\u2294\u2293"]);
var INTEGRALS = /* @__PURE__ */ new Set([..."\u222B\u222C\u222D\u222E\u222F\u2230\u2A0C"]);
var BRACKETS = /* @__PURE__ */ new Set([..."()[]{}|\u2016\u27E8\u27E9\u230A\u230B\u2308\u2309\u27E6\u27E7\u27EE\u27EF\u231C\u231D\u231E\u231F\u23B0\u23B1"]);
var ORDINARY = /* @__PURE__ */ new Set([..."\u2202\u2207\u221E\u2205\u2220\u2221\u2222\u221F\u2234\u2235\u22A4\u22A5\u25B3\u25BD\u25CA\u25A1\u25A0\u2605"]);
var GREEK_SMALL = /^[α-ωϑϕϖϰϱϵϝ]$/u;
var UPRIGHT_LETTERS = /^[ΓΔΘΛΞΠΣΥΦΨΩ∇ℏℓ℘ℜℑℵℶℷℸð℧Ⅎ⅁]$/u;
var SPACE_WIDTHS = { "\u2009": 0.1667, "\u205F": 0.2222, "\u2004": 0.2778, "\u2002": 0.5, "\u2003": 1, " ": 0.3333 };
function isOperatorChar(c) {
  if (ORDINARY.has(c)) return false;
  if (RELATIONS.has(c) || BINARY.has(c) || BRACKETS.has(c) || INTEGRALS.has(c) || BIG_OPERATORS.has(c)) return true;
  if (",;:.!?/\u2032\u2033\u2034\u2200\u2203\u2204\xAC&".includes(c)) return true;
  const cp = c.codePointAt(0) ?? 0;
  return cp >= 8592 && cp <= 8703 || // arrows
  cp >= 8704 && cp <= 8959 || // mathematical operators
  cp >= 10224 && cp <= 10239 || // long arrows
  cp >= 10496 && cp <= 10623 || // more arrows
  cp >= 10752 && cp <= 11007 || // more operators
  cp >= 8968 && cp <= 8971 || // floor and ceiling
  cp >= 9182 && cp <= 9183;
}
var letterStyle = null;
var inText = false;
var ITALIC_HOLES = { h: "\u210E" };
function styled(c, style) {
  const upper = /[A-Z]/.test(c);
  const lower = /[a-z]/.test(c);
  const digit = /[0-9]/.test(c);
  const at = (base, from) => String.fromCodePoint(base + c.charCodeAt(0) - from.charCodeAt(0));
  switch (style) {
    case "bold":
      if (upper) return at(119808, "A");
      if (lower) return at(119834, "a");
      if (digit) return at(120782, "0");
      return c;
    case "boldit":
      if (upper) return at(119912, "A");
      if (lower) return at(119938, "a");
      if (digit) return at(120782, "0");
      return c;
    case "italic":
      if (ITALIC_HOLES[c]) return ITALIC_HOLES[c];
      if (upper) return at(119860, "A");
      if (lower) return at(119886, "a");
      return c;
    default:
      return c;
  }
}
function symbol(v, upright) {
  if (inText) return m("mtext", {}, v.replace(/ /g, "\xA0"));
  if (v === "") return m("mspace", { width: "-0.1667em" });
  if (/^\s+$/u.test(v)) {
    const width = [...v].reduce((sum, c) => sum + (SPACE_WIDTHS[c] ?? 0.25), 0);
    return m("mspace", { width: `${width.toFixed(4)}em` });
  }
  const chars = [...v];
  if (/^[0-9]+$/.test(v)) return m("mn", {}, letterStyle ? chars.map((c) => styled(c, letterStyle)).join("") : v);
  if (chars.length === 1 && /[A-Za-z]/.test(v)) {
    if (letterStyle && letterStyle !== "upright") return m("mi", { mathvariant: "normal" }, styled(v, letterStyle));
    if (letterStyle === "upright" || upright) return m("mi", { mathvariant: "normal" }, v);
    return m("mi", {}, v);
  }
  if (chars.length === 1 && isOperatorChar(v)) {
    const attrs = {};
    if (BRACKETS.has(v)) Object.assign(attrs, { stretchy: "false", lspace: "0", rspace: "0" });
    if (v === "/") Object.assign(attrs, { stretchy: "false", lspace: "0", rspace: "0" });
    if (RELATIONS.has(v)) attrs.class = "mx-rel";
    if ("\u27F9\u27F8\u27FA".includes(v)) Object.assign(attrs, { lspace: "0.5556em", rspace: "0.5556em" });
    if (INTEGRALS.has(v)) Object.assign(attrs, { lspace: "0.1667em", rspace: "0.0833em" });
    if (BIG_OPERATORS.has(v)) Object.assign(attrs, { lspace: "0.1667em", rspace: "0.1667em" });
    if (v === "\u2032" || v === "\u2033" || v === "\u2034") Object.assign(attrs, { class: "mx-prime", lspace: "0", rspace: "0" });
    return m("mo", attrs, v);
  }
  if (chars.length === 1) {
    if (GREEK_SMALL.test(v) && !letterStyle) return m("mi", {}, v);
    if (letterStyle === "bold" || letterStyle === "boldit") return m("mi", { mathvariant: "normal", class: "mx-bold" }, v);
    if (UPRIGHT_LETTERS.test(v) || upright) return m("mi", { mathvariant: "normal" }, v);
    return m("mi", {}, v);
  }
  if (/^\p{L}+$/u.test(v)) return m("mi", { mathvariant: "normal" }, v);
  if (chars.length <= 3 && chars.every((c) => isOperatorChar(c) || /\p{M}/u.test(c) || ORDINARY.has(c))) return m("mo", {}, v);
  return m("mtext", {}, v.replace(/ /g, "\xA0"));
}
var OP_NAMES = {
  liminf: "lim\u2009inf",
  limsup: "lim\u2009sup",
  argmax: "arg\u2009max",
  argmin: "arg\u2009min",
  injlim: "inj\u2009lim",
  projlim: "proj\u2009lim",
  esssup: "ess\u2009sup",
  essinf: "ess\u2009inf"
};
function opName(name) {
  return OP_NAMES[name] ?? name;
}
function isBigOperator(node) {
  if (!node) return false;
  if (node.t === "sym") return BIG_OPERATORS.has(node.v);
  if (node.t === "op") return LIMIT_FUNCTIONS.has(node.name);
  if (node.t === "style") return node.style === "upright" && LIMIT_FUNCTIONS.has(flatten(node.body));
  return false;
}
var ACCENT_SKEW = {
  A: 175,
  B: 40,
  C: 238,
  D: 13,
  E: 114,
  F: 154,
  G: 203,
  H: 126,
  I: 127,
  J: 210,
  K: 120,
  L: 20,
  M: 140,
  N: 140,
  O: 114,
  P: 95,
  Q: 100,
  R: 18,
  S: 192,
  T: 106,
  U: 80,
  V: 122,
  W: 80,
  X: 114,
  Y: 108,
  Z: 144,
  a: 22,
  b: -50,
  c: 100,
  d: 182,
  e: 67,
  f: 219,
  g: 78,
  h: -75,
  i: 74,
  j: 153,
  k: -48,
  l: 35,
  m: -35,
  n: -35,
  o: 72,
  p: -6,
  q: 126,
  r: 22,
  s: 62,
  t: 44,
  u: 19,
  v: 52,
  w: 47,
  x: 43,
  y: 59,
  z: 104,
  \u03B1: 72,
  \u03B2: 154,
  \u03B4: 113,
  \u03B5: 51,
  \u03B6: 94,
  \u03B7: 24,
  \u03B8: 76,
  \u03B9: 7,
  \u03BA: 43,
  \u03BB: -54,
  \u03BC: 48,
  \u03BD: 50,
  \u03BE: 66,
  \u03C0: 43,
  \u03C1: 96,
  \u03C4: 50,
  \u03C5: 36,
  \u03C6: 28,
  \u03C7: 18,
  \u03C8: 144,
  \u03C9: 34,
  "\u03F5": 66,
  \u03D1: 116,
  \u03F0: 53,
  \u03D5: 125,
  \u03F1: 102,
  \u03D6: 39
};
var ACCENT_LIFT = {
  "\xAF": 125,
  "\u02C6": 65,
  "\u02DC": 95,
  "\u02D9": 93,
  "\xA8": 93,
  "\xB4": 50,
  "`": 50,
  "\u02C7": 64,
  "\u02D8": 65,
  "\u02DA": 62,
  "\u2192": 65
};
var VEC_SCALE = 0.72;
function accentSkew(node, style) {
  if (node.t === "group" && node.c.length === 1) return accentSkew(node.c[0], style);
  if (node.t === "accent" && !node.under && !node.stretchy) return accentSkew(node.body, style);
  if (node.t === "style") return node.style === "italic" ? accentSkew(node.body, "italic") : 0;
  if (node.t !== "sym") return 0;
  const slanted = GREEK_SMALL.test(node.v) ? !style : !node.upright && (!style || style === "italic");
  return slanted ? (ACCENT_SKEW[node.v] ?? 0) / 1e3 : 0;
}
function accent(node) {
  const wide = node.stretchy && !node.under ? WIDE_DRAWN[node.mark] : void 0;
  if (wide) return m("mrow", { class: wide }, draw(node.body));
  const vec = node.mark === "\u2192" && !node.stretchy;
  const mark = m("mo", { stretchy: node.stretchy ? "true" : "false", class: vec ? "mx-vec" : "mx-accent" }, node.mark);
  if (node.under) return m("munder", { accentunder: "true" }, draw(node.body), mark);
  if (!node.stretchy) {
    const em = (x) => `${+(x / (vec ? VEC_SCALE : 1)).toFixed(3)}em`;
    const skew = accentSkew(node.body, letterStyle);
    const lift = (ACCENT_LIFT[node.mark] ?? 0) / 1e3;
    const style = [lift ? `padding-bottom: ${em(lift)}` : "", skew ? `transform: translateX(${em(skew)})` : ""].filter(Boolean);
    if (style.length) mark.setAttribute("style", style.join("; "));
  }
  return m("mover", { accent: "true", class: node.mark === "\u2192" ? "mx-vecover" : "" }, draw(node.body), mark);
}
function noSpace(mo) {
  mo.setAttribute("lspace", "0");
  mo.setAttribute("rspace", "0");
  return mo;
}
function draw(node) {
  switch (node.t) {
    case "sym":
      return symbol(node.v, node.upright);
    case "op":
      return m("mi", { mathvariant: "normal", class: "mx-op" }, opName(node.name));
    case "group":
      return drawAll(node.c);
    case "sup": {
      const base = !node.base ? m("mrow") : node.base.t === "big" ? m("mrow", {}, noSpace(draw(node.base))) : draw(node.base);
      if (isBigOperator(node.base)) {
        const b = node.base;
        const op = b.t === "sym" ? m("mo", { movablelimits: "true", class: "mx-bigop" }, b.v) : m("mo", { movablelimits: "true", lspace: "0.1667em", rspace: "0.1667em", class: "mx-op" }, b.t === "op" ? opName(b.name) : flatten(b));
        const tag = node.sub && node.sup ? "munderover" : node.sub ? "munder" : "mover";
        return m(tag, { class: "mx-limits" }, op, node.sub ? draw(node.sub) : null, node.sup ? draw(node.sup) : null);
      }
      if (node.base?.t === "stack") {
        const tag = node.sub && node.sup ? "munderover" : node.sub ? "munder" : "mover";
        return m(tag, { class: "mx-limits mx-noted" }, base, node.sub ? draw(node.sub) : null, node.sup ? draw(node.sup) : null);
      }
      const cls = node.base?.t === "sym" && INTEGRALS.has(node.base.v) ? "mx-script mx-int" : "mx-script";
      if (node.sup && node.sub) return m("msubsup", { class: cls }, base, draw(node.sub), draw(node.sup));
      if (node.sup) return m("msup", { class: cls }, base, draw(node.sup));
      return m("msub", { class: cls }, base, node.sub ? draw(node.sub) : m("mrow"));
    }
    case "frac": {
      const attrs = { class: "mx-frac" };
      if (node.line === false) attrs.linethickness = "0";
      const frac = m("mfrac", attrs, draw(node.num), draw(node.den));
      if (node.size === "display") return m("mrow", { displaystyle: "true" }, frac);
      if (node.size === "text") return m("mrow", { displaystyle: "false" }, frac);
      return frac;
    }
    case "sqrt": {
      const root = m("mrow", { class: "mx-sqrt" }, draw(node.body));
      if (!node.index) return root;
      return m("mrow", { class: "mx-root" }, m("mpadded", { voffset: "0.55em", class: "mx-root-index" }, draw(node.index)), root);
    }
    case "accent":
      return accent(node);
    case "over":
      return m("mrow", { class: node.under ? "mx-underline" : "mx-overline" }, draw(node.body));
    case "style": {
      if (node.style === "text") {
        const was2 = inText;
        inText = true;
        try {
          return m("mrow", { class: "mx-text" }, draw(node.body));
        } finally {
          inText = was2;
        }
      }
      if (node.style === "display" || node.style === "textstyle") {
        return m("mrow", { displaystyle: node.style === "display" ? "true" : "false" }, draw(node.body));
      }
      const was = letterStyle;
      letterStyle = node.style;
      try {
        return m("mrow", { class: `mx-${node.style}` }, draw(node.body));
      } finally {
        letterStyle = was;
      }
    }
    case "cancel":
      return m("mrow", { class: `mx-cancel mx-${node.kind}` }, draw(node.body));
    case "fence":
      return m("mrow", { class: "mx-fence" }, fenceMark(node.open, "prefix"), drawAll(node.body), fenceMark(node.close, "postfix"));
    case "delim":
      return m("mo", { stretchy: "true", symmetric: "true", class: "mx-delim" }, node.v);
    case "big":
      return m("mo", { stretchy: "true", symmetric: "true", minsize: `${node.scale}em`, maxsize: `${node.scale}em`, class: "mx-delim" }, node.v);
    case "stack": {
      const body = draw(node.body);
      const stretch = (n) => n && n.t === "sym" && isOperatorChar(n.v) ? m("mo", { stretchy: "true" }, n.v) : n ? draw(n) : null;
      const base = node.body.t === "sym" && isOperatorChar(node.body.v) ? m("mo", { stretchy: "true", class: "mx-xarrow" }, node.body.v) : body;
      if (node.top?.t === "sym" && node.top.v === "\u23DE") return m("mrow", { class: "mx-stack mx-overbrace" }, base);
      if (node.bottom?.t === "sym" && node.bottom.v === "\u23DF") return m("mrow", { class: "mx-stack mx-underbrace" }, base);
      if (node.top && node.bottom) return m("munderover", { class: "mx-stack" }, base, stretch(node.bottom), stretch(node.top));
      if (node.top) return m("mover", { class: "mx-stack" }, base, stretch(node.top));
      if (node.bottom) return m("munder", { class: "mx-stack" }, base, stretch(node.bottom));
      return base;
    }
    case "box":
      return m("mrow", { class: "mx-box" }, draw(node.body));
    case "matrix":
      return matrix(node);
  }
}
function fenceMark(v, form) {
  if (!v) return null;
  return m("mo", { stretchy: "true", symmetric: "false", fence: "true", form, class: "mx-delim" }, v);
}
function matrix(node) {
  const cols = Math.max(1, ...node.rows.map((r) => r.length));
  const attrs = { class: `mx-grid mx-grid-${node.kind}` };
  if (node.kind === "aligned") attrs.displaystyle = "true";
  if (node.small) attrs.class += " mx-grid-small";
  const table = m("mtable", attrs);
  for (const row of node.rows) {
    const tr = m("mtr");
    for (let k = 0; k < cols; k++) {
      const cell = m("mtd", { class: "mx-cell" }, row[k] ? draw(row[k]) : null);
      const align = node.align[k] ?? "c";
      if (align !== "c") cell.style.textAlign = align === "l" ? "left" : "right";
      if (node.kind === "aligned" && k > 0 && k % 2 === 0) cell.classList.add("mx-cell-pair");
      if (node.kind === "aligned" && k % 2 === 1) cell.classList.add("mx-cell-right");
      tr.append(cell);
    }
    table.append(tr);
  }
  if (!node.open && !node.close) return m("mrow", { class: "mx-matrix" }, table);
  return m("mrow", { class: "mx-fence mx-matrix" }, fenceMark(node.open, "prefix"), table, fenceMark(node.close, "postfix"));
}
function isOperand(node) {
  if (!node) return false;
  if (node.t === "op") return false;
  if (node.t !== "sym") return node.t !== "delim";
  return !RELATIONS.has(node.v) && !BINARY.has(node.v) && !"([{\u27E8,;:".includes(node.v) && node.v.trim() !== "";
}
function opensWithBracket(node) {
  if (!node) return true;
  if (node.t === "fence" || node.t === "big") return true;
  if (node.t === "sup") return opensWithBracket(node.base ?? void 0);
  if (node.t === "sym") return "([{\u27E8|\u2016".includes(node.v) || RELATIONS.has(node.v) || BINARY.has(node.v) || ",;.".includes(node.v) || /^\s*$/.test(node.v);
  return false;
}
function isDigit(node) {
  return node?.t === "sym" && /^[0-9]$/.test(node.v);
}
function fractionMinus(before, after) {
  const glyph = m("mpadded", { width: "0.666em", height: "0", depth: "0" }, m("mo", { lspace: "0", rspace: "0" }, "\u2212"));
  const rule = m("mfrac", { displaystyle: "true" }, glyph, m("mrow"));
  return m("mpadded", {
    class: "mx-minus",
    lspace: `${before + 0.056}em`,
    width: `${before + 0.778 + after}em`,
    height: "0.3em",
    depth: "0"
  }, rule);
}
function drawAll(input, withFrac = input.some((x) => x.t === "frac")) {
  const nodes = input;
  const row = m("mrow");
  let prev = null;
  for (let i = 0; i < nodes.length; i++) {
    const n = nodes[i];
    if (!inText && isDigit(n)) {
      let v = n.v;
      for (; ; ) {
        const next = nodes[i + 1];
        const point = next?.t === "sym" && next.v === ".";
        const comma = next?.t === "group" && next.c.length === 1 && next.c[0].t === "sym" && next.c[0].v === ",";
        if (isDigit(next)) v += next.v;
        else if ((point || comma) && isDigit(nodes[i + 2])) v += point ? "." : ",";
        else break;
        i++;
      }
      row.append(m("mn", {}, letterStyle ? [...v].map((c) => styled(c, letterStyle)).join("") : v));
      prev = n;
      continue;
    }
    if (!inText && n.t === "sym" && n.upright && BINARY.has(n.v)) {
      const binary = isOperand(prev);
      const beforeFrac = nodes[i + 1]?.t === "frac";
      const el = n.v === "\u2212" && withFrac ? fractionMinus(binary ? 0.2222 : 0, binary ? 0.2222 : beforeFrac ? 0.1111 : 0) : m("mo", binary ? { class: "mx-bin", lspace: "0.2222em", rspace: "0.2222em" } : { form: "prefix", lspace: "0", rspace: beforeFrac ? "0.1111em" : "0" }, n.v);
      if (binary) el.classList.add("mx-bin");
      row.append(el);
      prev = n;
      continue;
    }
    const isOp = n.t === "op" || n.t === "sup" && n.base?.t === "op" && !isBigOperator(n.base);
    if (isOp && isOperand(prev)) row.append(m("mspace", { width: "0.1667em" }));
    row.append(draw(n));
    if (isOp && !opensWithBracket(nodes[i + 1])) row.append(m("mspace", { width: "0.1667em" }));
    prev = n;
  }
  return row;
}
function isPrimes(node) {
  if (!node) return false;
  if (node.t === "sym") return node.v === "\u2032";
  return node.t === "group" && node.c.length > 0 && node.c.every(isPrimes);
}
function primes(node) {
  return node.t === "group" ? node.c.flatMap(primes) : [node];
}
var OPENS = /* @__PURE__ */ new Set([..."([{\u27E8"]);
var CLOSES = /* @__PURE__ */ new Set([...")]}\u27E9"]);
function lineBreaks(nodes) {
  const pieces = [];
  let piece = [];
  let prev = null;
  let depth2 = 0;
  for (let i = 0; i < nodes.length; i++) {
    const n = nodes[i];
    piece.push(n);
    const mark = n.t === "sup" ? n.base : n;
    if (mark?.t === "sym" && OPENS.has(mark.v)) depth2++;
    else if (mark?.t === "sym" && CLOSES.has(mark.v)) depth2 = Math.max(0, depth2 - 1);
    const after = nodes.slice(i + 1).find((x) => !(x.t === "sym" && x.v.trim() === ""));
    const relation = n.t === "sym" && RELATIONS.has(n.v) && !(after?.t === "sym" && RELATIONS.has(after.v));
    const binary = n.t === "sym" && n.upright === true && BINARY.has(n.v) && isOperand(prev);
    if ((relation || binary) && depth2 === 0 && after && piece.length > 1) {
      pieces.push(piece);
      piece = [];
    }
    prev = n;
  }
  if (piece.length) pieces.push(piece);
  return pieces;
}
function renderMath(tex, display = false, breakable = false) {
  try {
    const nodes = new Parser(tex.trim()).parseAll();
    const pieces = display || !breakable ? [nodes] : lineBreaks(nodes);
    if (pieces.length > 1) {
      const withFrac = nodes.some((x) => x.t === "frac");
      const wrap = h("span", { class: "mx-wrap", role: "math", "aria-label": tex.trim() });
      pieces.forEach((piece, k) => {
        if (k) wrap.append(h("wbr"));
        wrap.append(m("math", { class: "mx", "aria-hidden": "true" }, drawAll(piece, withFrac)));
      });
      return wrap;
    }
    const math = m("math", { class: display ? "mx mx-display" : "mx" }, drawAll(nodes));
    if (display) math.setAttribute("display", "block");
    math.setAttribute("alttext", tex.trim());
    return math;
  } catch {
    return h("span", { class: "md-code", text: tex });
  } finally {
    letterStyle = null;
    inText = false;
  }
}

// serve/text/shims/code.ts
var drawer = null;
function setCodeBlock(fn) {
  drawer = fn;
}
function codeBlockOf(lang, code, complete) {
  return drawer ? drawer(lang, code, complete) : null;
}
function narrowTables() {
  return typeof matchMedia === "function" && matchMedia("(max-width: 640px)").matches;
}
function tableAlign(rule) {
  if (!rule.includes(":")) return null;
  return rule.trim().replace(/^\|/, "").replace(/\|$/, "").split("|").map((c) => {
    const s = c.trim(), l = s.startsWith(":"), r = s.endsWith(":");
    return l && r ? "center" : r ? "right" : "";
  });
}
function alignCell(el, align) {
  if (align) el.className = `md-${align}`;
  return el;
}

// serve/text/lumo/views/scan.ts
var MARK_BASE = 57344;
var MARK_LAST = 63743;
var MARKS = MARK_LAST - MARK_BASE + 1;
var isMark = (c) => c.length === 1 && c.charCodeAt(0) >= MARK_BASE && c.charCodeAt(0) <= MARK_LAST;
function scan(text, multiline = true) {
  const spans = [];
  const n = text.length;
  let i = 0;
  const missing = /* @__PURE__ */ new Set();
  const find = (closer, from) => {
    if (missing.has(closer)) return -1;
    const at = text.indexOf(closer, from);
    if (at < 0) missing.add(closer);
    return at;
  };
  const lineEnd = (from) => {
    const e = text.indexOf("\n", from);
    return e < 0 ? n : e;
  };
  while (i < n) {
    const c = text[i];
    if (isMark(c)) {
      spans.push({ kind: "text", from: i, to: i + 1, text: c });
      i++;
      continue;
    }
    if (c === "\\") {
      const next = text[i + 1];
      if (next === "(" || next === "[") {
        const close = next === "(" ? "\\)" : "\\]";
        const end = find(close, i + 2);
        if (end > i + 2 && (multiline || !text.slice(i, end).includes("\n"))) {
          spans.push({ kind: "math", from: i, to: end + 2, tex: text.slice(i + 2, end), display: next === "[" });
          i = end + 2;
          continue;
        }
      }
      if (next != null && "$*_`~#".includes(next)) {
        spans.push({ kind: "text", from: i, to: i + 2, text: next });
        i += 2;
        continue;
      }
      i++;
      continue;
    }
    if (c === "`") {
      let k = i;
      while (text[k] === "`") k++;
      const ticks = k - i;
      const stop = lineEnd(k);
      let end = -1;
      for (let j = k; j < stop; ) {
        if (text[j] !== "`") {
          j++;
          continue;
        }
        let r = j;
        while (text[r] === "`") r++;
        if (r - j === ticks) {
          end = j;
          break;
        }
        j = r;
      }
      if (end > k) {
        spans.push({ kind: "code", from: i, to: end + ticks, text: text.slice(k, end) });
        i = end + ticks;
        continue;
      }
      i = k;
      continue;
    }
    if (c === "$") {
      if (text[i + 1] === "$") {
        const end2 = find("$$", i + 2);
        if (end2 > i + 2 && (multiline || !text.slice(i, end2).includes("\n"))) {
          spans.push({ kind: "math", from: i, to: end2 + 2, tex: text.slice(i + 2, end2), display: true });
          i = end2 + 2;
          continue;
        }
        i += 2;
        continue;
      }
      const end = closingDollar(text, i);
      if (end != null) {
        spans.push({ kind: "math", from: i, to: end + 1, tex: text.slice(i + 1, end), display: false });
        i = end + 1;
        continue;
      }
    }
    i++;
  }
  return spans;
}
function closingDollar(text, at) {
  if (/\d/.test(text[at - 1] ?? "")) return null;
  for (let j = at + 1; j < text.length; j++) {
    const c = text[j];
    if (c === "\n") return null;
    if (c === "\\") {
      j++;
      continue;
    }
    if (c !== "$") continue;
    const tex = text.slice(at + 1, j);
    if (!tex || /^\s|\s$/.test(tex) || tex.includes("**") || /\d/.test(text[j + 1] ?? "")) return null;
    return j;
  }
  return null;
}
function protect(text, spans = scan(text)) {
  if (!spans.length) return { masked: text, spans: [] };
  let tail = (t2) => t2;
  if (spans.length > MARKS) {
    spans = spans.slice(0, MARKS);
    tail = (t2) => t2.replace(/[\ue000-\uf8ff]/g, "\uFFFD");
  }
  let masked = "";
  let at = 0;
  spans.forEach((s, k) => {
    masked += text.slice(at, s.from) + String.fromCharCode(MARK_BASE + k);
    at = s.to;
  });
  return { masked: masked + tail(text.slice(at)), spans };
}
var spanOf = (mark, spans) => spans[mark.charCodeAt(0) - MARK_BASE];
function unprotect(masked, spans, source) {
  if (!spans.length) return masked;
  let out = "";
  for (const c of masked) {
    const s = isMark(c) ? spans[c.charCodeAt(0) - MARK_BASE] : void 0;
    out += s ? source.slice(s.from, s.to) : c;
  }
  return out;
}

// serve/text/lumo/core/checklists.ts
var TASK = /^([ \t]*)[-*+][ \t]+\[([ xX])\][ \t]+(\S.*)$/;
var MAX_ITEMS = 60;
function taskItem(line) {
  const m2 = TASK.exec(line.replace(/\s+$/, ""));
  if (!m2) return null;
  const spaces = m2[1].replace(/\t/g, "  ").length;
  return { text: m2[3].trim(), done: m2[2] !== " ", indent: Math.min(Math.floor(spaces / 2), 4) };
}
function parseChecklist(title, body) {
  const items = [];
  for (const raw of body.replace(/\r\n?/g, "\n").split("\n")) {
    if (!raw.trim()) continue;
    const task = taskItem(raw);
    if (task) {
      items.push(task);
    } else {
      const plain = /^([ \t]*)(?:[-*+]|\d+[.)])[ \t]+(.*)$/.exec(raw);
      const text = (plain ? plain[2] : raw).trim();
      if (!text || /^`{3,}/.test(text)) continue;
      const spaces = plain ? plain[1].replace(/\t/g, "  ").length : 0;
      items.push({ text, done: false, indent: Math.min(Math.floor(spaces / 2), 4) });
    }
    if (items.length >= MAX_ITEMS) break;
  }
  return items.length ? { title: title.trim(), items } : null;
}
var epoch = 0;
function checklistsEpoch() {
  return epoch;
}

// serve/text/lumo/views/rich/callout.ts
var CALLOUT_STRINGS = {
  note: N_("Note"),
  tip: N_("Tip"),
  important: N_("Important"),
  warning: N_("Warning"),
  caution: N_("Caution")
};
var INFO = "M12 2.5a9.5 9.5 0 1 0 0 19 9.5 9.5 0 0 0 0-19zM11 7h2v2.2h-2zm0 4h2v6h-2z";
function icon(type) {
  switch (type) {
    case "note":
      return svg(INFO, 12, { evenOdd: true });
    case "tip":
      return svg(ICONS.lightbulb, 12, { stroke: 1.9 });
    case "important":
      return svg(ICONS.star, 12);
    case "warning":
      return svg(ICONS.bang, 12);
    case "caution":
      return svg(ICONS.octagonX, 12, { evenOdd: true });
  }
}
function renderCallout(type, title, body, inline2) {
  body.classList.add("rc-callout-body");
  const name = h("span", {});
  if (title && inline2) inline2(name, title);
  else name.textContent = title || t(CALLOUT_STRINGS[type]);
  return h(
    "div",
    { class: `rc-callout rc-${type}` },
    h("div", { class: "rc-callout-head" }, icon(type), name),
    body.childNodes.length ? body : null
  );
}

// serve/text/shims/rich-index.ts
var CALLOUT_TYPES = ["note", "tip", "important", "warning", "caution"];
var RICH_KINDS = ["steps", "cards", "calc", "plot", "quiz", "chart", "timeline", "checklist"];
function renderRich(block, ctx) {
  if (block.type !== "checklist" || block.open) return null;
  const list = parseChecklist(block.title, block.body);
  if (!list) return null;
  return renderChecklist(list, ctx);
}
function renderDiffCard(_code, _file, _ctx) {
  return null;
}
var TICK = "M5 12.5l4.2 4.2L19 7";
function renderChecklist(list, ctx) {
  let title = null;
  if (list.title) {
    title = h("div", { class: "md-tasks-title" });
    ctx.inline(title, list.title);
  }
  return h(
    "div",
    { class: "md-tasks" },
    title,
    ...list.items.map((item) => {
      const text = h("span", { class: "md-p" });
      ctx.inline(text, item.text);
      const box = h("span", { class: item.done ? "md-task-box done" : "md-task-box" }, item.done ? svg(TICK, 10, { stroke: 2.6 }) : null);
      const row = h("div", { class: item.done ? "md-item md-task done" : "md-item md-task" }, box, text);
      if (item.indent) row.style.paddingLeft = `${item.indent * 12}px`;
      return row;
    })
  );
}
function renderImage(alt, url, _before) {
  const a = h("a", { class: "md-link", href: url, title: url, target: "_blank", rel: "noopener noreferrer", text: alt || url });
  return h("div", { class: "md-p md-image-link" }, a);
}

// serve/text/shims/rich-image.ts
var MAX_PER_ANSWER = 8;

// serve/text/shims/rich-cards.ts
function parseCards(_title, _body) {
  return null;
}

// serve/text/lumo/views/markdown.ts
var STRINGS = {
  copy: N_("Copy"),
  copied: N_("Copied")
};
var isRule = (s) => s === "---" || s === "***" || s === "___";
var isBullet = (s) => /^[-*+] /.test(s);
var ordered = (s) => /^(\d+)\.\s+/.exec(s);
var isQuote = (s) => s.startsWith("> ") || s === ">";
var isTableRow = (s) => s.startsWith("|") && s.length > 1;
var LOOSE_CALLOUT = new RegExp(`^(?:\\*\\*)?\\[!(${CALLOUT_TYPES.join("|")})\\](?:\\*\\*)?[ \\t]*(.*)$`, "i");
var LOOSE_CALLOUT_END = /^\s*(?:[-*+•]\s|\d+[.)]\s|#|>|\||```|~~~)/;
var CALLOUT = new RegExp(`^>\\s*\\[!(${CALLOUT_TYPES.join("|")})\\][ \\t]*(.*)$`, "i");
var RICH_MARK = new RegExp(`^(>\\s*)?(?:\\*\\*)?\\[!lumo-(${RICH_KINDS.join("|")})\\](?:\\*\\*)?[ \\t]*(.*)$`, "i");
var RICH_FENCE = new RegExp(`^(\`{3,})[ \\t]*lumo-(${RICH_KINDS.join("|")})\\b[ \\t]*(.*)$`);
var FENCE_LINE = /^[ \t]*(`{3,}|~{3,})(.*)$/;
var closes = (open, close) => close[0] === open[0] && close.length >= open.length;
var LOOSE_CARDS = /^[ \t]*(?:\*\*|`)?lumo-cards(?:\*\*|`)?(?:[ \t]+(.*?))?[ \t]*$/;
var LOOSE_PLOT_LINE = /^[ \t]*(formula|y|x|yrange|region)[ \t]*:/i;
function loosePlot(lang, code) {
  if (lang !== "" && lang.toLowerCase() !== "plot") return false;
  const keys = code.filter((l) => l.trim()).map((l) => LOOSE_PLOT_LINE.exec(l)?.[1].toLowerCase());
  return keys.length > 0 && keys.every(Boolean) && keys.includes("y") && keys.includes("x");
}
var LIST_LINE = /^(?:[ \t]*$|[ \t]|[-*+•][ \t])/;
var IMAGE_LINE = /^!\[([^\]\n]*)\]\(\s*(?:<([^>\s]+)>|((?:[^()\s]|\([^()\s]*\))+|[^)\s>]+))(?:\s+"[^"]*")?\s*\)$/;
var isTableRule = (s) => s != null && /^\|?\s*:?-+:?\s*(\|\s*:?-+:?\s*)*\|?$/.test(s.trim()) && s.includes("-");
var tableAt = (lines, i) => isTableRow(lines[i].trim()) && isTableRule(lines[i + 1]);
function tableCells(line) {
  const source = line.trim();
  const { masked: s, spans } = protect(source, scan(source, false));
  const cells = [];
  let cell = "";
  for (let i = 0; i < s.length; i++) {
    if (s[i] === "\\" && s[i + 1] === "|") {
      cell += "|";
      i++;
    } else if (s[i] === "|") {
      cells.push(cell);
      cell = "";
    } else cell += s[i];
  }
  cells.push(cell);
  if (s.startsWith("|")) cells.shift();
  if (cells.length > 1 && s.endsWith("|") && !s.endsWith("\\|")) cells.pop();
  const restore = (c) => [...c].map((ch) => {
    const span = isMark(ch) ? spanOf(ch, spans) : void 0;
    if (!span) return ch;
    const raw = source.slice(span.from, span.to);
    return span.kind === "code" ? raw.replace(/\\\|/g, "|") : raw;
  }).join("");
  return cells.map((c) => restore(c).trim());
}
var isItem = (line) => isBullet(line.trim()) || ordered(line.trim()) != null;
var depth = (line) => line.length - line.trimStart().length;
function listAt(lines, i) {
  const tasks = [];
  const numbered = ordered(lines[i].trim()) != null;
  const otherList = (line) => isItem(line) && depth(line) === depth(lines[i]) && ordered(line.trim()) != null !== numbered;
  let mixed = false;
  let j = i;
  while (j < lines.length) {
    const line = lines[j];
    if (!line.trim()) {
      let k = j;
      while (k < lines.length && !lines[k].trim()) k++;
      if (k >= lines.length || !isItem(lines[k])) break;
      j = k;
      continue;
    }
    if (otherList(line)) break;
    const task = taskItem(line);
    if (task) tasks.push(task);
    else if (isItem(line)) mixed = true;
    else if (/^[ \t]/.test(line) && tasks.length && !mixed && !FENCE_LINE.test(line)) tasks[tasks.length - 1].text += ` ${line.trim()}`;
    else break;
    j++;
  }
  return { end: j, tasks: mixed || !tasks.length ? null : tasks };
}
function imageAt(line) {
  const image = IMAGE_LINE.exec(line);
  const url = image ? safeWebUrl(image[2] ?? image[3]) : null;
  return image && url?.startsWith("https:") ? { kind: "image", alt: image[1].trim(), url } : null;
}
var endsDisplay = (line) => !line.trim() || /^#+(?:\s|$)/.test(line) || FENCE_LINE.test(line);
function openDisplay(text) {
  const opener = /\$\$|\\\[/.exec(protect(text).masked)?.[0];
  return opener ? opener === "$$" ? "$$" : "\\]" : null;
}
function displayCloser(text, lines, from) {
  const closer = openDisplay(text);
  if (!closer) return -1;
  for (let k = from; k < lines.length; k++) {
    const line = lines[k];
    if (line.includes(closer)) return k;
    if (endsDisplay(line)) return -1;
  }
  return -1;
}
function parseMarkdown(input, partial = false) {
  const blocks = [];
  const lines = input.replace(/\r\n?/g, "\n").split("\n");
  let plainList = -1;
  let i = 0;
  while (i < lines.length) {
    const line = lines[i];
    const rich = RICH_FENCE.exec(line);
    if (rich) {
      const fence2 = rich[1];
      const body = [];
      let inner = "";
      let closed = false;
      for (i++; i < lines.length; i++) {
        const m2 = FENCE_LINE.exec(lines[i]);
        if (m2) {
          const bare2 = m2[2].trim() === "";
          if (!inner && bare2 && closes(fence2, m2[1])) {
            closed = true;
            break;
          }
          if (!inner) inner = m2[1];
          else if (bare2 && closes(inner, m2[1])) inner = "";
        }
        body.push(lines[i]);
      }
      blocks.push({ kind: "rich", type: rich[2], title: rich[3].trim(), body: body.join("\n"), open: !closed });
      i++;
      continue;
    }
    const loose = LOOSE_CARDS.exec(line);
    if (loose) {
      let end = i + 1;
      while (end < lines.length && LIST_LINE.test(lines[end])) end++;
      let last = end;
      while (last > i + 1 && lines[last - 1].trim() === "") last--;
      const title = (loose[1] ?? "").trim();
      const body = lines.slice(i + 1, last).join("\n");
      if (parseCards(title, body)) {
        blocks.push({ kind: "rich", type: "cards", title, body, open: partial && end >= lines.length });
        i = end;
        continue;
      }
    }
    const fence = FENCE_LINE.exec(line);
    if (fence) {
      const lang = fence[2].trim();
      const indent2 = line.length - line.trimStart().length;
      const code = [];
      for (i++; i < lines.length; i++) {
        const close = FENCE_LINE.exec(lines[i]);
        if (close && closes(fence[1], close[1]) && !close[2].trim()) break;
        code.push(lines[i].replace(new RegExp(`^[ \\t]{0,${indent2}}`), ""));
      }
      if (loosePlot(lang, code)) blocks.push({ kind: "rich", type: "plot", title: "", body: code.join("\n"), open: i >= lines.length });
      else blocks.push({ kind: "code", lang, code: code.join("\n"), ...i >= lines.length ? { open: true } : {} });
      i++;
      continue;
    }
    let opener = line.trim().startsWith("$$") ? "$$" : line.trim().startsWith("\\[") ? "\\[" : null;
    const closer = opener === "$$" ? "$$" : "\\]";
    const first = line.trim().slice(2);
    if (opener && first.includes(closer)) {
      const done = first.indexOf(closer);
      blocks.push({ kind: "math", tex: first.slice(0, done) });
      const rest = first.slice(done + 2).trim();
      if (rest) blocks.push({ kind: "paragraph", text: rest });
      i++;
      continue;
    }
    if (opener) {
      let end = i + 1;
      while (end < lines.length && !lines[end].includes(closer) && !endsDisplay(lines[end])) end++;
      if (end < lines.length && !lines[end].includes(closer)) opener = null;
    }
    if (opener) {
      const tex = [first];
      for (i++; i < lines.length && !lines[i].includes(closer); i++) tex.push(lines[i]);
      let after = "";
      if (i < lines.length) {
        const end = lines[i].indexOf(closer);
        tex.push(lines[i].slice(0, end));
        after = lines[i].slice(end + 2).trim();
      }
      blocks.push({ kind: "math", tex: tex.join("\n") });
      if (after) blocks.push({ kind: "paragraph", text: after });
      i++;
      continue;
    }
    const hashes = /^#+/.exec(line)?.[0].length ?? 0;
    if (hashes && (line.length === hashes || line[hashes] === " ")) {
      const text = line.slice(hashes).trim();
      if (text) blocks.push({ kind: "heading", level: Math.min(hashes, 6), text });
      i++;
      continue;
    }
    if (tableAt(lines, i)) {
      const head = tableCells(line), align = tableAlign(lines[i + 1]);
      const rows = [];
      for (i += 2; i < lines.length && isTableRow(lines[i].trim()); i++) rows.push(tableCells(lines[i]));
      blocks.push({ kind: "table", head, rows, ...align ? { align } : {} });
      continue;
    }
    const stripped = line.trim();
    const mark = RICH_MARK.exec(stripped);
    if (mark && (mark[1] || !mark[3].trim())) {
      const body = [];
      if (mark[1]) for (i++; i < lines.length && lines[i].trim().startsWith(">"); i++) body.push(lines[i].trim().replace(/^> ?/, ""));
      else i++;
      const title = mark[3].trim();
      if (body.some((l) => l.trim())) {
        while (!body[body.length - 1].trim()) body.pop();
        blocks.push({ kind: "rich", type: mark[2].toLowerCase(), title, body: body.join("\n"), open: partial && i >= lines.length });
      } else if (title) {
        blocks.push({ kind: "paragraph", text: title });
      }
      continue;
    }
    const alert = CALLOUT.exec(stripped);
    if (alert) {
      const body = [];
      for (i++; i < lines.length && lines[i].trim().startsWith(">"); i++) body.push(lines[i].trim().replace(/^> ?/, ""));
      blocks.push({ kind: "callout", type: alert[1].toLowerCase(), title: alert[2].trim(), body: body.join("\n") });
      continue;
    }
    const bare = LOOSE_CALLOUT.exec(stripped);
    if (bare && (bare[2].replace(/\*\*$/, "").trim() || lines[i + 1]?.trim() && !LOOSE_CALLOUT_END.test(lines[i + 1]))) {
      const first2 = /^\*\*/.test(stripped) ? bare[2].trim().replace(/\*\*$/, "").trim() : bare[2].trim();
      const body = first2 ? [first2] : [];
      for (i++; i < lines.length && lines[i].trim() && !LOOSE_CALLOUT_END.test(lines[i]); i++) body.push(lines[i].trim());
      blocks.push({ kind: "callout", type: bare[1].toLowerCase(), title: "", body: body.join("\n") });
      continue;
    }
    const image = partial && i === lines.length - 1 ? null : imageAt(stripped);
    if (image) {
      blocks.push(image);
      i++;
      continue;
    }
    if (isRule(stripped)) {
      blocks.push({ kind: "rule" });
      i++;
      continue;
    }
    if (isQuote(stripped)) {
      blocks.push({ kind: "quote", text: stripped.startsWith("> ") ? stripped.slice(2) : "" });
      i++;
      continue;
    }
    if (i > plainList && isItem(line)) {
      const list = listAt(lines, i);
      if (list.tasks) {
        blocks.push({ kind: "checklist", items: list.tasks });
        i = list.end;
        continue;
      }
      plainList = list.end - 1;
    }
    const indent = Math.floor((line.length - line.trimStart().length) / 2);
    if (isBullet(stripped)) {
      blocks.push({ kind: "item", prefix: "\u2022", text: stripped.slice(2), indent });
      i++;
      continue;
    }
    const number = ordered(stripped);
    if (number) {
      blocks.push({ kind: "item", prefix: `${number[1]}.`, text: stripped.slice(number[0].length), indent });
      i++;
      continue;
    }
    if (!stripped) {
      i++;
      continue;
    }
    const para = [line];
    for (i++; i < lines.length; i++) {
      const next = lines[i];
      const s = next.trim();
      if (!s || next.startsWith("#") || FENCE_LINE.test(next) || isQuote(s) || CALLOUT.test(s) || isBullet(s) || isRule(s) || ordered(s)) break;
      if (s.startsWith("$$") || s.startsWith("\\[") || tableAt(lines, i) || imageAt(s)) break;
      para.push(next);
    }
    for (let close = displayCloser(para.join("\n"), lines, i); close >= 0; close = displayCloser(para.join("\n"), lines, i)) {
      for (; i <= close; i++) para.push(lines[i]);
    }
    blocks.push({ kind: "paragraph", text: para.join("\n") });
  }
  return blocks;
}
var INLINE = /`([^`\n]+)`|\*\*((?:[^*\s]|\*[^*\s][^*]*?\*)(?:(?:[^*]|\*[^*\s][^*]*?\*)*?(?:[^*\s]|\*[^*\s][^*]*?\*))?)\*\*|__([^_\s](?:[^_]*?[^_\s])?)__(?!\w)|\*((?:[^*\s]|\*\*[^*\s](?:[^*]*?[^*\s])?\*\*)(?:(?:[^*]|\*\*[^*\s](?:[^*]*?[^*\s])?\*\*)*?(?:[^*\s]|\*\*[^*\s](?:[^*]*?[^*\s])?\*\*))?)\*|_([^_\s](?:[^_]*?[^_\s])?)_(?!\w)|\[([^\]\n]+)\]\(([A-Za-z]:[\\/][^()\n]+|(?:[^()\s]|\([^()\s]*\))+|[^)\s]+)\)/g;
var isWordChar = (c) => c != null && /\w/.test(c);
function safeWebUrl(raw) {
  try {
    const url = new URL(raw.trim());
    return url.protocol === "http:" || url.protocol === "https:" ? url.href : null;
  } catch {
    return null;
  }
}
function localTarget(raw) {
  let target = raw.trim();
  if (/^file:\/\/\/[A-Za-z]:[\\/]/i.test(target)) {
    try {
      target = decodeURIComponent(target.slice(8));
    } catch {
      return null;
    }
  }
  if (/^[\\/]{2}/.test(target) || target.startsWith("#")) return null;
  if (/^[A-Za-z]:[\\/]/.test(target)) return target;
  if (/^[A-Za-z][\w+.-]*:/.test(target) || /^[\\/]/.test(target)) return null;
  return /[^\s]/.test(target) ? target : null;
}
var EMPHASIS = new RegExp(INLINE.source.slice(INLINE.source.indexOf("|") + 1), "g");
var TIMES = "\uFDD0";
var BEFORE_FACTOR = /[A-Za-z0-9)\]]/;
var FACTOR = /[A-Za-z0-9([]/;
function maskProducts(text) {
  if (!text.includes("*")) return text;
  const open = [-1, -1, -1];
  return text.replace(/\*+/g, (run, at) => {
    const before = text[at - 1] ?? "";
    const after = text[at + run.length] ?? "";
    if (before === "\n") open.fill(-1);
    const short = /[\d)\]]/.test(before) || /[A-Za-z]/.test(before) && !/[A-Za-z]/.test(text[at - 2] ?? "");
    const inside = run.length === 1 ? short && /[A-Za-z0-9]/.test(after) : /\d/.test(before) && /\d/.test(after);
    const from = run.length <= 2 ? open[run.length] : -1;
    if (from >= 0 && /\S/.test(before) && (!inside || !/\s/.test(text.slice(from, at)))) {
      open[run.length] = -1;
      return run;
    }
    if (!BEFORE_FACTOR.test(before)) {
      if (run.length <= 2 && /\S/.test(after)) open[run.length] = at + run.length;
      return run;
    }
    const product = run.length === 1 ? FACTOR.test(after) || /[\d)]/.test(before) && /[-+]/.test(after) && /\d/.test(text[at + 2] ?? "") : run.length === 2 && /[\d)]/.test(before) && /[\d(]/.test(after);
    return product ? TIMES.repeat(run.length) : run;
  });
}
var unmask = (t2) => t2.includes(TIMES) ? t2.split(TIMES).join("*") : t2;
function parseInline(text) {
  const { masked, spans } = protect(text, scan(text));
  return parseMasked(maskProducts(masked), spans, text);
}
function parseMasked(text, spans, source) {
  const out = [];
  const pushText = (raw) => {
    const t2 = unmask(raw);
    if (!t2) return;
    let from = 0;
    const plain = (s) => {
      if (!s) return;
      const last = out[out.length - 1];
      if (last?.kind === "text") last.text += s;
      else out.push({ kind: "text", text: s });
    };
    for (let k = 0; k < t2.length; k++) {
      if (!isMark(t2[k]) || !spans.length) continue;
      plain(t2.slice(from, k));
      from = k + 1;
      const span = spanOf(t2[k], spans);
      if (span.kind === "code") out.push({ kind: "code", text: span.text });
      else if (span.kind === "math") out.push({ kind: "math", tex: span.tex, display: span.display });
      else plain(span.text);
    }
    plain(t2.slice(from));
  };
  const re = new RegExp(EMPHASIS.source, "g");
  let at = 0;
  let m2;
  while (m2 = re.exec(text)) {
    if ((m2[4] != null || m2[2] != null) && isWordChar(text[m2.index - 1])) {
      re.lastIndex = m2.index + 1;
      continue;
    }
    const starred = m2[3] ?? m2[1];
    if (starred != null && (/[^\w\s]/.test(starred[starred.length - 1]) && isWordChar(text[m2.index + m2[0].length]) || /[^\w\s]/.test(starred[0]) && isWordChar(text[m2.index - 1]))) {
      re.lastIndex = m2.index + 1;
      continue;
    }
    pushText(text.slice(at, m2.index));
    at = m2.index + m2[0].length;
    if (m2[5] != null) {
      const target = unprotect(unmask(m2[6]), spans, source);
      const url = safeWebUrl(target);
      const file = url ? null : localTarget(target);
      out.push({ kind: "link", url, ...file ? { file } : {}, children: parseMasked(m2[5], spans, source) });
    } else if (m2[1] != null || m2[2] != null) out.push({ kind: "strong", children: parseMasked(m2[1] ?? m2[2], spans, source) });
    else out.push({ kind: "em", children: parseMasked(m2[3] ?? m2[4], spans, source) });
  }
  pushText(text.slice(at));
  return out;
}
function appendInline(into, nodes) {
  for (const node of nodes) {
    switch (node.kind) {
      case "text":
        into.append(document.createTextNode(node.text));
        break;
      case "code":
        into.append(h("code", { class: "md-code", text: node.text }));
        break;
      case "math":
        into.append(node.display ? mathBlock(node.tex) : renderMath(node.tex, false, true));
        break;
      case "strong":
      case "em": {
        const el = h(node.kind === "strong" ? "strong" : "em");
        appendInline(el, node.children);
        into.append(el);
        break;
      }
      case "link": {
        if (!node.url && node.file) {
          const span = h("span", { class: "md-file", "data-file": node.file });
          appendInline(span, node.children);
          into.append(span);
          break;
        }
        if (!node.url) {
          appendInline(into, node.children);
          break;
        }
        const url = node.url;
        const a = h("a", { class: "md-link", href: url, title: url, target: "_blank", rel: "noopener noreferrer" });
        a.addEventListener("click", (e) => {
          e.preventDefault();
          void Bridge.openUrl(url);
        });
        appendInline(a, node.children);
        into.append(a);
        break;
      }
    }
  }
}
function inline(text, into) {
  appendInline(into, parseInline(text));
}
async function writeClipboard(text) {
  try {
    await navigator.clipboard.writeText(text);
  } catch {
    const area = h("textarea", { style: "position:fixed;opacity:0" });
    area.value = text;
    document.body.append(area);
    area.select();
    document.execCommand("copy");
    area.remove();
  }
}
function copyButton(text, cls = "md-copy", size = 11) {
  const btn = h("button", { class: cls, "data-copy": text, type: "button", title: t(STRINGS.copy), "aria-label": t(STRINGS.copy) }, svg(ICONS.copy, size));
  btn.addEventListener("click", async (e) => {
    e.stopPropagation();
    await writeClipboard(text);
    btn.replaceChildren(svg(ICONS.check, size, { stroke: 2.2 }));
    btn.classList.add("done");
    btn.title = t(STRINGS.copied);
    window.setTimeout(() => {
      btn.replaceChildren(svg(ICONS.copy, size));
      btn.classList.remove("done");
      btn.title = t(STRINGS.copy);
    }, 1500);
  });
  return btn;
}
var WIDE_TABLE = 3;
function render(block, pass) {
  switch (block.kind) {
    case "heading": {
      const el = h("div", { class: block.level <= 2 ? "md-h md-h1" : "md-h" });
      inline(block.text, el);
      return el;
    }
    case "paragraph": {
      const el = h("div", { class: "md-p" });
      inline(block.text, el);
      return el;
    }
    case "code": {
      const diff = /^diff(?:\s|$)/.test(block.lang) ? renderDiffCard(block.code, block.lang.slice(4).trim(), richContext(pass)) : null;
      return diff ?? codeBlockOf(block.lang, block.code, !block.open) ?? h("div", { class: "md-pre" }, h("pre", { text: block.code }), copyButton(block.code));
    }
    case "item": {
      const text = h("span", { class: "md-p" });
      inline(block.text, text);
      const item = h("div", { class: "md-item" }, h("span", { class: "md-bullet", text: block.prefix }), text);
      if (block.indent) item.style.paddingLeft = `${block.indent * 12}px`;
      return item;
    }
    case "quote":
      return quoteRun([block.text]);
    case "table": {
      const cell = (tag, text) => {
        const el = h(tag);
        inline(text, el);
        return el;
      };
      const width = Math.max(block.head.length, ...block.rows.map((r) => r.length));
      if (width > WIDE_TABLE && narrowTables()) {
        return h(
          "div",
          { class: "md-rows" },
          ...block.rows.map((r) => {
            const fields = block.head.slice(1).map((name, n) => [name, r[n + 1] ?? ""]).filter(([, v]) => v);
            return h(
              "div",
              { class: "md-row" },
              cell("div", r[0] ?? ""),
              ...fields.map(([name, value]) => {
                const field = cell("div", value);
                field.className = "md-field";
                field.prepend(h("span", { class: "md-field-name", text: name }));
                return field;
              })
            );
          })
        );
      }
      const row = (tag, cells) => h("tr", {}, ...Array.from({ length: width }, (_, n) => alignCell(cell(tag, cells[n] ?? ""), block.align?.[n])));
      return h(
        "div",
        { class: "md-table" },
        h("table", {}, h("thead", {}, row("th", block.head)), h("tbody", {}, ...block.rows.map((r) => row("td", r))))
      );
    }
    case "rule":
      return h("hr", { class: "md-rule" });
    case "math":
      return mathBlock(block.tex);
    case "callout": {
      const body = h("div", { class: "rc-callout-body" });
      renderMarkdown(body, block.body, { streaming: pass.streaming, scope: `${pass.scope}>${pass.n}`, partial: pass.tail, imagesBefore: pass.images });
      return renderCallout(block.type, block.title, body, (into, text) => inline(text, into));
    }
    case "rich": {
      const done = block.open && !pass.streaming ? { ...block, open: false } : block;
      return renderRich(done, richContext(pass)) ?? render({ kind: "code", lang: `lumo-${block.type}`, code: block.body }, pass);
    }
    case "checklist":
      return renderChecklist({ title: "", items: block.items }, richContext(pass));
    case "image":
      return renderImage(block.alt, block.url, pass.images);
  }
}
function richContext(pass) {
  return {
    markdown: (into, text) => renderMarkdown(into, text, { scope: `${pass.scope}>${pass.n}`, send: pass.send, imagesBefore: pass.images }),
    inline: (into, text) => inline(text, into),
    math: (tex, display) => renderMath(tex, display),
    copyButton: (text) => copyButton(text),
    scope: `${pass.scope}\0${pass.n}`,
    message: pass.scope,
    list: pass.list,
    send: pass.send
  };
}
function checklistOf(block, streaming) {
  if (block.kind === "checklist") return { title: "", items: block.items };
  if (block.kind !== "rich" || block.type !== "checklist" || block.open && streaming) return null;
  return parseChecklist(block.title, block.body);
}
function checklistsIn(markdown, streaming = false) {
  if (!/\[[ xX]\]|lumo-checklist/.test(markdown)) return [];
  return parseMarkdown(markdown).map((b) => checklistOf(b, streaming)).filter((c) => c != null);
}
function mathBlock(tex) {
  return h(
    "div",
    { class: "md-math" },
    h("div", { class: "md-math-scroll" }, renderMath(tex, true)),
    copyButton(`$$${tex.trim()}$$`)
  );
}
function quoteRun(lines) {
  const body = h("div", { class: "md-quote-body" });
  for (const line of lines) {
    const text = h("span", { class: "md-p" });
    inline(line, text);
    body.append(text);
  }
  return h("div", { class: "md-quote" }, h("i"), body);
}
function imagesOf(block) {
  if (block.kind === "image") return 1;
  if (block.kind === "callout" || block.kind === "rich") return block.body.split("\n").filter((l) => imageAt(l.trim())).length;
  return 0;
}
var shown = /* @__PURE__ */ new WeakMap();
function identity(block, n, streaming, tail, images) {
  switch (block.kind) {
    case "rich": {
      if (block.open && streaming) return `pending\0${n}\0${block.type}\0${block.title}`;
      const lists = block.type === "checklist" ? checklistsEpoch() : "";
      return `rich\0${n}\0${lists}\0${block.type}\0${block.title}\0${block.body}\0${block.open}`;
    }
    case "image":
      return `image\0${n}\0${images >= MAX_PER_ANSWER}\0${block.url}\0${block.alt}`;
    case "callout":
      return `callout\0${n}\0${tail}\0${block.type}\0${block.title}\0${block.body}`;
    case "checklist":
      return `checklist\0${n}\0${checklistsEpoch()}\0${block.items.map((i) => `${i.done ? "x" : " "}${i.indent}${i.text}`).join("\n")}`;
    case "code":
      return /^diff(?:\s|$)/.test(block.lang) ? `diff\0${n}\0${block.lang}\0${block.code}` : null;
    default:
      return null;
  }
}
function place(into, nodes) {
  const wanted = new Set(nodes);
  for (const child of Array.from(into.childNodes)) if (!wanted.has(child)) child.remove();
  nodes.forEach((node, i) => {
    const at = into.childNodes[i] ?? null;
    if (at !== node) into.insertBefore(node, at);
  });
}
function renderMarkdown(into, markdown, opts = {}) {
  const streaming = opts.streaming === true;
  const partial = opts.partial ?? (streaming && !markdown.endsWith("\n"));
  const blocks = parseMarkdown(markdown, partial);
  const before = shown.get(into);
  const kept = /* @__PURE__ */ new Map();
  let n = 0;
  let list = 0;
  let images = opts.imagesBefore ?? 0;
  const out = [];
  for (let i = 0; i < blocks.length; i++) {
    const block = blocks[i];
    if (block.kind !== "quote") {
      const tail = partial && i === blocks.length - 1;
      const found = identity(block, n, streaming, tail, images);
      const placed = found != null && opts.send && block.kind === "rich" ? `${found}\0send` : found;
      const counted = placed != null || block.kind === "rich";
      const pass = { streaming, scope: opts.scope ?? "", n, list, send: opts.send, tail, images };
      images += imagesOf(block);
      if (checklistOf(block, streaming)) list++;
      if (counted) n++;
      const el = (placed != null ? before?.get(placed) : void 0) ?? render(block, pass);
      if (placed != null) kept.set(placed, el);
      out.push(el);
      continue;
    }
    const texts = [];
    for (; i < blocks.length && blocks[i].kind === "quote"; i++) texts.push(blocks[i].text);
    i--;
    const lines = [];
    for (let k = 0; k < texts.length; k++) {
      if (!texts[k]) continue;
      let line = texts[k];
      const close = displayCloser(line, texts, k + 1);
      if (close >= 0) {
        line = texts.slice(k, close + 1).join("\n");
        k = close;
      }
      lines.push(line);
    }
    if (lines.length) out.push(quoteRun(lines));
  }
  if (opts.after) out.push(opts.after);
  place(into, out);
  if (kept.size) shown.set(into, kept);
  else shown.delete(into);
}

// serve/text/entry.ts
function markdownHtml(text, streaming = false) {
  const box = document.createElement("div");
  renderMarkdown(box, text, { streaming });
  return box.innerHTML;
}
export {
  MARKS,
  checklistsIn,
  markdownHtml,
  parseInline,
  parseMarkdown,
  protect,
  renderMarkdown,
  renderMath,
  safeWebUrl,
  scan,
  setCodeBlock
};
