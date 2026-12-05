// Lumo's tests of its Markdown (windows/tests/markdown.test.mjs), run on
// Mantissa's build of it (serve/web/text.js). Left out: Lumo's own cards
// (```lumo-steps and the rest) and its Rust bridge, which Mantissa doesn't
// have; changed: a link opens in a new tab, a task list is .md-tasks, an
// image line a link (.md-image-link), an unclosed fence is marked open, a
// table keeps its rule's alignment (align, only when the rule has a colon).
//
// Markdown in the chat's answers (src/views/markdown.ts): blocks are parsed
// line by line, inline syntax is parsed to a tree, and rendering
// builds DOM nodes from text only — never HTML — with http(s)-only links.

import { beforeEach, test } from "node:test";
import assert from "node:assert/strict";
import { installFakeDom } from "./fakedom.mjs";
import { calls, sent } from "./bridge-calls.mjs";

const dom = installFakeDom();
const { parseMarkdown, parseInline, renderMarkdown, safeWebUrl } = await import("../../web/text.js");

beforeEach(() => {
  calls.length = 0;
});

// ── Blocks ────────────────────────────────────────────────────────────────────

test("headings need a space after the hashes", () => {
  assert.deepEqual(parseMarkdown("# Title\n## Sub\n####### Deep"), [
    { kind: "heading", level: 1, text: "Title" },
    { kind: "heading", level: 2, text: "Sub" },
    { kind: "heading", level: 6, text: "Deep" },
  ]);
  assert.deepEqual(parseMarkdown("#hashtag"), [{ kind: "paragraph", text: "#hashtag" }]);
});

test("a fenced code block keeps its lines as they are, language apart", () => {
  const md = "Before\n```python\nprint('hi')\n  indented\n\n# not a heading\n```\nAfter";
  assert.deepEqual(parseMarkdown(md), [
    { kind: "paragraph", text: "Before" },
    { kind: "code", lang: "python", code: "print('hi')\n  indented\n\n# not a heading" },
    { kind: "paragraph", text: "After" },
  ]);
  // An unclosed fence runs to the end, as while an answer is still streaming.
  // (Mantissa: marked open, so its block shows no Preview until it closes.)
  assert.deepEqual(parseMarkdown("```\nlet x"), [{ kind: "code", lang: "", code: "let x", open: true }]);
});

test("lists keep their markers and nesting", () => {
  assert.deepEqual(parseMarkdown("- one\n* two\n  + nested\n1. first\n12. twelfth"), [
    { kind: "item", prefix: "•", text: "one", indent: 0 },
    { kind: "item", prefix: "•", text: "two", indent: 0 },
    { kind: "item", prefix: "•", text: "nested", indent: 1 },
    { kind: "item", prefix: "1.", text: "first", indent: 0 },
    { kind: "item", prefix: "12.", text: "twelfth", indent: 0 },
  ]);
});

test("quotes, rules and paragraphs that stop at the next block", () => {
  assert.deepEqual(parseMarkdown("> quoted\n>\n---\nline one\nline two\n- item\n\npara"), [
    { kind: "quote", text: "quoted" },
    { kind: "quote", text: "" },
    { kind: "rule" },
    { kind: "paragraph", text: "line one\nline two" },
    { kind: "item", prefix: "•", text: "item", indent: 0 },
    { kind: "paragraph", text: "para" },
  ]);
  assert.deepEqual(parseMarkdown("a\r\nb"), [{ kind: "paragraph", text: "a\nb" }]);
  assert.deepEqual(parseMarkdown(""), []);
});

// ── Inline ────────────────────────────────────────────────────────────────────

test("inline code, bold, italic and links nest as a tree", () => {
  assert.deepEqual(parseInline("Use `npm ci` **now**, *really* or __not__ _ever_."), [
    { kind: "text", text: "Use " },
    { kind: "code", text: "npm ci" },
    { kind: "text", text: " " },
    { kind: "strong", children: [{ kind: "text", text: "now" }] },
    { kind: "text", text: ", " },
    { kind: "em", children: [{ kind: "text", text: "really" }] },
    { kind: "text", text: " or " },
    { kind: "strong", children: [{ kind: "text", text: "not" }] },
    { kind: "text", text: " " },
    { kind: "em", children: [{ kind: "text", text: "ever" }] },
    { kind: "text", text: "." },
  ]);
  assert.deepEqual(parseInline("[**Docs**](https://example.com/a?b=1)"), [
    { kind: "link", url: "https://example.com/a?b=1", children: [{ kind: "strong", children: [{ kind: "text", text: "Docs" }] }] },
  ]);
});

test("snake_case words and code spans are not italics", () => {
  assert.deepEqual(parseInline("call my_long_name now"), [{ kind: "text", text: "call my_long_name now" }]);
  assert.deepEqual(parseInline("`a *b* c`"), [{ kind: "code", text: "a *b* c" }]);
  assert.deepEqual(parseInline("2 * 3 * 4"), [{ kind: "text", text: "2 * 3 * 4" }]);
});

test("a star between numbers or letters is a multiplication, not italics", () => {
  const plain = (s) => assert.deepEqual(parseInline(s), [{ kind: "text", text: s }], s);
  // As written in the chat: the two lines are one paragraph.
  plain("A me esce 8*10^-9.\nHo fatto (2.25*10^-9*0.4^3)/(2*8,99*10^9*10^-12)");
  plain("F = k*q1*q2/r^2, a*b*c, (a+b)*(c+d)*e, x[0]*y[1]*2");
  plain("2*-3 and 4*+5, 2**10 and (a+b)**(n-1) and 3**(2*x)");
  // Copy, the code span and the formula keep the stars as written.
  assert.deepEqual(parseInline("`2*3*4` and $2*3*4$"), [
    { kind: "code", text: "2*3*4" },
    { kind: "text", text: " and " },
    { kind: "math", tex: "2*3*4", display: false },
  ]);
  // Emphasis around a product still works, and keeps the product's stars.
  assert.deepEqual(parseInline("*area = b*h* and **2*3 = 6**"), [
    { kind: "em", children: [{ kind: "text", text: "area = b*h" }] },
    { kind: "text", text: " and " },
    { kind: "strong", children: [{ kind: "text", text: "2*3 = 6" }] },
  ]);
  // Bold and italics next to a letter, as answers write them, are untouched.
  assert.deepEqual(parseInline("the **API**s, the **1990**s, *really*, l'**idea**"), [
    { kind: "text", text: "the " },
    { kind: "strong", children: [{ kind: "text", text: "API" }] },
    { kind: "text", text: "s, the " },
    { kind: "strong", children: [{ kind: "text", text: "1990" }] },
    { kind: "text", text: "s, " },
    { kind: "em", children: [{ kind: "text", text: "really" }] },
    { kind: "text", text: ", l'" },
    { kind: "strong", children: [{ kind: "text", text: "idea" }] },
  ]);
  assert.deepEqual(parseInline("**Nota**(vedi sotto) e **Passo**1"), [
    { kind: "strong", children: [{ kind: "text", text: "Nota" }] },
    { kind: "text", text: "(vedi sotto) e " },
    { kind: "strong", children: [{ kind: "text", text: "Passo" }] },
    { kind: "text", text: "1" },
  ]);
  // An emphasis around one word closes right before a letter or a bracket.
  assert.deepEqual(parseInline("the *n*th term of *a*, the *API*s, **2**(two)"), [
    { kind: "text", text: "the " },
    { kind: "em", children: [{ kind: "text", text: "n" }] },
    { kind: "text", text: "th term of " },
    { kind: "em", children: [{ kind: "text", text: "a" }] },
    { kind: "text", text: ", the " },
    { kind: "em", children: [{ kind: "text", text: "API" }] },
    { kind: "text", text: "s, " },
    { kind: "strong", children: [{ kind: "text", text: "2" }] },
    { kind: "text", text: "(two)" },
  ]);
  // A number before the closing stars, and a bracket after them.
  assert.deepEqual(parseInline("**Passo 1**(opzionale) e *Fase 2*(vedi sotto)"), [
    { kind: "strong", children: [{ kind: "text", text: "Passo 1" }] },
    { kind: "text", text: "(opzionale) e " },
    { kind: "em", children: [{ kind: "text", text: "Fase 2" }] },
    { kind: "text", text: "(vedi sotto)" },
  ]);
  // Stars that open or close nothing: a space inside them, or punctuation
  // inside and a letter outside.
  for (const s of ["cancella i file *.tmp e *.log", "def f(*args, **kwargs)", "x ** 2 + y ** 2"]) {
    assert.deepEqual(parseInline(s), [{ kind: "text", text: s }], s);
  }
  // Italics inside bold, bold inside italics, both at once, and stars written escaped.
  assert.deepEqual(parseInline("**Nota: usa *sempre* il backup**"), [
    { kind: "strong", children: [{ kind: "text", text: "Nota: usa " }, { kind: "em", children: [{ kind: "text", text: "sempre" }] }, { kind: "text", text: " il backup" }] },
  ]);
  assert.deepEqual(parseInline("*(Per il futuro: il `403` dipende da **Lumo GitHub Vault**.)*"), [
    {
      kind: "em",
      children: [
        { kind: "text", text: "(Per il futuro: il " },
        { kind: "code", text: "403" },
        { kind: "text", text: " dipende da " },
        { kind: "strong", children: [{ kind: "text", text: "Lumo GitHub Vault" }] },
        { kind: "text", text: ".)" },
      ],
    },
  ]);
  assert.deepEqual(parseInline("***Nota** importante* e *molto **importante***"), [
    { kind: "em", children: [{ kind: "strong", children: [{ kind: "text", text: "Nota" }] }, { kind: "text", text: " importante" }] },
    { kind: "text", text: " e " },
    { kind: "em", children: [{ kind: "text", text: "molto " }, { kind: "strong", children: [{ kind: "text", text: "importante" }] }] },
  ]);
  assert.deepEqual(parseInline("*aperto e **chiuso**"), [
    { kind: "text", text: "*aperto e " },
    { kind: "strong", children: [{ kind: "text", text: "chiuso" }] },
  ]);
  assert.deepEqual(parseInline("***molto importante***"), [
    { kind: "strong", children: [{ kind: "em", children: [{ kind: "text", text: "molto importante" }] }] },
  ]);
  assert.deepEqual(parseInline("\\*asterisco\\* e my\\_var"), [{ kind: "text", text: "*asterisco* e my_var" }]);
  assert.deepEqual(parseInline("*hi!* then a*b"), [
    { kind: "em", children: [{ kind: "text", text: "hi!" }] },
    { kind: "text", text: " then a*b" },
  ]);
  assert.deepEqual(parseInline("这是**重要**的"), [
    { kind: "text", text: "这是" },
    { kind: "strong", children: [{ kind: "text", text: "重要" }] },
    { kind: "text", text: "的" },
  ]);
  // A link's address keeps its stars too.
  assert.deepEqual(parseInline("[a](https://example.com/a*b)"), [
    { kind: "link", url: "https://example.com/a*b", children: [{ kind: "text", text: "a" }] },
  ]);
});

test("a question with products shows its stars, in the bubble as in an answer", () => {
  const root = document.createElement("div");
  renderMarkdown(root, "A me esce 8*10^-9.\nHo fatto (2.25*10^-9*0.4^3)/(2*8,99*10^9*10^-12)");
  assert.equal(root.querySelectorAll("em").length, 0);
  assert.match(root.textContent, /8\*10\^-9\.[\s\S]*\(2\.25\*10\^-9\*0\.4\^3\)\/\(2\*8,99\*10\^9\*10\^-12\)/);
});

test("only http and https addresses become links", () => {
  assert.equal(safeWebUrl("https://example.com"), "https://example.com/");
  assert.equal(safeWebUrl("http://localhost:3000/x"), "http://localhost:3000/x");
  for (const bad of ["javascript:alert(1)", "JaVaScRiPt:alert(1)", "file:///etc/passwd", "data:text/html,<b>x</b>", "vbscript:x", "/relative", "mailto:a@b.c", "not a url"]) {
    assert.equal(safeWebUrl(bad), null, bad);
  }
  // The address's parentheses pair up: all of it is the (refused) address.
  assert.deepEqual(parseInline("[click](javascript:alert(1))"), [
    { kind: "link", url: null, children: [{ kind: "text", text: "click" }] },
  ]);
  // Wikimedia's file names often have them; an unpaired one still ends the address as before.
  assert.deepEqual(parseInline("[Saturn](https://commons.wikimedia.org/wiki/File:Saturn_(cropped).jpg) and (this)"), [
    { kind: "link", url: "https://commons.wikimedia.org/wiki/File:Saturn_(cropped).jpg", children: [{ kind: "text", text: "Saturn" }] },
    { kind: "text", text: " and (this)" },
  ]);
  assert.deepEqual(parseInline("[a](https://a.org/b(c)"), [
    { kind: "link", url: "https://a.org/b(c", children: [{ kind: "text", text: "a" }] },
  ]);
});

// ── Rendering ─────────────────────────────────────────────────────────────────

test("markup in an answer is shown as text, never parsed", () => {
  const root = dom.root();
  const evil = '<img src=x onerror="alert(1)"> **<script>alert(2)</script>**\n```\n<b>code</b>\n```';
  renderMarkdown(root, evil); // fakedom throws if anything touches innerHTML
  assert.equal(root.find("IMG").length, 0);
  assert.equal(root.find("SCRIPT").length, 0);
  assert.equal(root.find("B").length, 0);
  assert.match(root.textContent, /<img src=x onerror="alert\(1\)">/);
  assert.equal(root.find("STRONG")[0].textContent, "<script>alert(2)</script>");
  assert.equal(root.find("PRE")[0].textContent, "<b>code</b>");
});

test("each block becomes its own element", () => {
  const root = dom.root();
  renderMarkdown(root, "## Answer\n\nHere:\n\n- **item 1**\n- item 2\n\n> note\n\n---\n\n```js\nx()\n```");
  const classes = root.children.map((c) => c.className);
  assert.deepEqual(classes, ["md-h md-h1", "md-p", "md-item", "md-item", "md-quote", "md-rule", "md-pre"]);
  assert.equal(root.find(".md-bullet")[0].textContent, "•");
  assert.equal(root.find(".md-copy").length, 1);
  // Rendering again replaces, it never appends.
  renderMarkdown(root, "plain");
  assert.equal(root.children.length, 1);
});

test("a web link opens in a new tab; anything else is plain text", () => {
  const root = dom.root();
  renderMarkdown(root, "See [the docs](https://example.com/docs) or [this](file:///etc/passwd).");
  const links = root.find("A");
  assert.equal(links.length, 1);
  assert.equal(links[0].getAttribute("href"), "https://example.com/docs");
  assert.equal(links[0].getAttribute("target"), "_blank");
  assert.equal(links[0].getAttribute("rel"), "noopener noreferrer");
  assert.match(root.textContent, /or this\.$/);
});

test("a table: header, rows and pipes escaped in cells; a lone pipe line stays text", () => {
  assert.deepEqual(parseMarkdown("Intro\n| A | B |\n|---|:-:|\n| 1 | `x` \\| y |\n| 2 |\nafter"), [
    { kind: "paragraph", text: "Intro" },
    { kind: "table", head: ["A", "B"], rows: [["1", "`x` | y"], ["2"]], align: ["", "center"] },
    { kind: "paragraph", text: "after" },
  ]);
  assert.deepEqual(parseMarkdown("| not a table"), [{ kind: "paragraph", text: "| not a table" }]);
  const root = document.createElement("div");
  renderMarkdown(root, "| A | B |\n|---|---|\n| **1** | 2 |\n| 3 |");
  const table = root.querySelector(".md-table");
  assert.ok(table);
  assert.equal(table.find("TH").length, 2);
  // Short rows are filled out to the table's width.
  assert.equal(table.find("TD").length, 4);
  assert.equal(table.find("STRONG").length, 1);
  // Mantissa: a wide table stays a table (cards only on a narrow screen), its figures aligned as the rule says.
  const wide = document.createElement("div");
  renderMarkdown(wide, "| A | B | C | D | E |\n|---|---:|---:|:-:|---|\n| x | 1 | 2 | 3 | y |");
  assert.ok(wide.querySelector(".md-table"));
  assert.equal(wide.querySelector(".md-rows"), null);
  assert.equal(wide.find("TD")[1].className, "md-right");
  assert.equal(wide.find("TD")[3].className, "md-center");
});

// ── Rich cards (views/rich) ──────────────────────────────────────────────────

test("GitHub's alerts: the kind, an optional title, the quote lines under it as Markdown", () => {
  assert.deepEqual(parseMarkdown("Intro\n> [!WARNING]\n> Careful **now**\n>\n> $$x$$\nafter"), [
    { kind: "paragraph", text: "Intro" },
    { kind: "callout", type: "warning", title: "", body: "Careful **now**\n\n$$x$$" },
    { kind: "paragraph", text: "after" },
  ]);
  assert.deepEqual(parseMarkdown(">[!tip] First rule"), [{ kind: "callout", type: "tip", title: "First rule", body: "" }]);
  // An unknown kind stays a quote.
  assert.deepEqual(parseMarkdown("> [!SHOUT] hey"), [{ kind: "quote", text: "[!SHOUT] hey" }]);

  const root = dom.root();
  renderMarkdown(root, "> [!IMPORTANT] Prima regola\n> **Le tensioni** sono uguali.");
  const card = root.querySelector(".rc-callout");
  assert.ok(card);
  assert.equal(card.className, "rc-callout rc-important");
  assert.match(card.textContent, /^Prima regola/);
  assert.equal(card.find("STRONG")[0].textContent, "Le tensioni");
  renderMarkdown(root, "> [!NOTE]\n> text");
  assert.match(root.querySelector(".rc-callout-head").textContent, /Note/);
});

test("a title's Markdown is read, on an alert as on a card: **bold** shows bold, not its stars", () => {
  const root = dom.root();
  renderMarkdown(root, "> [!TIP] Come scegliere f: la regola **LIATE**\n> Logaritmi prima.");
  const head = root.querySelector(".rc-callout-head");
  assert.equal(head.textContent, "Come scegliere f: la regola LIATE");
  assert.equal(head.find("STRONG")[0].textContent, "LIATE");

});

test("a line that is only an https image is an image block; anything else stays text", () => {
  assert.deepEqual(parseMarkdown("See:\n![Op-amp](https://upload.wikimedia.org/a.png)\nafter"), [
    { kind: "paragraph", text: "See:" },
    { kind: "image", alt: "Op-amp", url: "https://upload.wikimedia.org/a.png" },
    { kind: "paragraph", text: "after" },
  ]);
  assert.deepEqual(parseMarkdown('![x](https://a.org/b.jpg "title")'), [{ kind: "image", alt: "x", url: "https://a.org/b.jpg" }]);
  for (const md of ["![x](http://a.org/b.png)", "![x](file:///c:/a.png)", "![x](javascript:alert(1))", "text ![x](https://a.org/b.png)"]) {
    assert.notEqual(parseMarkdown(md)[0].kind, "image", md);
  }
});

test("a lumo- block holds code blocks: inside a ```` fence, or a ```lang one inside ```", () => {
  const steps = "## Install\n```bash\nnpm i\n```\n## Run\n```\nnpm start\n```";
  assert.deepEqual(parseMarkdown("````lumo-steps Setup\n" + steps + "\n````\nafter"), [
    { kind: "rich", type: "steps", title: "Setup", body: steps, open: false },
    { kind: "paragraph", text: "after" },
  ]);
  // Three backticks: a ```bash opens a block of its own, its bare ``` closes it.
  assert.deepEqual(parseMarkdown("```lumo-steps Setup\n## Install\n```bash\nnpm i\n```\n## Run\nnpm start\n```\nafter"), [
    { kind: "rich", type: "steps", title: "Setup", body: "## Install\n```bash\nnpm i\n```\n## Run\nnpm start", open: false },
    { kind: "paragraph", text: "after" },
  ]);
  // A ```` block closes only on four backticks or more.
  assert.equal(parseMarkdown("````lumo-steps S\n## A\n```\n## B")[0].open, true);
  // Plain code fences are read as they always were.
  assert.deepEqual(parseMarkdown("```js\na\n```"), [{ kind: "code", lang: "js", code: "a" }]);
});

test("an image's address may hold parentheses that pair up, or be written in <…>", () => {
  const url = "https://upload.wikimedia.org/wikipedia/commons/c/c7/Saturn_during_Equinox_(cropped).jpg";
  assert.deepEqual(parseMarkdown(`![Saturn](${url})`), [{ kind: "image", alt: "Saturn", url }]);
  assert.deepEqual(parseMarkdown(`![Saturn](<${url}>)`), [{ kind: "image", alt: "Saturn", url }]);
  assert.deepEqual(parseMarkdown(`![Saturn](${url} "Saturn")`), [{ kind: "image", alt: "Saturn", url }]);
  assert.equal(parseMarkdown(`![Saturn](${url}) and more`)[0].kind, "paragraph");
});

test("an alert written right under a paragraph starts there, with or without a space after >", () => {
  assert.deepEqual(parseMarkdown("Some text\n>[!NOTE]\n> body"), [
    { kind: "paragraph", text: "Some text" },
    { kind: "callout", type: "note", title: "", body: "body" },
  ]);
});

test("a task list is a checklist; a list mixing task and plain items stays a list", () => {
  assert.deepEqual(parseMarkdown("Steps:\n- [ ] One `a`\n* [x] Two\n\n+ [X] Three\n  wrapped\nafter"), [
    { kind: "paragraph", text: "Steps:" },
    {
      kind: "checklist",
      items: [
        { text: "One `a`", done: false, indent: 0 },
        { text: "Two", done: true, indent: 0 },
        { text: "Three wrapped", done: true, indent: 0 },
      ],
    },
    { kind: "paragraph", text: "after" },
  ]);
  assert.deepEqual(parseMarkdown("- [ ] a\n- plain\n- [x] b"), [
    { kind: "item", prefix: "•", text: "[ ] a", indent: 0 },
    { kind: "item", prefix: "•", text: "plain", indent: 0 },
    { kind: "item", prefix: "•", text: "[x] b", indent: 0 },
  ]);
  // Not a task: no space after the box, or nothing in it.
  assert.equal(parseMarkdown("- [ ]")[0].kind, "item");
  assert.equal(parseMarkdown("- [x]done")[0].kind, "item");
  assert.deepEqual(parseMarkdown("```lumo-checklist Release 0.21.0\n- [ ] a\n- [x] b\n```"), [
    { kind: "rich", type: "checklist", title: "Release 0.21.0", body: "- [ ] a\n- [x] b", open: false },
  ]);
  const root = dom.root();
  renderMarkdown(root, "- [ ] a\n- [x] b");
  assert.ok(root.querySelector(".md-tasks"));
  assert.equal(root.find(".md-task").length, 2);
});

test("a rich block's name written as an alert's: alone it is not shown, with quote lines it is the block", async () => {
  const { checklistsIn } = await import("../../web/text.js");
  // As a model wrote it once: the mark on its own, the real block after it.
  const answer =
    "Prima di inviarla:\n\n> [!lumo-checklist]\n\n```lumo-checklist Prima di premere Invia\n- [ ] Sostituire [NUMERO ORDINE]\n- [ ] Allegare il video\n```\n\nIn bocca al lupo";
  assert.deepEqual(parseMarkdown(answer), [
    { kind: "paragraph", text: "Prima di inviarla:" },
    { kind: "rich", type: "checklist", title: "Prima di premere Invia", body: "- [ ] Sostituire [NUMERO ORDINE]\n- [ ] Allegare il video", open: false },
    { kind: "paragraph", text: "In bocca al lupo" },
  ]);
  assert.equal(checklistsIn(answer).length, 1);
  const root = dom.root();
  renderMarkdown(root, answer);
  assert.equal(root.find(".md-quote").length, 0);
  assert.equal(root.find(".md-tasks").length, 1);
  assert.doesNotMatch(root.textContent, /lumo-checklist/);
  // Without the >, or in bold, alone on its line: not shown either.
  assert.deepEqual(parseMarkdown("[!lumo-checklist]\n\nText"), [{ kind: "paragraph", text: "Text" }]);
  assert.deepEqual(parseMarkdown("> **[!LUMO-CHECKLIST]**"), []);
  // The block written as the alert: its quote lines are the block.
  assert.deepEqual(parseMarkdown("> [!lumo-checklist] Release\n> - [ ] a\n> - [x] b\n>\nAfter"), [
    { kind: "rich", type: "checklist", title: "Release", body: "- [ ] a\n- [x] b", open: false },
    { kind: "paragraph", text: "After" },
  ]);
  assert.deepEqual(parseMarkdown("> [!lumo-checklist] Release\n> - [ ] a", true)[0].open, true);
  // A title and nothing under it: the title stays, as text.
  assert.deepEqual(parseMarkdown("> [!lumo-checklist] Release"), [{ kind: "paragraph", text: "Release" }]);
  // Text after a mark with no >, or a name that is no rich block: left as written.
  assert.deepEqual(parseMarkdown("[!lumo-checklist] in a sentence"), [{ kind: "paragraph", text: "[!lumo-checklist] in a sentence" }]);
  assert.deepEqual(parseMarkdown("> [!lumo-recipe]"), [{ kind: "quote", text: "[!lumo-recipe]" }]);
});

test("a task list followed by a numbered list is still a checklist, the numbered list a list", () => {
  const items = [
    { text: "a", done: false, indent: 0 },
    { text: "b", done: true, indent: 0 },
  ];
  assert.deepEqual(parseMarkdown("- [ ] a\n- [x] b\n\n1. Next\n2. Then"), [
    { kind: "checklist", items },
    { kind: "item", prefix: "1.", text: "Next", indent: 0 },
    { kind: "item", prefix: "2.", text: "Then", indent: 0 },
  ]);
  assert.deepEqual(parseMarkdown("- [ ] a\n- [x] b\n1. Next"), [
    { kind: "checklist", items },
    { kind: "item", prefix: "1.", text: "Next", indent: 0 },
  ]);
  assert.deepEqual(parseMarkdown("1. Do this\n\n- [ ] a\n- [x] b"), [
    { kind: "item", prefix: "1.", text: "Do this", indent: 0 },
    { kind: "checklist", items },
  ]);
  // A numbered list nested under a task item still makes it a plain list.
  assert.equal(parseMarkdown("- [ ] a\n  1. sub\n- [x] b")[0].kind, "item");
});

test("an image line that is not an https image stays in its paragraph", () => {
  for (const img of ["![img](pic.png)", "![img](http://x.com/a.png)"]) {
    assert.deepEqual(parseMarkdown(`Para\n${img}`), [{ kind: "paragraph", text: `Para\n${img}` }]);
  }
  assert.deepEqual(parseMarkdown("Para\n![img](https://x.com/a.png)"), [
    { kind: "paragraph", text: "Para" },
    { kind: "image", alt: "img", url: "https://x.com/a.png" },
  ]);
});

test("an image line still being written loads nothing until its line is done", () => {
  const url = "https://upload.wikimedia.org/wikipedia/commons/c/c7/Saturn_(cropped).jpg";
  const cut = "Here:\n![Saturn](https://upload.wikimedia.org/wikipedia/commons/c/c7/Saturn_(cropped)";
  assert.equal(parseMarkdown(cut).at(-1).kind, "image", "a finished text reads it as it is");
  assert.deepEqual(parseMarkdown(cut, true).map((b) => b.kind), ["paragraph", "paragraph"]);
  const root = dom.root();
  renderMarkdown(root, cut, { streaming: true, scope: "c#1" });
  renderMarkdown(root, `Here:\n![Saturn](${url})`, { streaming: true, scope: "c#1" });
  assert.equal(root.querySelector(".md-image-link"), null);
  assert.equal(calls.filter(([cmd]) => cmd === "web_image").length, 0);
  // The next line has started, or the answer is done: the image.
  renderMarkdown(root, `Here:\n![Saturn](${url})\nMore`, { streaming: true, scope: "c#1" });
  assert.ok(root.querySelector(".md-image-link"));
  const done = dom.root();
  renderMarkdown(done, `Here:\n![Saturn](${url})`, { scope: "c#1" });
  assert.ok(done.querySelector(".md-image-link"));
  // In an alert at the end of the text as well, and the alert is drawn again once its line is done.
  const alert = dom.root();
  renderMarkdown(alert, `> [!NOTE]\n> ![Saturn](${url})`, { streaming: true, scope: "c#2" });
  assert.equal(alert.querySelector(".md-image-link"), null);
  renderMarkdown(alert, `> [!NOTE]\n> ![Saturn](${url})\n\nMore`, { streaming: true, scope: "c#2" });
  assert.ok(alert.querySelector(".md-image-link"));
  renderMarkdown(alert, `> [!NOTE]\n> ![Saturn](${url})`, { scope: "c#2" });
  assert.ok(alert.querySelector(".md-image-link"));
});

test("a code block holds a shorter fence, and one indented under a list item is still one", () => {
  const nested = parseMarkdown("````markdown\n```js\nlet a = 1;\n```\n````\nAfter");
  assert.deepEqual(nested, [
    { kind: "code", lang: "markdown", code: "```js\nlet a = 1;\n```" },
    { kind: "paragraph", text: "After" },
  ]);
  const listed = parseMarkdown("1. Run this:\n   ```bash\n   ls -la\n     cd x\n   ```\n2. Done");
  assert.deepEqual(listed.map((b) => b.kind), ["item", "code", "item"]);
  assert.deepEqual(listed[1], { kind: "code", lang: "bash", code: "ls -la\n  cd x" });
  // A paragraph ends where an indented fence starts.
  assert.deepEqual(parseMarkdown("Text\n  ```\nx\n  ```").map((b) => b.kind), ["paragraph", "code"]);
});

test("a star or an underscore inside a formula never opens or closes an emphasis", () => {
  assert.deepEqual(parseInline("**Formula: $x^*$ ottimo**"), [
    { kind: "strong", children: [{ kind: "text", text: "Formula: " }, { kind: "math", tex: "x^*", display: false }, { kind: "text", text: " ottimo" }] },
  ]);
  assert.deepEqual(parseInline("_Nota: per $x_1$ vale zero_"), [
    { kind: "em", children: [{ kind: "text", text: "Nota: per " }, { kind: "math", tex: "x_1", display: false }, { kind: "text", text: " vale zero" }] },
  ]);
  assert.deepEqual(parseInline("*$a*b$*"), [{ kind: "em", children: [{ kind: "math", tex: "a*b", display: false }] }]);
  // Nor inside code; prices stay text, as before.
  assert.deepEqual(parseInline("`a*b*c` e 25$, 12$"), [{ kind: "code", text: "a*b*c" }, { kind: "text", text: " e 25$, 12$" }]);
});

test("a pipe inside a formula or code stays in its cell, and \\| stays TeX's in a formula", () => {
  const [table] = parseMarkdown("| a | b | c |\n|---|---|---|\n| $|x|$ | $\\|v\\|$ | `x\\|y` and a\\|b |");
  assert.deepEqual(table.rows, [["$|x|$", "$\\|v\\|$", "`x|y` and a|b"]]);
});

test("a $$ left open swallows nothing past a blank line, a heading or a fence", () => {
  const blocks = parseMarkdown("Costa $$ tanto\n# Titolo\n- uno\n\n```\ncode\n```\nfine $$ qui");
  assert.deepEqual(blocks.map((b) => b.kind), ["paragraph", "heading", "item", "code", "paragraph"]);
  assert.deepEqual(parseMarkdown("Costa $$ tanto\n\naltro $$ qui").map((b) => b.kind), ["paragraph", "paragraph"]);
  // At the start of a line, the same: text when a blank line, a heading or a
  // fence comes before its closer, a formula when the text ends first (an
  // answer still being written).
  assert.deepEqual(parseMarkdown("$$\nx = 1\n\n# Titolo"), [
    { kind: "paragraph", text: "$$\nx = 1" },
    { kind: "heading", level: 1, text: "Titolo" },
  ]);
  assert.deepEqual(parseMarkdown("$$\nx = 1\ny = 2"), [{ kind: "math", tex: "\nx = 1\ny = 2" }]);
  // Closed before any of them, it runs across what looks like a list.
  assert.deepEqual(parseMarkdown("Quindi $$\n- x + y\n= 3$$\nfine"), [
    { kind: "paragraph", text: "Quindi $$\n- x + y\n= 3$$" },
    { kind: "paragraph", text: "fine" },
  ]);
});

test("quote lines join only around a formula that closes", () => {
  const open = dom.root();
  renderMarkdown(open, "> Prezzo $$ alto\n> riga due\n> riga tre");
  assert.equal(open.find(".md-p").length, 3);
  const blank = dom.root();
  renderMarkdown(blank, "> uno $$\n>\n> due $$");
  assert.equal(blank.find(".md-p").length, 2);
  const formula = dom.root();
  renderMarkdown(formula, "> Ricorda\n> $$\n> E = mc^2\n> $$");
  assert.equal(formula.find(".md-p").length, 2);
});

test("past the marks there are, the first formulas are kept and the rest stay as written", async () => {
  const { MARKS, protect } = await import("../../web/text.js");
  const text = Array.from({ length: MARKS + 5 }, (_, k) => `$x_${k}$`).join(" ") + " ";
  const { masked, spans } = protect(text);
  assert.equal(spans.length, MARKS);
  assert.ok(masked.endsWith(`$x_${MARKS + 4}$ �`));
  const nodes = parseInline(text);
  assert.equal(nodes.filter((n) => n.kind === "math").length, MARKS);
  assert.ok(nodes.at(-1).text.includes(`$x_${MARKS}$`));
});

test("a ~~~ fence is a code block too, closed only by the same mark", () => {
  assert.deepEqual(parseMarkdown("~~~python\nx = 1\n```\ny\n~~~\nfine"), [
    { kind: "code", lang: "python", code: "x = 1\n```\ny" },
    { kind: "paragraph", text: "fine" },
  ]);
  // Inside a lumo- card, a ~~~ block holds a ``` line, which closes nothing.
  const [card] = parseMarkdown("```lumo-steps\n## A\n~~~\n```\n~~~\n## B\n$$x$$\n```");
  assert.equal(card.open, false);
  assert.equal(card.body, "## A\n~~~\n```\n~~~\n## B\n$$x$$");
});

test("a code span closes on a run of its own length: a longer run inside is part of the code", async () => {
  const { scan } = await import("../../web/text.js");
  const code = (text) => scan(text).filter((s) => s.kind === "code").map((s) => s.text);
  assert.deepEqual(code("`a``b` and `x *y* z`"), ["a``b", "x *y* z"]);
  assert.deepEqual(code("``a`b`` c"), ["a`b"]);
  assert.deepEqual(code("`open only"), []);
  const nodes = parseInline("`a``b` and `x *y* z`");
  assert.ok(!nodes.some((n) => n.kind === "italic" || n.kind === "em"), "the * inside code is no emphasis");
});
