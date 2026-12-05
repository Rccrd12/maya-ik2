// Builds serve/web/text.js, Mantissa's text renderer, from Lumo's sources in
// lumo/ (copied as they are in Lumo's repo) and the shims that stand for the
// parts of Lumo's app they import. The few changes to markdown.ts are made
// here, each one checked, so a newer copy of Lumo's files drops in as it is.
//
//   npm i --no-save esbuild && node serve/text/build.mjs
import { build } from "esbuild";
import { readFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const shims = {
  "../core/bridge": "shims/bridge.ts",
  "../i18n/i18n": "shims/i18n.ts",
  "../../i18n/i18n": "shims/i18n.ts",
  "./rich/index": "shims/rich-index.ts",
  "./rich/image": "shims/rich-image.ts",
  "./rich/cards": "shims/rich-cards.ts",
};

/** [what Lumo wrote, what Mantissa's build makes of it] in views/markdown.ts. */
const PATCHES = [
  // Fenced code goes to Mantissa's own block (shims/code.ts).
  ['import { renderMath } from "./math";',
   'import { renderMath } from "./math";\nimport { alignCell, codeBlockOf, narrowTables, tableAlign } from "../../shims/code";'],
  ['  | { kind: "code"; lang: string; code: string }', '  | { kind: "code"; lang: string; code: string; open?: boolean }'],
  ['else blocks.push({ kind: "code", lang, code: code.join("\\n") });',
   'else blocks.push({ kind: "code", lang, code: code.join("\\n"), ...(i >= lines.length ? { open: true } : {}) });'],
  ['return diff ?? h("div", { class: "md-pre" }',
   'return diff ?? codeBlockOf(block.lang, block.code, !block.open) ?? h("div", { class: "md-pre" }'],
  // A table keeps its columns' alignment (|---:|), and is drawn row by row only on a narrow screen (shims/code.ts).
  ['  | { kind: "table"; head: string[]; rows: string[][] }', '  | { kind: "table"; head: string[]; rows: string[][]; align?: string[] }'],
  ['      const head = tableCells(line);', '      const head = tableCells(line), align = tableAlign(lines[i + 1]);'],
  ['blocks.push({ kind: "table", head, rows });', 'blocks.push({ kind: "table", head, rows, ...(align ? { align } : {}) });'],
  ['if (width > WIDE_TABLE) {', 'if (width > WIDE_TABLE && narrowTables()) {'],
  ['(_, n) => cell(tag, cells[n] ?? ""))', '(_, n) => alignCell(cell(tag, cells[n] ?? ""), block.align?.[n]))'],
  // The page keeps the HTML, not the nodes: the copy button carries its text (md.js onCodeClick)...
  ['const btn = h("button", { class: cls, title: t(STRINGS.copy)', 'const btn = h("button", { class: cls, "data-copy": text, type: "button", title: t(STRINGS.copy)'],
  // ...and a link opens on its own, in a new tab.
  ['const a = h("a", { class: "md-link", href: url, title: url });',
   'const a = h("a", { class: "md-link", href: url, title: url, target: "_blank", rel: "noopener noreferrer" });'],
];

const lumo = {
  name: "lumo",
  setup(b) {
    b.onResolve({ filter: /^\.\.?\// }, (args) => {
      if (args.importer.startsWith(join(here, "lumo")) && shims[args.path]) return { path: join(here, shims[args.path]) };
      const p = resolve(args.resolveDir, args.path);
      return { path: /\.[cm]?[jt]s$/.test(p) ? p : `${p}.ts` };
    });
    b.onLoad({ filter: /lumo[\\/]views[\\/]markdown\.ts$/ }, (args) => {
      let src = readFileSync(args.path, "utf8");
      for (const [from, to] of PATCHES) {
        if (src.split(from).length !== 2) throw new Error(`markdown.ts changed, patch no longer applies: ${from}`);
        src = src.replace(from, () => to);
      }
      return { contents: src, loader: "ts" };
    });
  },
};

const out = process.argv[2] ?? join(here, "..", "web", "text.js");
await build({
  entryPoints: [join(here, "entry.ts")],
  bundle: true,
  format: "esm",
  target: "es2020",
  outfile: out,
  plugins: [lumo],
  legalComments: "inline",
  banner: {
    js: "// Mantissa's text renderer: Markdown and TeX (as MathML), from Lumo - github.com/Rccrd12/Lumo, MIT\n" +
      "// (Copyright (c) 2026 Louis Raillé, Riccardo Gentili; serve/text/lumo/LICENSE). Built by serve/text/build.mjs: don't edit, rebuild.",
  },
  logLevel: "warning",
});
console.log(`wrote ${out}`);
