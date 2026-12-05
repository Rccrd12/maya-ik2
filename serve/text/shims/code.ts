// How a fenced code block is drawn: Mantissa's own block (md.js codeBlock,
// with its highlighting and its Preview, Wrap, Download and Copy buttons) once
// md.js hands it over; Lumo's plain block until then (the tests).
export type CodeBlock = (lang: string, code: string, complete: boolean) => HTMLElement | null;
let drawer: CodeBlock | null = null;
export function setCodeBlock(fn: CodeBlock | null): void {
  drawer = fn;
}
export function codeBlockOf(lang: string, code: string, complete: boolean): HTMLElement | null {
  return drawer ? drawer(lang, code, complete) : null;
}

// A table with more columns than the chat holds is drawn row by row (Lumo's
// cards) only on a narrow screen: on a desktop the table itself, scrolling on
// its own when wider than the chat, keeps its columns side by side.
export function narrowTables(): boolean {
  return typeof matchMedia === "function" && matchMedia("(max-width: 640px)").matches;
}
// A table's columns aligned as its rule line says (`|---:|:--:|`): right and
// centre (a column of figures reads down its last digit); null when no colon.
export function tableAlign(rule: string): string[] | null {
  if (!rule.includes(":")) return null;
  return rule.trim().replace(/^\|/, "").replace(/\|$/, "").split("|").map((c) => {
    const s = c.trim(), l = s.startsWith(":"), r = s.endsWith(":");
    return l && r ? "center" : r ? "right" : "";
  });
}
export function alignCell<T extends HTMLElement>(el: T, align: string | undefined): T {
  if (align) el.className = `md-${align}`;
  return el;
}
