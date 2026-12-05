// serve/web/qr.js - a QR code for an address, made in the page (Settings > Use on your phone): no network, no library.
// Byte mode, error correction M (a code still reads with ~15% of it smudged or under a glare), versions 1-10 (up to 213
// bytes: any address Mantissa shows), the mask with the lowest penalty (ISO/IEC 18004 §7.8.3).  The same modules as
// Kazuhiko Arase's qrcode-generator for every version and mask, each code decoded with zxing-cpp (tools/test_qr.mjs).

// per version (1-10, ECC M): EC codewords per block, then [blocks, data codewords] for each of the two groups
const BLOCKS = [null, [10, [1, 16]], [16, [1, 28]], [26, [1, 44]], [18, [2, 32]], [24, [2, 43]], [16, [4, 27]],
  [18, [4, 31]], [22, [2, 38], [2, 39]], [22, [3, 36], [2, 37]], [26, [4, 43], [1, 44]]];
const ALIGN = [null, [], [6, 18], [6, 22], [6, 26], [6, 30], [6, 34], [6, 22, 38], [6, 24, 42], [6, 26, 46], [6, 28, 50]];
const dataCodewords = (v) => BLOCKS[v].slice(1).reduce((n, [b, d]) => n + b * d, 0);

// GF(256) over x^8+x^4+x^3+x^2+1, and Reed-Solomon remainders
const EXP = new Uint8Array(512), LOG = new Uint8Array(256);
for (let i = 0, x = 1; i < 255; i++, x = (x << 1) ^ (x & 0x80 ? 0x11d : 0)) { EXP[i] = x; LOG[x] = i; }
for (let i = 255; i < 512; i++) EXP[i] = EXP[i - 255];
const mul = (a, b) => (a && b ? EXP[LOG[a] + LOG[b]] : 0);
function rsGenerator(n) {
  let g = [1];
  for (let i = 0; i < n; i++) {
    const next = new Array(g.length + 1).fill(0);
    g.forEach((c, j) => { next[j] ^= c; next[j + 1] ^= mul(c, EXP[i]); });
    g = next;
  }
  return g;
}
function rsRemainder(data, n) {
  const g = rsGenerator(n), r = new Array(n).fill(0);
  for (const d of data) {
    const f = d ^ r.shift();
    r.push(0);
    for (let i = 0; i < n; i++) r[i] ^= mul(g[i + 1], f);
  }
  return r;
}

// the message as codewords: mode, count, bytes, terminator, padding; then split in blocks, each with its EC, interleaved
function codewords(bytes, v) {
  const bits = [], put = (x, n) => { for (let i = n - 1; i >= 0; i--) bits.push((x >>> i) & 1); };
  put(4, 4); put(bytes.length, v < 10 ? 8 : 16); bytes.forEach((b) => put(b, 8));
  const cap = dataCodewords(v) * 8;
  put(0, Math.min(4, cap - bits.length));
  while (bits.length % 8) bits.push(0);
  const data = [];
  for (let i = 0; i < bits.length; i += 8) data.push(bits.slice(i, i + 8).reduce((a, b) => (a << 1) | b, 0));
  for (let p = 0; data.length < cap / 8; p ^= 1) data.push(p ? 0x11 : 0xec);
  const [ec, ...groups] = BLOCKS[v], blocks = [];
  let at = 0;
  for (const [n, len] of groups) for (let i = 0; i < n; i++) { blocks.push(data.slice(at, at + len)); at += len; }
  const out = [], longest = Math.max(...blocks.map((b) => b.length));
  for (let i = 0; i < longest; i++) for (const b of blocks) if (i < b.length) out.push(b[i]);
  const ecs = blocks.map((b) => rsRemainder(b, ec));
  for (let i = 0; i < ec; i++) for (const e of ecs) out.push(e[i]);
  return out;
}

// the fixed patterns; `fixed` marks what the data must go around
function base(v) {
  const n = v * 4 + 17, m = Array.from({length: n}, () => new Array(n).fill(0)), fixed = m.map((r) => r.map(() => false));
  const set = (x, y, dark) => { m[y][x] = dark ? 1 : 0; fixed[y][x] = true; };
  for (const [cx, cy] of [[3, 3], [n - 4, 3], [3, n - 4]]) {
    for (let dy = -4; dy <= 4; dy++) for (let dx = -4; dx <= 4; dx++) {
      const x = cx + dx, y = cy + dy, d = Math.max(Math.abs(dx), Math.abs(dy));
      if (x >= 0 && x < n && y >= 0 && y < n) set(x, y, d !== 2 && d !== 4);
    }
  }
  for (let i = 8; i < n - 8; i++) { set(6, i, i % 2 === 0); set(i, 6, i % 2 === 0); }
  const al = ALIGN[v], last = al[al.length - 1];
  for (const ay of al) for (const ax of al) {
    if ((ax === 6 && (ay === 6 || ay === last)) || (ax === last && ay === 6)) continue;   // (the corners with a finder)
    for (let dy = -2; dy <= 2; dy++) for (let dx = -2; dx <= 2; dx++) set(ax + dx, ay + dy, Math.max(Math.abs(dx), Math.abs(dy)) !== 1);
  }
  formatBits(m, fixed, 0, true);
  if (v >= 7) {
    let r = v;
    for (let i = 0; i < 12; i++) r = (r << 1) ^ ((r >>> 11) & 1 ? 0x1f25 : 0);
    const bits = (v << 12) | r;
    for (let i = 0; i < 18; i++) {
      const dark = (bits >>> i) & 1, a = n - 11 + (i % 3), b = Math.floor(i / 3);
      set(a, b, dark); set(b, a, dark);
    }
  }
  set(8, n - 8, 1);                                  // the dark module
  return {n, m, fixed};
}

// the format information (ECC M = 00, the mask), twice: beside the top-left finder and split along the other two
function formatBits(m, fixed, mask, reserve = false) {
  const n = m.length, data = mask;                   // (M's two bits are 00)
  let r = data;
  for (let i = 0; i < 10; i++) r = (r << 1) ^ ((r >>> 9) & 1 ? 0x537 : 0);
  const bits = ((data << 10) | r) ^ 0x5412;
  const put = (x, y, i) => { m[y][x] = (bits >>> i) & 1; if (reserve) fixed[y][x] = true; };
  for (let i = 0; i <= 5; i++) put(8, i, i);
  put(8, 7, 6); put(8, 8, 7); put(7, 8, 8);
  for (let i = 9; i < 15; i++) put(14 - i, 8, i);
  for (let i = 0; i < 8; i++) put(n - 1 - i, 8, i);
  for (let i = 8; i < 15; i++) put(8, n - 15 + i, i);
}

const MASKS = [(x, y) => (x + y) % 2 === 0, (x, y) => y % 2 === 0, (x) => x % 3 === 0, (x, y) => (x + y) % 3 === 0,
  (x, y) => (Math.floor(y / 2) + Math.floor(x / 3)) % 2 === 0, (x, y) => ((x * y) % 2) + ((x * y) % 3) === 0,
  (x, y) => (((x * y) % 2) + ((x * y) % 3)) % 2 === 0, (x, y) => (((x + y) % 2) + ((x * y) % 3)) % 2 === 0];

// the codewords' bits in the zigzag: two columns at a time from the bottom right, up then down, around the patterns
function place(b, words) {
  const {n, m, fixed} = b;
  let i = 0;
  const total = words.length * 8;
  for (let right = n - 1; right >= 1; right -= 2) {
    if (right === 6) right = 5;
    for (let k = 0; k < n; k++) {
      const up = ((right + 1) & 2) === 0, y = up ? n - 1 - k : k;
      for (let j = 0; j < 2; j++) {
        const x = right - j;
        if (fixed[y][x]) continue;
        m[y][x] = i < total ? (words[i >>> 3] >>> (7 - (i & 7))) & 1 : 0;
        i++;
      }
    }
  }
}

function penalty(m) {
  const n = m.length;
  let p = 0, dark = 0;
  const line = (get) => {
    let s = 0;
    for (let a = 0; a < n; a++) {
      let run = 1;
      for (let b = 1; b <= n; b++) {
        if (b < n && get(a, b) === get(a, b - 1)) run++;
        else { if (run >= 5) s += run - 2; run = 1; }
      }
      for (let b = 0; b + 11 <= n; b++) {             // 1:1:3:1:1 with four light modules on one side
        const w = Array.from({length: 11}, (_, k) => get(a, b + k)).join("");
        if (w === "10111010000" || w === "00001011101") s += 40;
      }
    }
    return s;
  };
  p += line((a, b) => m[a][b]) + line((a, b) => m[b][a]);
  for (let y = 0; y < n - 1; y++) for (let x = 0; x < n - 1; x++) {
    const c = m[y][x];
    if (c === m[y][x + 1] && c === m[y + 1][x] && c === m[y + 1][x + 1]) p += 3;
  }
  for (const r of m) for (const c of r) dark += c;
  p += Math.floor(Math.abs(dark * 20 - n * n * 10) / (n * n)) * 10;
  return p;
}

// the code's modules (1 = dark), without the quiet zone; `mask` forces one (tests), else the best one
export function qrMatrix(text, {mask = null, version = null} = {}) {
  const bytes = Array.from(new TextEncoder().encode(text));
  let v = version || 1;
  while (v <= 10 && 4 + (v < 10 ? 8 : 16) + bytes.length * 8 > dataCodewords(v) * 8) v++;
  if (v > 10) throw new Error("too long for a QR code here");
  const words = codewords(bytes, v);
  let best = null;
  for (const k of mask == null ? [0, 1, 2, 3, 4, 5, 6, 7] : [mask]) {
    const b = base(v);
    place(b, words);
    for (let y = 0; y < b.n; y++) for (let x = 0; x < b.n; x++) if (!b.fixed[y][x] && MASKS[k](x, y)) b.m[y][x] ^= 1;
    formatBits(b.m, b.fixed, k);
    const score = penalty(b.m);
    if (!best || score < best.score) best = {score, m: b.m, mask: k, version: v};
  }
  return best;
}

// an SVG: dark modules as one path on white, a quiet zone of 4 modules (scanners need the light edge, in either theme)
export function qrSvg(text, label = "") {
  const {m} = qrMatrix(text), n = m.length, q = 4, size = n + 2 * q;
  let d = "";
  m.forEach((r, y) => r.forEach((c, x) => { if (c) d += `M${x + q} ${y + q}h1v1h-1z`; }));
  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${size} ${size}" shape-rendering="crispEdges" role="img"` +
    ` aria-label="${label.replace(/[&<>"]/g, "")}"><rect width="${size}" height="${size}" fill="#fff"/><path d="${d}" fill="#000"/></svg>`;
}
