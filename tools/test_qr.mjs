// The QR codes of Settings > Use on your phone (serve/web/qr.js): byte mode, ECC M, versions 1-10.  The vectors are the
// matrices Kazuhiko Arase's qrcode-generator makes for the same text, version and mask (every version and mask was
// compared when qr.js was written, and each code decoded with zxing-cpp); here their SHA-256, so a change shows.
//   node tools/test_qr.mjs
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {pathToFileURL, fileURLToPath} from 'node:url';
const root=process.argv[2] || fileURLToPath(new URL('..',import.meta.url));
const {qrMatrix,qrSvg}=await import(pathToFileURL(root+'/serve/web/qr.js'));
const sha=(m)=>createHash('sha256').update(m.map((r)=>r.join('')).join('\n')).digest('hex').slice(0,16);

for (const [text,mask,version,hash] of [
  ['a',0,1,'ad65f877bf9411d1'],
  ['http://192.168.1.20:8130/',3,2,'ea00fb4464caa35e'],
  ['https://desktop-7k2.tail1a2b3c.ts.net/',5,3,'7ff2756f0cb2e0a8'],
  ['x'.repeat(150),6,8,'75fb25cabde9039f'],          // (version 7+: the version information blocks)
  ['y'.repeat(213),2,10,'d13a7d639a3b078a'],         // (version 10: a 16-bit count, two block groups)
]) {
  const r=qrMatrix(text,{mask});
  assert.equal(r.version,version,text.slice(0,20));
  assert.equal(r.m.length,version*4+17);
  assert.equal(sha(r.m),hash,`${text.slice(0,20)} mask ${mask}`);
}
// the smallest version that holds the bytes (ECC M: 14, 26, ..., 213), UTF-8 counted as bytes
assert.equal(qrMatrix('z'.repeat(14)).version,1);
assert.equal(qrMatrix('z'.repeat(15)).version,2);
assert.equal(qrMatrix('é'.repeat(7)).version,1);
assert.equal(qrMatrix('é'.repeat(8)).version,2);
assert.throws(()=>qrMatrix('z'.repeat(214)));
// the mask picked is one of the eight, and the SVG has the quiet zone and a white ground
const auto=qrMatrix('http://192.168.1.20:8130/');
assert.ok(auto.mask>=0 && auto.mask<8);
const svg=qrSvg('http://192.168.1.20:8130/','At home');
assert.match(svg,/viewBox="0 0 33 33"/);
assert.match(svg,/fill="#fff"/);
assert.match(svg,/aria-label="At home"/);
console.log('qr: ok');
