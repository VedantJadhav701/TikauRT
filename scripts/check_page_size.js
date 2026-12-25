// Copyright 2026 Vedant Jadhav (https://vedantjadhav-ai.vercel.app)
// SPDX-License-Identifier: Apache-2.0
// Can Android load this native library on phones with 16 KB memory pages? Google Play asks for it.
//   node scripts/check_page_size.js <lib.so>...
// https://developer.android.com/guide/practices/page-sizes: LOAD segments aligned to 16 KB, and no writable data on
// the last page of RELRO: that part becomes read-only after loading, in whole pages.
const fs = require('fs');
const PAGE = 0x4000n, LOAD = 1, RELRO = 0x6474e552;
let bad = 0;
const files = process.argv.slice(2);
if (!files.length) { console.error('no files'); process.exit(2); }
for (const f of files) {
  const b = fs.readFileSync(f), errors = [];
  if (b.readUInt32BE(0) !== 0x7f454c46 || b[4] !== 2 || b[5] !== 1) { console.error(`${f}: not a 64-bit library`); bad++; continue; }
  const at = Number(b.readBigUInt64LE(32)), size = b.readUInt16LE(54), n = b.readUInt16LE(56);
  const loads = [];
  let relro = null;
  for (let i = 0; i < n; i++) {
    const p = at + i * size, type = b.readUInt32LE(p);
    const addr = b.readBigUInt64LE(p + 16), mem = b.readBigUInt64LE(p + 40), align = b.readBigUInt64LE(p + 48);
    if (type === LOAD) { loads.push([addr, addr + mem]); if (align < PAGE || align % PAGE) errors.push(`a LOAD segment is aligned to 0x${align.toString(16)}`); }
    if (type === RELRO) relro = addr + mem;
  }
  if (relro !== null && loads.some(([from, to]) => to > relro && from < (relro + PAGE - 1n) / PAGE * PAGE)) errors.push('writable data shares the last page of RELRO');
  if (!loads.length) errors.push('no LOAD segment');
  console.log(`${f}: ${errors.length ? 'BAD, ' + errors.join('; ') : '16 KB pages ok'}`);
  bad += errors.length;
}
process.exit(bad ? 1 : 0);
