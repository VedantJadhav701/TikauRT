// Copyright 2026 Vedant Jadhav (https://vedantjadhav-ai.vercel.app)
// SPDX-License-Identifier: Apache-2.0
// Evaluates scripts/bench/prompt_energy.sh:  node scripts/bench/prompt_energy.js <energy.csv> <energy.txt> [tokens per block = 8192]
const fs = require('fs'), [csv, txt, tokens = 8192] = process.argv.slice(2);
const rows = fs.readFileSync(csv, 'utf8').trim().split('\n').map(l => l.split(',').map(Number)).filter(r => r.length === 5 && r.every(Number.isFinite));
const mean = a => a.reduce((x, y) => x + y, 0) / a.length;
const blocks = [];
let begin;
for (const e of fs.readFileSync(txt, 'utf8').trim().split('\n').map(l => l.trim().split(' '))) {
  if (e[1] === 'begin') begin = +e[0];
  if (e[1] !== 'end') continue;
  const r = rows.filter(x => x[0] >= begin && x[0] <= +e[0]), s = +e[0] - begin;
  blocks.push({ kind: e[2], s, w: mean(r.map(x => -x[1] * x[2] / 1e12)) });  // current is negative while discharging
}
const rest = mean(blocks.filter(b => b.kind === 'rest').map(b => b.w));
console.log(`at rest ${rest.toFixed(2)} W`);
for (const b of blocks) if (b.kind !== 'rest')
  console.log(`${b.kind} helpers: ${b.s} s, ${b.w.toFixed(2)} W, ${(b.w * b.s).toFixed(0)} J, above rest ${((b.w - rest) * b.s).toFixed(0)} J`);
for (const k of new Set(blocks.map(b => b.kind))) if (k !== 'rest') {
  const x = blocks.filter(b => b.kind === k);
  console.log(`${k} helpers, per 1,000 tokens: ${(mean(x.map(b => b.w * b.s)) / tokens * 1000).toFixed(1)} J, above rest ${(mean(x.map(b => (b.w - rest) * b.s)) / tokens * 1000).toFixed(1)} J`);
}
