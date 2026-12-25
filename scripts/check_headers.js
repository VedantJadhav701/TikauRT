// Copyright 2026 Vedant Jadhav (https://vedantjadhav-ai.vercel.app)
// SPDX-License-Identifier: Apache-2.0
// Does every code file say whose it is and under which licence?   node scripts/check_headers.js [--add]
// A new file by somebody else carries their name. Not in the list: the example app (its files are replaced by the reader's own), and files made by others or by a tool.
const fs = require('fs'), { execSync } = require('child_process');
const LINES = ['Copyright 2026 Vedant Jadhav (https://vedantjadhav-ai.vercel.app)', 'SPDX-License-Identifier: Apache-2.0'];
const SHARED = 'Parts follow the work of others: see THIRD_PARTY_NOTICES.md';
const shared = /engine\/src\/(gguf|kernels_ref|kernels_fast|kernels_neon|pack)\.cpp$/;
const files = execSync('git ls-files --cached --others --exclude-standard', { encoding: 'utf8' }).split('\n')
  .filter(f => /\.(cpp|h|kt|kts|java|js|sh|py)$|CMakeLists\.txt$/.test(f) && !/^(examples|external)\//.test(f));
let missing = 0;
for (const f of files) {
  const text = fs.readFileSync(f, 'utf8'), mark = /\.(sh|py|txt)$/.test(f) ? '# ' : '// ';
  const want = (shared.test(f) ? [...LINES, SHARED] : LINES).map(l => mark + l);
  const top = text.split(/\r?\n/).slice(0, 5);
  if (top.some(l => /^\W+Copyright \d{4} \S/.test(l)) && want.slice(1).every(l => top.includes(l))) continue;
  missing++;
  if (process.argv[2] !== '--add') { console.log(`no copyright lines: ${f}`); continue; }
  const end = text.includes('\r\n') ? '\r\n' : '\n', first = text.startsWith('#!') ? text.indexOf('\n') + 1 : 0;
  fs.writeFileSync(f, text.slice(0, first) + want.join(end) + end + text.slice(first));
}
console.log(`${files.length} code files, ${missing} ${process.argv[2] === '--add' ? 'changed' : 'without copyright lines'}`);
if (missing && process.argv[2] !== '--add') process.exit(1);
