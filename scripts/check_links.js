// Copyright 2026 Vedant Jadhav (https://vedantjadhav-ai.vercel.app)
// SPDX-License-Identifier: Apache-2.0
// Do the links between the pages of this repository lead somewhere? File and heading.   node scripts/check_links.js
const fs = require('fs'), path = require('path'), { execSync } = require('child_process');
process.chdir(path.join(__dirname, '..'));
const slug = h => h.toLowerCase().replace(/[`*]/g, '').replace(/[^\p{L}\p{N} _-]/gu, '').trim().replace(/ /g, '-');
let links = 0, bad = 0;
for (const page of execSync('git ls-files -co --exclude-standard "*.md"').toString().trim().split('\n').filter(f => fs.existsSync(f))) {
  const text = fs.readFileSync(page, 'utf8').replace(/```[\s\S]*?```/g, '');
  for (const m of text.matchAll(/(?:\]\(|(?:src|href)=")(?!https?:|mailto:)([^)"\s]+)/g)) {
    links++;
    const [file, heading] = m[1].split('#');
    const to = file ? path.join(path.dirname(page), file) : page;
    let ok = fs.existsSync(to);
    if (ok && heading && to.endsWith('.md'))
      ok = fs.readFileSync(to, 'utf8').split('\n').some(l => /^#+ /.test(l) && slug(l.replace(/^#+ /, '')) === heading);
    if (!ok) { bad++; console.log(`${page}: ${m[1]}`); }
  }
}
console.log(`${links} links, ${bad} broken`);
process.exit(bad ? 1 : 0);
