// Copyright 2026 Vedant Jadhav (https://vedantjadhav-ai.vercel.app)
// SPDX-License-Identifier: Apache-2.0
// Scores the output of tikau_ask: node scripts/phone/question_score.js <questions> [-v] <answers.tsv>...
// "Right" for a question that the text answers: the pattern of the question is in the answer. For one that it does not answer: the
// answer says so. Marked: what Turn.unsure tells the app (the question's words, or a number of the question or answer, are missing).
const fs = require('fs');
const args = process.argv.slice(2), verbose = args.includes('-v'), [questions, ...files] = args.filter(a => a !== '-v');
if (!files.length) { console.error('usage: node scripts/phone/question_score.js <questions> [-v] <answers.tsv>...'); process.exit(2); }

const passages = {}, doubtful = {};
for (const block of fs.readFileSync(questions, 'utf8').split('%%\n').filter(Boolean)) {
  const end = block.indexOf('\n');
  const [set, , question] = block.slice(0, end).split('\t');
  passages[question] = block.slice(end + 1);
  doubtful[question] = set.endsWith('?');
}
const VERBS = '(mention|specif|state|say|provid|includ|give|contain|list|indicat|tell|explicitly|answer)';
const DENIES = new RegExp(`\\b(not ${VERBS}|not (clear|known|available)|\\w*n't ${VERBS}|no (information|mention|details?|specific|answer)|unknown|unclear|` +
  `cannot be (determined|answered)|does not .{0,20}${VERBS}|not .{0,12}(mentioned|specified|stated|provided))`, 'i');
const numbers = s => (s.replace(/^\s*\d+[.)]\s/gm, '').match(/\d+(?:[.,]\d+)*/g) || []).map(n => n.replace(/[.,]/g, ''));

for (const file of files) {
  const n = { yes: 0, no: 0, right: 0, denied: 0, wrong: 0, madeUp: 0, wrongMarked: 0, madeUpMarked: 0, rightMarked: 0 };
  for (const line of fs.readFileSync(file, 'utf8').split('\n').filter(Boolean)) {
    const [, has, question, pattern, answer] = line.replace(/’/g, "'").split('\t');
    const known = new Set(numbers(passages[question] + ' ' + question));
    const marked = doubtful[question] || numbers(answer).some(x => !known.has(x));
    const denies = DENIES.test(answer), right = has === 'yes' && !denies && new RegExp(pattern, 'i').test(answer);
    n[has]++;
    const kind = has === 'no' ? (denies ? 'saysSo' : 'madeUp') : right ? 'right' : denies ? 'denied' : 'wrong';
    if (kind === 'right') { n.right++; n.rightMarked += marked; }
    else if (kind === 'madeUp') { n.madeUp++; n.madeUpMarked += marked; }
    else if (kind !== 'saysSo') { n[kind]++; n.wrongMarked += marked; }
    if (verbose && kind !== 'right') console.log(`  ${kind}${marked ? ' (marked)' : ''}: ${question} => ${answer}`);
  }
  console.log(`${file.split(/[\\/]/).pop()}: in the text: right ${n.right}/${n.yes}, wrong ${n.wrong}, denied ${n.denied}; ` +
    `not in the text: made up ${n.madeUp}/${n.no}; marked: right ${n.rightMarked}, wrong ${n.wrongMarked}/${n.wrong + n.denied}, made up ${n.madeUpMarked}/${n.madeUp}`);
}
