// Copyright 2026 Vedant Jadhav (https://vedantjadhav-ai.vercel.app)
// SPDX-License-Identifier: Apache-2.0
// A file server for scripts/phone/download_test.sh that misbehaves on request. Prints one line per request: path, first byte asked for, bytes sent.
//   node download_server.js <file> <port>      GET /ok/x.gguf      resumable, about 40 MB/s
//                                              GET /slow/x.gguf    resumable, about 8 MB/s
//                                              GET /drop/x.gguf    the connection ends after 25 MB
//                                              GET /whole/x.gguf   ignores Range
//                                              GET /bad/x.gguf     one byte is wrong
//                                              GET /busy/x.gguf    503 every other time
const http = require('http'), fs = require('fs');
const [file, port] = process.argv.slice(2);
const size = fs.statSync(file).size;
let n = 0;
http.createServer((q, r) => {
  const how = q.url.split('/')[1];
  const from = how === 'whole' ? 0 : +((q.headers.range || '').match(/^bytes=(\d+)-$/) || [0, 0])[1];
  const end = code => { console.log(how, from, code); r.writeHead(code, code === 416 ? { 'Content-Range': `bytes */${size}` } : {}); r.end(); };
  if (!['ok', 'slow', 'drop', 'whole', 'bad', 'busy'].includes(how)) return end(404);
  if (how === 'busy' && n++ % 2 === 0) return end(503);
  if (from >= size) return end(416);
  const h = { 'Content-Length': size - from };
  if (from) h['Content-Range'] = `bytes ${from}-${size - 1}/${size}`;
  r.writeHead(from ? 206 : 200, h);
  let sent = 0;
  const f = fs.createReadStream(file, { start: from, highWaterMark: 1 << 20 });
  f.on('data', b => {
    if (how === 'bad' && from + sent <= 5e7 && from + sent + b.length > 5e7) b[5e7 - from - sent] ^= 1;
    sent += b.length;
    f.pause();
    const next = () => setTimeout(() => f.resume(), how === 'slow' ? 120 : 20);
    if (how === 'drop' && sent >= 25e6) return r.write(b, () => r.destroy());
    r.write(b) ? next() : r.once('drain', next);
  });
  f.on('end', () => r.end());
  r.on('close', () => { f.destroy(); console.log(how, from, sent); });
}).listen(+port, '127.0.0.1');
