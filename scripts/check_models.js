// Copyright 2026 Vedant Jadhav (https://vedantjadhav-ai.vercel.app)
// SPDX-License-Identifier: Apache-2.0
// Are the models of Models.kt still at their addresses, with the size and checksum written there? Asks Hugging Face; downloads no model.
//   node scripts/check_models.js
const fs = require("fs"), path = require("path");
const file = path.join(__dirname, "../android/tikau/src/main/kotlin/dev/tikaurt/Models.kt");
const calls = [...fs.readFileSync(file, "utf8").matchAll(/^        (qwen|smol|llama|gemma)\("([^"]+)", "[^"]+", ([\d_]+), "([^"]+)",(?: "([^"]+)",)?\s*"([0-9a-f]{40})", "([0-9a-f]{64})"\)/gm)];

(async () => {
  let bad = calls.length === 0;
  await Promise.all(calls.map(async ([, , name, bytes, repo, quant, commit, sha]) => {
    const url = `https://huggingface.co/bartowski/${repo}-GGUF/resolve/${commit}/${repo}-${quant || "Q4_K_M"}.gguf`;
    let r;
    for (let left = 4; !r; left--) try { r = await fetch(url, { method: "HEAD", redirect: "manual" }); } catch (e) { if (!left) throw e; }
    const size = +r.headers.get("x-linked-size"), etag = (r.headers.get("x-linked-etag") || "").replace(/"/g, "");
    const ok = r.status < 400 && size === +bytes.replace(/_/g, "") && etag === sha;
    bad ||= !ok;
    console.log(ok ? "ok  " : "BAD ", name, ok ? "" : `status ${r.status}, ${size} bytes, ${etag}`);
  }));
  console.log(`${calls.length} models`);
  process.exitCode = bad ? 1 : 0;
})();
