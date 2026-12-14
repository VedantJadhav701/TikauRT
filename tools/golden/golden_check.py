#!/usr/bin/env python3
"""Golden check: compare the mie reference engine against Hugging Face transformers (PyTorch, FP32).

Checks, for one model:
  1. Tokenizer: token ids for a set of tricky strings must match HF exactly.
  2. Logits:   all-position logits for a prompt must match HF within --tol (max abs error).
  3. Greedy:   greedy generation must produce exactly the same token ids as HF.

Usage (from the repo root, in an env with torch + transformers):
  python3 tools/golden/golden_check.py --hf-dir <HF model dir> --gguf <F32 gguf> \
      --mie build/desktop/mie_run [--tol 1e-4] [--n-new 32]
Exit code 0 only if every check passes.
"""
import argparse
import os
import subprocess
import sys
import tempfile

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

TOKENIZER_CASES = [
    "Hello world!",
    "It's 2026, and I have 12345 apples.",
    "  leading spaces and trailing   ",
    "Tabs\tand\nnewlines\n\n\nhere",
    "don't you'll we've I'm they'd she's",
    "DON'T YOU'LL",
    "naïve café résumé — “quotes” and ‘single’",
    "日本語のテキストと中文和한국어",
    "emoji 😀👍🏽 and math ∑∫√π≈3.14159",
    "code: for (int i = 0; i < n; ++i) { x[i] += y[i]; }",
    "URL https://example.com/a?b=c&d=e#frag",
    "<|im_start|>user\nHi there<|im_end|>\n<|im_start|>assistant\n",
    "numbers 1,234,567.89 and ١٢٣ and Ⅻ",
    "",
    " ",
    "\n",
    "a" * 50,
]

GREEDY_PROMPTS = [
    "<|im_start|>user\nWhat is the capital of France?<|im_end|>\n<|im_start|>assistant\n",
    "<|im_start|>user\nWrite a haiku about mobile phones.<|im_end|>\n<|im_start|>assistant\n",
    "Once upon a time, in a small village,",
]


def run(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd)} failed:\n{r.stderr}")
    return r.stdout


def escape(s):
    return s.replace("\\", "\\\\").replace("\n", "\\n").replace("\t", "\\t")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf-dir", required=True)
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--mie", required=True)
    ap.add_argument("--tol", type=float, default=1e-4)
    ap.add_argument("--n-new", type=int, default=32)
    ap.add_argument("--tokenizer-only", action="store_true", help="only run the tokenizer check")
    args = ap.parse_args()

    torch.manual_seed(0)
    tok = AutoTokenizer.from_pretrained(args.hf_dir)
    ok = True

    # 1. Tokenizer
    print("== tokenizer")
    tok_fail = 0
    for s in TOKENIZER_CASES:
        want = tok.encode(s, add_special_tokens=False)
        # mie_run tokenize unescapes \n and \t; escape backslashes first so the text round-trips.
        got = [int(x) for x in run([args.mie, "tokenize", args.gguf, escape(s)]).split()]
        if s and got and tok.bos_token_id is not None and got[0] == tok.bos_token_id and (not want or want[0] != got[0]):
            got = got[1:]  # mie adds BOS when the GGUF says so; HF encode(add_special_tokens=False) does not
        if got != want:
            tok_fail += 1
            print(f"  MISMATCH {s!r}\n    hf : {want}\n    mie: {got}")
    print(f"  {len(TOKENIZER_CASES) - tok_fail}/{len(TOKENIZER_CASES)} strings match")
    ok &= tok_fail == 0
    if args.tokenizer_only:
        print("== RESULT:", "PASS" if ok else "FAIL")
        sys.exit(0 if ok else 1)

    model = AutoModelForCausalLM.from_pretrained(args.hf_dir, torch_dtype=torch.float32)
    model.eval()

    # 2. Logits (all positions)
    print("== logits")
    ids = tok.encode(GREEDY_PROMPTS[0], add_special_tokens=False)
    with torch.no_grad():
        ref = model(torch.tensor([ids])).logits[0].float().numpy()
    with tempfile.TemporaryDirectory() as td:
        out = os.path.join(td, "logits.f32")
        run([args.mie, "logits", args.gguf, out] + [str(i) for i in ids])
        got = np.fromfile(out, dtype=np.float32).reshape(len(ids), -1)
    if got.shape != ref.shape:
        print(f"  shape mismatch: hf {ref.shape} mie {got.shape}")
        ok = False
    else:
        err = np.abs(got - ref)
        rel = err.max() / max(np.abs(ref).max(), 1e-9)
        same_top = (got.argmax(-1) == ref.argmax(-1)).mean()
        print(f"  {len(ids)} tokens x {ref.shape[1]} vocab: max abs err {err.max():.3e}, mean {err.mean():.3e}, "
              f"max rel {rel:.3e}, top-1 agreement {same_top * 100:.1f}%")
        ok &= bool(err.max() <= args.tol)
        if err.max() > args.tol:
            print(f"  FAIL: max abs err above tolerance {args.tol}")

    # 3. Greedy generation
    print("== greedy")
    for p in GREEDY_PROMPTS:
        ids = tok.encode(p, add_special_tokens=False)
        with torch.no_grad():
            gen = model.generate(torch.tensor([ids]), max_new_tokens=args.n_new, do_sample=False,
                                 eos_token_id=tok.eos_token_id, pad_token_id=tok.eos_token_id)
        want = gen[0, len(ids):].tolist()
        lines = run([args.mie, "generate", args.gguf, escape(p), str(args.n_new)]).splitlines()
        got = [int(x) for x in next(l for l in lines if l.startswith("out_ids:")).split()[1:]]
        match = got == want
        ok &= match
        print(f"  {'OK  ' if match else 'FAIL'} {p[:50]!r}: {len(got)} tokens")
        if not match:
            print(f"    hf : {want}\n    mie: {got}")
        else:
            print(f"    text: {tok.decode(want)!r}")

    print("== RESULT:", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
