#!/usr/bin/env python3
"""Golden check: compare the mie reference engine against Hugging Face transformers (PyTorch, FP32).

Checks, for one model:
  1. Tokenizer: token ids for a set of tricky strings must match HF exactly.
  2. Logits:   all-position logits for a prompt must match HF within --tol (max abs error).
  3. Greedy:   greedy generation must produce exactly the same token ids as HF.

With --weights-from-gguf, the HF model is built from config.json and filled with the GGUF's own
dequantized weights (llama.cpp's Q/K row permutation undone). This isolates the forward-pass math:
both sides then compute with identical weights, so even a quantized GGUF must match within --tol.

Usage (from the repo root, in an env with torch + transformers):
  python3 tools/golden/golden_check.py --hf-dir <HF model dir> --gguf <F32 gguf> \
      --mie build/desktop/mie_run [--tol 1e-4] [--n-new 32] [--weights-from-gguf] [--ref-fp64]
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


def unpermute(w, n_head):
    """Undo llama.cpp convert_hf_to_gguf's Q/K row permutation (llama architecture only)."""
    return w.reshape(n_head, w.shape[0] // n_head // 2, 2, *w.shape[1:]).swapaxes(1, 2).reshape(w.shape)


def model_from_gguf(hf_dir, gguf_path):
    from gguf import GGUFReader
    from gguf.quants import dequantize
    from transformers import AutoConfig

    cfg = AutoConfig.from_pretrained(hf_dir)
    model = AutoModelForCausalLM.from_config(cfg, torch_dtype=torch.float32)
    reader = GGUFReader(gguf_path)
    arch = bytes(reader.fields["general.architecture"].parts[-1]).decode()
    w = {t.name: dequantize(t.data, t.tensor_type).astype(np.float32).reshape(t.shape[::-1].tolist())
         for t in reader.tensors}
    nh, nkv = cfg.num_attention_heads, cfg.num_key_value_heads
    sd = {"model.embed_tokens.weight": w["token_embd.weight"], "model.norm.weight": w["output_norm.weight"]}
    if "output.weight" in w:
        sd["lm_head.weight"] = w["output.weight"]
    for i in range(cfg.num_hidden_layers):
        g, h = f"blk.{i}.", f"model.layers.{i}."
        q, k = w[g + "attn_q.weight"], w[g + "attn_k.weight"]
        if arch == "llama":
            q, k = unpermute(q, nh), unpermute(k, nkv)
        sd.update({
            h + "input_layernorm.weight": w[g + "attn_norm.weight"],
            h + "self_attn.q_proj.weight": q,
            h + "self_attn.k_proj.weight": k,
            h + "self_attn.v_proj.weight": w[g + "attn_v.weight"],
            h + "self_attn.o_proj.weight": w[g + "attn_output.weight"],
            h + "post_attention_layernorm.weight": w[g + "ffn_norm.weight"],
            h + "mlp.gate_proj.weight": w[g + "ffn_gate.weight"],
            h + "mlp.up_proj.weight": w[g + "ffn_up.weight"],
            h + "mlp.down_proj.weight": w[g + "ffn_down.weight"],
        })
        for b in ("q", "k", "v"):
            if g + f"attn_{b}.bias" in w:
                sd[h + f"self_attn.{b}_proj.bias"] = w[g + f"attn_{b}.bias"]
    sd = {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in sd.items()}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    missing = [m for m in missing if m != "lm_head.weight" or not cfg.tie_word_embeddings]
    if missing or unexpected:
        raise RuntimeError(f"weight mapping incomplete: missing={missing} unexpected={unexpected}")
    if cfg.tie_word_embeddings:
        model.tie_weights()
    print(f"  HF model built from {gguf_path} ({len(sd)} tensors, arch {arch})")
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf-dir", required=True)
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--mie", required=True)
    ap.add_argument("--tol", type=float, default=1e-4)
    ap.add_argument("--n-new", type=int, default=32)
    ap.add_argument("--tokenizer-only", action="store_true", help="only run the tokenizer check")
    ap.add_argument("--weights-from-gguf", action="store_true",
                    help="build the HF model from config.json and load the GGUF's dequantized weights")
    ap.add_argument("--ref-fp64", action="store_true",
                    help="run the HF reference in float64. Use for models with large logits (e.g. Qwen2), where "
                         "HF's own FP32 rounding error exceeds --tol; mie accumulates in double and should be "
                         "measured against the exact result, not against another FP32 approximation")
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

    if args.weights_from_gguf:
        model = model_from_gguf(args.hf_dir, args.gguf)
    else:
        model = AutoModelForCausalLM.from_pretrained(args.hf_dir, torch_dtype=torch.float32)
    model.eval()
    if args.ref_fp64:
        model = model.double()

    # 2. Logits (all positions)
    print("== logits")
    ids = tok.encode(GREEDY_PROMPTS[0], add_special_tokens=False)
    with torch.no_grad():
        ref = model(torch.tensor([ids])).logits[0].float().numpy()
    with tempfile.TemporaryDirectory() as td:
        out = os.path.join(td, "logits.f32")
        run([args.mie, "--ref", "logits", args.gguf, out] + [str(i) for i in ids])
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
        lines = run([args.mie, "--ref", "generate", args.gguf, escape(p), str(args.n_new)]).splitlines()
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
