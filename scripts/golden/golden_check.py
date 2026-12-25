#!/usr/bin/env python3
# Copyright 2026 Vedant Jadhav (https://vedantjadhav-ai.vercel.app)
# SPDX-License-Identifier: Apache-2.0
"""Golden check: compare the tikau reference engine against Hugging Face transformers (PyTorch, FP32).

Checks, for one model:
  1. Tokenizer: token ids for a set of tricky strings must match HF exactly.
  2. Logits:   all-position logits for a prompt must match HF within --tol (max abs error).
  3. Greedy:   greedy generation must produce exactly the same token ids as HF.

With --weights-from-gguf, the HF model is built from config.json and filled with the GGUF's own
dequantized weights (llama.cpp's Q/K row permutation undone). This isolates the forward-pass math:
both sides then compute with identical weights, so even a quantized GGUF must match within --tol.
Supported: Llama / Llama 3, Qwen2, Gemma 3 (GGUF norm weights carry Gemma's +1; it is removed for HF).

With --layers N (and optionally --swa W), both engines run a copy of the GGUF cut to its first N blocks
(and with sliding window W): for models whose FP32 HF copy does not fit in memory. Every operation of the
forward pass is still compared, and a small W makes the short golden prompts cross Gemma 3's window.

Usage (from the repo root, in an env with torch + transformers):
  python3 scripts/golden/golden_check.py --hf-dir <HF model dir> --gguf <F32 gguf> \
      --tikau build/desktop/tikau_run [--tol 1e-4] [--n-new 32] [--weights-from-gguf] [--ref-fp64] \
      [--layers N [--swa W]]
Exit code 0 only if every check passes.
"""
import argparse
import json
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
    "<|start_header_id|>user<|end_header_id|>\n\nHi<|eot_id|>",
    "<start_of_turn>user\nHi<end_of_turn>\n<start_of_turn>model\n",
    "x\n\n\n\n\t\t  y    z\r\n",
    "numbers 1,234,567.89 and ١٢٣ and Ⅻ",
    "",
    " ",
    "\n",
    "a" * 50,
]

CHAT_FORMATS = {  # marker token in the vocabulary -> one user turn, ready for the assistant's reply
    "<|im_start|>": "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n",
    "<|start_header_id|>": "<|start_header_id|>user<|end_header_id|>\n\n{}<|eot_id|>"
                           "<|start_header_id|>assistant<|end_header_id|>\n\n",
    "<start_of_turn>": "<start_of_turn>user\n{}<end_of_turn>\n<start_of_turn>model\n",
}
EOG_TOKENS = ["<|im_end|>", "<|endoftext|>", "<|eot_id|>", "<|eom_id|>", "<end_of_turn>"]


def greedy_prompts(tok):
    vocab = tok.get_vocab()
    fmt = next((f for m, f in CHAT_FORMATS.items() if m in vocab), "{}")
    return [fmt.format("What is the capital of France?"), fmt.format("Write a haiku about mobile phones."),
            "Once upon a time, in a small village,"]


def eog_ids(tok, model):
    ids = {tok.eos_token_id}
    e = model.generation_config.eos_token_id
    ids |= set(e if isinstance(e, list) else [e])
    vocab = tok.get_vocab()
    ids |= {vocab[t] for t in EOG_TOKENS if t in vocab}
    return sorted(i for i in ids if i is not None)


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


def hf_config(hf_dir, n_layers=0, swa=0):
    """config.json, optionally cut to the first n_layers and with sliding window swa (see truncate_gguf)."""
    from transformers import AutoConfig

    with open(os.path.join(hf_dir, "config.json")) as f:
        d = json.load(f)
    if n_layers:
        d["num_hidden_layers"] = n_layers
        d.pop("layer_types", None)  # re-derived from the layer count (Gemma 3: sliding_window_pattern)
    if swa:
        d["sliding_window"] = swa
    return AutoConfig.for_model(d.pop("model_type"), **d)


def truncate_gguf(src, dst, n_layers, swa):
    """Copy a GGUF keeping only blocks [0, n_layers), and optionally a smaller attention.sliding_window.

    Both engines then run the same smaller model: every operation of the full forward pass is still exercised,
    in a fraction of the memory, and a short prompt already crosses the sliding window."""
    import gguf

    r = gguf.GGUFReader(src)
    arch = bytes(r.fields["general.architecture"].parts[-1]).decode()
    w = gguf.GGUFWriter(dst, arch, endianess=r.endianess)
    for field in r.fields.values():
        if field.name == "general.architecture" or field.name.startswith("GGUF."):
            continue
        vt = field.types[0]
        st = field.types[-1] if vt == gguf.GGUFValueType.ARRAY else None
        val = field.contents()
        if field.name == f"{arch}.block_count":
            val = n_layers
        elif swa and field.name == f"{arch}.attention.sliding_window":
            val = swa
        w.add_key_value(field.name, val, vt, sub_type=st)
    keep = [t for t in r.tensors if not t.name.startswith("blk.") or int(t.name.split(".")[1]) < n_layers]
    for t in keep:
        w.add_tensor_info(t.name, t.data.shape, t.data.dtype, t.data.nbytes, t.tensor_type)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_ti_data_to_file()
    for t in keep:
        w.write_tensor_data(t.data, tensor_endianess=r.endianess)
    w.close()


def model_from_gguf(cfg, gguf_path, dtype):
    """Gemma 3: GGUF norm weights include Gemma's +1 (HF's RMSNorm computes x * (1 + w)), so 1 is subtracted."""
    from gguf import GGUFReader
    from gguf.quants import dequantize

    model = AutoModelForCausalLM.from_config(cfg, torch_dtype=dtype)
    reader = GGUFReader(gguf_path)
    arch = bytes(reader.fields["general.architecture"].parts[-1]).decode()
    nh, nkv = cfg.num_attention_heads, cfg.num_key_value_heads
    gemma = arch == "gemma3"
    norm = (lambda t: t - 1.0) if gemma else (lambda t: t)
    same = lambda t: t

    # GGUF tensor name -> (HF parameter name, transform).
    names = {"token_embd.weight": ("model.embed_tokens.weight", same),
             "output_norm.weight": ("model.norm.weight", norm),
             "output.weight": ("lm_head.weight", same)}
    for i in range(cfg.num_hidden_layers):
        g, h = f"blk.{i}.", f"model.layers.{i}."
        perm = arch == "llama"
        names.update({
            g + "attn_norm.weight": (h + "input_layernorm.weight", norm),
            g + "attn_q.weight": (h + "self_attn.q_proj.weight", (lambda t: unpermute(t, nh)) if perm else same),
            g + "attn_k.weight": (h + "self_attn.k_proj.weight", (lambda t: unpermute(t, nkv)) if perm else same),
            g + "attn_v.weight": (h + "self_attn.v_proj.weight", same),
            g + "attn_output.weight": (h + "self_attn.o_proj.weight", same),
            g + "ffn_gate.weight": (h + "mlp.gate_proj.weight", same),
            g + "ffn_up.weight": (h + "mlp.up_proj.weight", same),
            g + "ffn_down.weight": (h + "mlp.down_proj.weight", same),
        })
        for b in ("q", "k", "v"):
            names[g + f"attn_{b}.bias"] = (h + f"self_attn.{b}_proj.bias", same)
        if gemma:
            names.update({
                g + "attn_q_norm.weight": (h + "self_attn.q_norm.weight", norm),
                g + "attn_k_norm.weight": (h + "self_attn.k_norm.weight", norm),
                g + "post_attention_norm.weight": (h + "post_attention_layernorm.weight", norm),
                g + "ffn_norm.weight": (h + "pre_feedforward_layernorm.weight", norm),
                g + "post_ffw_norm.weight": (h + "post_feedforward_layernorm.weight", norm),
            })
        else:
            names[g + "ffn_norm.weight"] = (h + "post_attention_layernorm.weight", same)

    # One tensor at a time, straight into the model's parameters: holding every dequantized weight next to the
    # model needs about twice the model's memory, too much for a 1B+ model in an 8 GB WSL.
    params = dict(model.named_parameters())
    loaded = set()
    with torch.no_grad():
        for t in reader.tensors:
            if t.name == "rope_freqs.weight":
                continue  # Llama 3 frequency factors: HF computes them from config.json's rope_scaling
            if t.name not in names:
                raise RuntimeError(f"unmapped GGUF tensor {t.name}")
            hf, fn = names[t.name]
            shape = t.shape[::-1].tolist()
            dst = params[hf]
            if fn is same and len(shape) == 2 and t.data.ndim == 2 and t.data.shape[0] == shape[0]:
                # Row chunks: the embedding table alone is >1 GB in FP32 and the host may have little to spare.
                for r0 in range(0, shape[0], 4096):
                    a = dequantize(t.data[r0:r0 + 4096], t.tensor_type).reshape(-1, shape[1])
                    dst[r0:r0 + a.shape[0]].copy_(torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)))
            else:
                a = fn(dequantize(t.data, t.tensor_type).astype(np.float32, copy=False).reshape(shape))
                dst.copy_(torch.from_numpy(np.ascontiguousarray(a)))
            loaded.add(hf)
    tied = cfg.tie_word_embeddings or getattr(cfg.get_text_config(), "tie_word_embeddings", False)
    missing = [m for m in params if m not in loaded and not (m == "lm_head.weight" and tied)]
    if missing:
        raise RuntimeError(f"weight mapping incomplete: missing={missing}")
    if tied:
        model.tie_weights()
    print(f"  HF model built from {gguf_path} ({len(loaded)} tensors, arch {arch})")
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf-dir", required=True)
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--tikau", required=True)
    ap.add_argument("--tol", type=float, default=1e-4)
    ap.add_argument("--n-new", type=int, default=32)
    ap.add_argument("--tokenizer-only", action="store_true", help="only run the tokenizer check")
    ap.add_argument("--weights-from-gguf", action="store_true",
                    help="build the HF model from config.json and load the GGUF's dequantized weights")
    ap.add_argument("--ref-fp64", action="store_true",
                    help="run the HF reference in float64. Use for models with large logits (e.g. Qwen2), where "
                         "HF's own FP32 rounding error exceeds --tol; tikau accumulates in double and should be "
                         "measured against the exact result, not against another FP32 approximation")
    ap.add_argument("--layers", type=int, default=0,
                    help="with --weights-from-gguf: run both engines on a copy of the GGUF cut to its first N blocks "
                         "(for models whose FP32 HF copy does not fit in memory)")
    ap.add_argument("--swa", type=int, default=0,
                    help="with --layers: also shrink the sliding window to this many positions, so the golden "
                         "prompts cross it")
    args = ap.parse_args()
    if (args.layers or args.swa) and not (args.weights_from_gguf and args.layers):
        ap.error("--layers needs --weights-from-gguf; --swa needs --layers")

    torch.manual_seed(0)
    tok = AutoTokenizer.from_pretrained(args.hf_dir)
    ok = True

    # 1. Tokenizer
    print("== tokenizer")
    tok_fail = 0
    for s in TOKENIZER_CASES:
        want = tok.encode(s, add_special_tokens=False)
        # tikau_run tokenize unescapes \n and \t; escape backslashes first so the text round-trips.
        got = [int(x) for x in run([args.tikau, "tokenize", args.gguf, escape(s)]).split()]
        if got and tok.bos_token_id is not None and got[0] == tok.bos_token_id and (not want or want[0] != got[0]):
            got = got[1:]  # tikau adds BOS when the GGUF says so; HF encode(add_special_tokens=False) does not
        if got != want:
            tok_fail += 1
            print(f"  MISMATCH {s!r}\n    hf : {want}\n    tikau: {got}")
    print(f"  {len(TOKENIZER_CASES) - tok_fail}/{len(TOKENIZER_CASES)} strings match")
    ok &= tok_fail == 0
    if args.tokenizer_only:
        print("== RESULT:", "PASS" if ok else "FAIL")
        sys.exit(0 if ok else 1)

    if args.weights_from_gguf:
        if args.layers:
            tmpdir = tempfile.TemporaryDirectory()
            cut = os.path.join(tmpdir.name, "cut.gguf")  # TMPDIR decides where: keep it off a RAM-backed /tmp
            truncate_gguf(args.gguf, cut, args.layers, args.swa)
            args.gguf = cut
            print(f"  using the first {args.layers} blocks" + (f", sliding window {args.swa}" if args.swa else ""))
        cfg = hf_config(args.hf_dir, args.layers, args.swa)
        model = model_from_gguf(cfg, args.gguf, torch.float64 if args.ref_fp64 else torch.float32)
    else:
        model = AutoModelForCausalLM.from_pretrained(args.hf_dir, torch_dtype=torch.float32)
    model.eval()
    if args.ref_fp64:
        model = model.double()

    # 2. Logits (all positions)
    print("== logits")
    prompts = greedy_prompts(tok)
    ids = tok.encode(prompts[0], add_special_tokens=True)
    with torch.no_grad():
        ref = model(torch.tensor([ids])).logits[0].float().numpy()
    with tempfile.TemporaryDirectory() as td:
        out = os.path.join(td, "logits.f32")
        run([args.tikau, "--ref", "logits", args.gguf, out] + [str(i) for i in ids])
        got = np.fromfile(out, dtype=np.float32).reshape(len(ids), -1)
    if got.shape != ref.shape:
        print(f"  shape mismatch: hf {ref.shape} tikau {got.shape}")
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
    eog = eog_ids(tok, model)
    for p in prompts:
        ids = tok.encode(p, add_special_tokens=True)
        with torch.no_grad():
            gen = model.generate(torch.tensor([ids]), max_new_tokens=args.n_new, do_sample=False,
                                 eos_token_id=eog, pad_token_id=eog[0])
        want = gen[0, len(ids):].tolist()
        lines = run([args.tikau, "--ref", "generate", args.gguf, escape(p), str(args.n_new)]).splitlines()
        got = [int(x) for x in next(l for l in lines if l.startswith("out_ids:")).split()[1:]]
        match = got == want
        ok &= match
        print(f"  {'OK  ' if match else 'FAIL'} {p[:50]!r}: {len(got)} tokens")
        if not match:
            print(f"    hf : {want}\n    tikau: {got}")
        else:
            print(f"    text: {tok.decode(want)!r}")

    print("== RESULT:", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
