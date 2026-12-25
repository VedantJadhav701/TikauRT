#!/usr/bin/env python3
# Copyright 2026 Vedant Jadhav (https://vedantjadhav-ai.vercel.app)
# SPDX-License-Identifier: Apache-2.0
"""Check tikau's dequantization against gguf-py (llama.cpp's reference Python decoder).

For one tensor of each quantization type found in the GGUF file, dequantize it with
`tikau_run dequant` and with gguf.quants.dequantize, and require an exact match (max abs diff 0).
  python3 scripts/golden/check_dequant.py <model.gguf> <tikau_run>
"""
import os
import subprocess
import sys
import tempfile

import numpy as np
from gguf import GGUFReader
from gguf.quants import dequantize


def main():
    path, tikau = sys.argv[1], sys.argv[2]
    reader = GGUFReader(path)
    seen = {}
    for t in reader.tensors:
        seen.setdefault(t.tensor_type.name, t)  # first tensor of each type
    ok = True
    for name, t in sorted(seen.items()):
        want = dequantize(t.data, t.tensor_type).astype(np.float32).reshape(-1)
        with tempfile.TemporaryDirectory() as td:
            out = os.path.join(td, "t.f32")
            r = subprocess.run([tikau, "dequant", path, t.name, out], capture_output=True, text=True)
            if r.returncode != 0:
                print(f"  {name:6s} {t.name}: tikau failed: {r.stderr.strip()}")
                ok = False
                continue
            got = np.fromfile(out, dtype=np.float32)
        if got.shape != want.shape:
            print(f"  {name:6s} {t.name}: size mismatch {got.shape} vs {want.shape}")
            ok = False
            continue
        diff = float(np.abs(got - want).max()) if got.size else 0.0
        status = "OK  " if diff == 0.0 else "FAIL"
        ok &= diff == 0.0
        print(f"  {status} {name:6s} {t.name:28s} {got.size:>10d} values, max abs diff {diff:.3e}")
    print("== RESULT:", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
