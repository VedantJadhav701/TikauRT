#!/bin/bash
# Copyright 2026 Vedant Jadhav (https://vedantjadhav-ai.vercel.app)
# SPDX-License-Identifier: Apache-2.0
# Compare two per-token perplexity dumps from `tikau_run perplexity ... <per_token.txt>` (lines: chunk pos nll top1),
# token by token: perplexity of each, mean NLL difference with its standard error, and top-1 agreement.
# Usage: scripts/bench/ppl_compare.sh <base files...> -- <test files...>   (several files per side are concatenated)
set -euo pipefail
base=(); test=(); side=base
for a in "$@"; do
  if [ "$a" = "--" ]; then side=test; continue; fi
  if [ $side = base ]; then base+=("$a"); else test+=("$a"); fi
done
[ ${#base[@]} -gt 0 ] && [ ${#test[@]} -gt 0 ] || { echo "usage: $0 <base files...> -- <test files...>"; exit 2; }
cat "${base[@]}" > /tmp/ppl_base.$$; cat "${test[@]}" > /tmp/ppl_test.$$
awk 'NR == FNR { nll[$1 " " $2] = $3; top[$1 " " $2] = $4; next }
     ($1 " " $2) in nll {
       k = $1 " " $2; d = $3 - nll[k]; n++; sb += nll[k]; st += $3; sd += d; sd2 += d * d; agree += ($4 == top[k])
     }
     END {
       if (n < 2) { print "fewer than 2 common tokens"; exit 1 }
       md = sd / n; se = sqrt((sd2 / n - md * md) / (n - 1))
       printf "common tokens: %d\n", n
       printf "PPL base %.4f   test %.4f   ratio %.4f\n", exp(sb / n), exp(st / n), exp(st / n) / exp(sb / n)
       printf "mean NLL difference (test - base): %+.5f +/- %.5f nats/token\n", md, se
       printf "top-1 agreement: %.2f%%\n", 100 * agree / n
     }' /tmp/ppl_base.$$ /tmp/ppl_test.$$
rm -f /tmp/ppl_base.$$ /tmp/ppl_test.$$
