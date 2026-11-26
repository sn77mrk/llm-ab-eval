#!/usr/bin/env bash
# Run AFTER bash run_all_mac.sh. First create an EMPTY public repo "llm-ab-eval" on github.com/sn77mrk.
set -euo pipefail
cd "$(dirname "$0")/.."
[ -f results/REPORT.md ] || { echo "Run bash run_all_mac.sh first (results/REPORT.md missing)"; exit 1; }
[ -d .git ] || git init -q -b main
git add .
git commit -q -F - <<'MSG'
LLM A/B evaluation statistics toolkit: tests, simulations, report
MSG
git remote get-url origin >/dev/null 2>&1 || git remote add origin https://github.com/sn77mrk/llm-ab-eval.git
git push -u origin main
