#!/usr/bin/env bash
# macOS: venv -> install -> tests -> experiments -> results/REPORT.md   (about 1 minute)
#   bash run_all_mac.sh           # full run
#   QUICK=1 bash run_all_mac.sh   # smoke test
set -euo pipefail
cd "$(dirname "$0")"
PY=$(command -v python3.12 || command -v python3.11 || command -v python3.10 || command -v python3)
[ -d .venv ] || "$PY" -m venv .venv
source .venv/bin/activate
pip install -q --upgrade pip
pip install -q -r requirements.txt
echo "==> Tests"
python -m pytest -q
echo "==> Experiments"
python -m abeval.run_experiments ${QUICK:+--quick} > /dev/null
echo "Done. Open results/REPORT.md (figures in results/figures/)."
