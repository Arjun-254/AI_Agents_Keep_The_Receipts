#!/bin/bash
# Overnight job (run by the user):
#   1. wait for the 27B crash retry (plan_retry_q36) to finish
#   2. download every Exp 3 / Exp 1b source output
#   3. select fresh Exp 1b probe moments for both models
#   4. sample the probe on both models in parallel (calls the Modal GPU endpoints)
#   5. write metrics and probe summaries to text files
# Usage:  caffeinate -i bash scripts/overnight.sh
set -u
cd "$(dirname "$0")/.."
unset VIRTUAL_ENV
PY=.venv-appworld/bin/python
LOG=outputs/overnight_logs
mkdir -p "$LOG"
say() { echo "[$(date +%H:%M:%S)] $*"; }

URL_14B=https://aashah2--receipts-qwen3-14b-qwenserver-serve.us-east.modal.run/v1
URL_27B=https://aashah2--receipts-qwen36-27b-qwenserver-serve.us-east.modal.run/v1

# ---- 1. wait until nothing is in progress (two checks in a row, 2 min apart)
wait_idle() {  # $1 = exp, $2 = expected number of rows
  local zero=0 out rows n
  while [ $zero -lt 2 ]; do
    out=$(uv run modal run src/modal_runner.py::progress --exp "$1" 2>/dev/null)
    rows=$(echo "$out" | grep -c "in progress")
    n=$(echo "$out" | awk '/in progress/ {s += $6} END {print s + 0}')
    say "$1: $rows rows, $n in progress"
    if [ "$rows" -ge "$2" ] && [ "$n" -eq 0 ]; then zero=$((zero + 1)); else zero=0; fi
    [ $zero -lt 2 ] && sleep 120
  done
}
say "step 1: waiting for the 27B retry"
wait_idle exp3_q36 16
wait_idle exp1_src_q36 1

# ---- 2. download (fresh copies; --force replaces stale local files)
say "step 2: downloading"
for d in exp3_q36 exp1_src_q36 exp1_src exp3; do
  uv run modal volume get --force receipts-outputs "$d" outputs/ > "$LOG/download_$d.log" 2>&1
  say "  $d: $(tail -1 "$LOG/download_$d.log")"
done
$PY - <<'EOF' | tee "$LOG/end_reasons.txt"
import json, glob, collections
for d in ["exp3", "exp3_q36", "exp1_src", "exp1_src_q36"]:
    c = collections.Counter()
    for p in glob.glob(f"outputs/{d}/*/seed*/*.jsonl"):
        try:
            c[json.loads(open(p).read().strip().splitlines()[-1]).get("end_reason", "no final")] += 1
        except Exception:
            c["unreadable"] += 1
    retried = len(glob.glob(f"outputs/{d}/*/seed*/*.err1"))
    print(f"{d:<14} runs {sum(c.values()):>5}  {dict(c)}  (retried after crash: {retried})")
EOF

# ---- 3. pick Exp 1b moments (14B: skip the source runs Exp 1 already probed)
say "step 3: selecting probe moments"
$PY -m src.probe select --src outputs/exp1_src --out outputs/exp1b_probe \
    --skip-from outputs/exp1_probe/moments.jsonl | tee "$LOG/select_14b.txt"
$PY -m src.probe select --src outputs/exp1_src_q36 --out outputs/exp1b_probe_q36 | tee "$LOG/select_27b.txt"

# ---- 4. sample both models in parallel; a second pass picks up any failed prompts
say "step 4: sampling the probe (both models in parallel)"
sample() {  # $1 = out dir, $2 = url, $3 = model alias, $4 = log name
  for pass in 1 2; do
    LLM_BASE_URL="$2" LLM_MODEL="$3" $PY -m src.probe sample --out "$1" --n 5 --workers 32 \
        --ks 1,3,5,10 >> "$LOG/$4.log" 2>&1
  done
}
sample outputs/exp1b_probe "$URL_14B" qwen3-14b probe_14b &
sample outputs/exp1b_probe_q36 "$URL_27B" qwen36-27b probe_27b &
wait
say "  14B: $(wc -l < outputs/exp1b_probe/samples.jsonl) prompts sampled"
say "  27B: $(wc -l < outputs/exp1b_probe_q36/samples.jsonl) prompts sampled"

# ---- 5. results to text files (no model calls)
say "step 5: writing results"
$PY -m src.metrics outputs/exp3 --ref C1s > outputs/exp3_metrics.txt 2>&1
$PY -m src.metrics outputs/exp3_q36 --ref C1s > outputs/exp3_q36_metrics.txt 2>&1
$PY -m src.probe summarize --out outputs/exp1b_probe > outputs/exp1b_probe/summary.txt 2>&1
$PY -m src.probe summarize --out outputs/exp1b_probe_q36 > outputs/exp1b_probe_q36/summary.txt 2>&1
say "done. Results: outputs/exp3_metrics.txt, outputs/exp3_q36_metrics.txt, outputs/exp1b_probe*/summary.txt"
