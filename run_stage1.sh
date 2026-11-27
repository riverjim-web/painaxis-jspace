#!/bin/bash
# Follow-up 1, Stage 1: extract neutral-text activations one model at a time, then run the check on it.
cd "$(dirname "$0")"
for m in Gemma_2_2B_instruct Gemma_2_9B_base Gemma_2_9B_instruct Llama_3.1_8B_base Llama_3.1_8B_instruct \
         Gemma_3_27B_base Gemma_3_27B_instruct; do
  if [ ! -f data/acts/$m.pt ]; then
    echo "== $m start $(date +%H:%M:%S)"
    .venv/bin/python extract_neutral.py $m > logs_followup1/$m.log 2>&1 || { echo "== $m FAILED (see logs_followup1/$m.log)"; exit 1; }
    grep -E "weights at|loaded in|forward pass|saved" logs_followup1/$m.log
  fi
  .venv/bin/python matched_null.py check $m 2>/dev/null | grep -E "PASS|FAIL" || { echo "== $m CHECK ERRORED"; exit 1; }
done
echo "== STAGE1 DONE $(date +%H:%M:%S)"
