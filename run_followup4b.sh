#!/bin/bash
# Follow-up 4, part B: extract fact-prompt activations (one model at a time), then score every layer.
cd "$(dirname "$0")"
export PYTHONWARNINGS=ignore
mkdir -p logs_followup4
while pgrep -f "planted_strict.py run" >/dev/null; do sleep 10; done   # don't compete with part A for memory
for m in Gemma_2_2B_base Gemma_2_2B_instruct Llama_3.1_8B_base Llama_3.1_8B_instruct; do
  if [ ! -f data/acts_facts/$m.pt ]; then
    echo "== $m extract start $(date +%H:%M:%S)"
    .venv/bin/python extract_facts.py $m > logs_followup4/$m.extract.log 2>&1 || { echo "== $m EXTRACT FAILED"; tail -5 logs_followup4/$m.extract.log; exit 1; }
    grep -E "weights at|loaded in|forward pass|saved" logs_followup4/$m.extract.log
  fi
  echo "== $m score start $(date +%H:%M:%S)"
  .venv/bin/python fact_control.py score $m > logs_followup4/$m.score.log 2>&1 || { echo "== $m SCORE FAILED"; tail -8 logs_followup4/$m.score.log; exit 1; }
  grep -E "valid capitals|\*" logs_followup4/$m.score.log
done
echo "== PART B DONE $(date +%H:%M:%S)"
