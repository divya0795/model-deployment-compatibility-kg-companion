#!/bin/bash
# Runs ON THE STUDIO (study_design.md: fp32 reference check, run late on 2026-12-25).
# 1. builds a venv with torch + transformers and downloads three <=3B original models (I/O only);
# 2. waits until no other session's Python job runs and Idea_4001's queued rerun has finished,
#    at two checks 10 minutes apart; 3. runs the check under caffeinate -s. Log: refcheck.log
W=~/idea4102-work/refcheck; mkdir -p $W/out; cd $W || exit 1
log() { echo "$(date '+%m-%d %H:%M') $*" >> $W/refcheck.log; }
if [ ! -x $W/venv/bin/python ]; then
  ~/idea4102-work/tools/bin/python -m venv $W/venv && $W/venv/bin/pip -q install torch transformers huggingface_hub \
    >> $W/refcheck.log 2>&1 || { log "venv FAILED"; exit 1; }
fi
log "venv ok: $($W/venv/bin/python -c 'import torch,transformers;print(torch.__version__,transformers.__version__)')"
MODELS="Qwen/Qwen3-1.7B HuggingFaceTB/SmolLM3-3B LiquidAI/LFM2.5-1.2B-Instruct"
export HF_HUB_DISABLE_XET=1 HF_HUB_DOWNLOAD_TIMEOUT=60 HF_HUB_DISABLE_PROGRESS_BARS=1
for m in $MODELS; do
  for try in 1 2 3 4 5; do
    # perl alarm: give each attempt at most 30 minutes (no coreutils timeout on macOS)
    perl -e 'alarm 1800; exec @ARGV' $W/venv/bin/python -c "from huggingface_hub import snapshot_download as s; print(s('$m', allow_patterns=['*.json','*.safetensors','*.txt','*.model','*.jinja']))" >> $W/refcheck.log 2>&1 && { log "downloaded $m"; break; }
    log "download attempt $try failed $m"; sleep 30
  done
done
log "downloads done"
gone=0
while [ $gone -lt 2 ]; do
  others=$(ps -Ao command | grep -i "[p]ython" | grep -v "idea4102-work/refcheck" | head -3 | cut -c1-90 | tr "\n" ";")
  waiter=$(pgrep -f wait_then_run_fix.sh)
  if [ -n "$others" ] || [ -n "$waiter" ]; then gone=0; st="busy: $others waiter=$waiter"; else gone=$((gone+1)); st=free; fi
  log "gone=$gone $st"
  [ $gone -lt 2 ] && sleep 600
done
log LAUNCH
for m in $MODELS; do
  n=$(echo $m | tr / _)
  caffeinate -s $W/venv/bin/python -W ignore $W/ref_check_transformers.py --repo $m --text $W/eval_text.txt \
    --out $W/out/$n.json >> $W/out/$n.log 2>&1
  log "done $m rc=$?"
done
log FINISHED
