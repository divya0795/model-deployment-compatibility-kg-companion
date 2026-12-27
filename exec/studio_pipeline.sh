#!/bin/bash
# Runs ON THE MAC STUDIO, started with: nohup caffeinate -i ~/idea4102/companion/exec/studio_pipeline.sh &
# (HEAVY_COMPUTE.md). Waits until no other session has work there, then runs every Idea_4102 phase.
# Every phase is resumable; rerunning the script skips finished work. It starts only once the laptop
# has copied the inputs and written $WORK/READY.
#   wait  : busy while any python or llama.cpp process outside idea4102 runs, or another session's
#           waiter script is alive (its job is queued ahead of us); needs 2 free checks 10 min apart
#   1     : build/install the 24 engine releases, smoke-test them, read device facts
#   2     : issue-fact extraction, gpt-oss-20b then qwen3-14b
#   3     : every (artifact, release, backend) cell
#   4     : LLM direct and LLM + RAG baselines, both models
# Progress: ~/idea4102-work/pipeline.log ; per-phase logs in ~/idea4102-work/logs/
set -u
COMP=~/idea4102/companion
WORK=~/idea4102-work
PY=$WORK/tools/bin/python
export PATH=$WORK/tools/bin:$HOME/.local/bin:$PATH
mkdir -p $WORK/logs $WORK/results
say() { echo "$(date '+%m-%d %H:%M') $*" >> $WORK/pipeline.log; }

gone=0
while [ $gone -lt 2 ]; do
  others=$( (ps -Ao pid,command | grep -iE '[p]ython|[l]lama-(perplexity|bench|cli|server)|[m]lx_lm' \
              | grep -v idea4102 ; \
             ps -Ao pid,command | grep -E '[w]ait_then|[r]esume_clean|[r]un_e1' | grep -v idea4102) \
            | head -4 | cut -c1-110 | tr '\n' ';')
  [ -f $WORK/READY ] || others="not ready: $WORK/READY missing (issues.jsonl.gz + docs.jsonl not copied yet);$others"
  if [ -n "$others" ]; then gone=0; st="busy: $others"; else gone=$((gone+1)); st=free; fi
  say "wait gone=$gone load=$(sysctl -n vm.loadavg) $st"
  [ $gone -lt 2 ] && sleep 600
done
say "LAUNCH"

say "phase 1 setup"
$PY $COMP/exec/setup_engines.py --work $WORK --companion $COMP --llama-src https://github.com/ggml-org/llama.cpp.git \
  > $WORK/logs/phase1.log 2>&1
say "phase 1 exit $?"

say "phase 2 issue extraction"
[ -f $WORK/issues.jsonl ] || gunzip -c $COMP/data/issues.jsonl.gz > $WORK/issues.jsonl
for m in gpt-oss-20b qwen3-14b; do
  $PY $COMP/llm/extract_issues.py --issues $WORK/issues.jsonl --model $m \
    --out $WORK/results/extract_$m.jsonl >> $WORK/logs/phase2.log 2>&1
  say "phase 2 $m exit $?"
done

say "phase 3 cells"
$PY $COMP/exec/run_all.py --work $WORK --companion $COMP >> $WORK/logs/phase3.log 2>&1
say "phase 3 exit $?"

say "phase 4 LLM baselines"
WSS=$($PY -c "import json; print(json.load(open('$WORK/device.json'))['wss_fraction'])")
[ -f $WORK/llm_inputs.jsonl ] || $PY $COMP/baselines/make_llm_inputs.py --data $COMP/data \
  --docs $WORK/docs.jsonl --wss-fraction $WSS --out $WORK/llm_inputs.jsonl >> $WORK/logs/phase4.log 2>&1
for m in qwen3-14b gpt-oss-20b; do
  for mode in direct rag; do
    $PY $COMP/llm/llm_baseline.py --inputs $WORK/llm_inputs.jsonl --model $m --mode $mode \
      --out $WORK/results/llm_${mode}_$m.jsonl >> $WORK/logs/phase4.log 2>&1
    say "phase 4 $m $mode exit $?"
  done
done
say "ALL PHASES DONE"
