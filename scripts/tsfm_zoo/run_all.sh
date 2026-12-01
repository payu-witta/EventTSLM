#!/bin/bash
# Cache every zoo model's forecasts for the full development panel, fastest model first.
# Safe to rerun: finished caches are skipped, unfinished ones resume from their last save.
# Run detached and awake:  nohup caffeinate -i scripts/tsfm_zoo/run_all.sh > runs/zoo_full.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/../.."
MAIN=.venv/bin/python
ZOO=${ZOO_PYTHON:-$HOME/.venvs/tsfm-zoo/bin/python}
CTX=runs/volrisk/tsfm/contexts/lpk1_c512.npz
step() { echo; echo "=== $(date '+%m-%d %H:%M:%S') $*"; }

step "contexts for the full development panel"
[ -f "$CTX" ] || nice -n 10 $MAIN scripts/tsfm_zoo/make_contexts.py

for job in "main chronos_bolt" "zoo moirai2" "main chronos2rand" "main chronos2" "main timestral" "zoo timesfm" "main exaone" "zoo tirex"; do
  read -r env model <<< "$job"
  py=$MAIN; [ "$env" = zoo ] && py=$ZOO
  if [ -f "runs/volrisk/tsfm/zoo_${model}_lpk1_c512.parquet" ]; then step "$model already cached"; continue; fi
  step "$model"
  nice -n 10 $py -u scripts/tsfm_zoo/forecast.py --backbone "$model" --contexts "$CTX" --batch 64 || echo "!!! $model failed, continuing"
done
step "done"
