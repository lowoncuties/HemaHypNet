#!/usr/bin/env bash
# Train every model of the study, one run after another, in the order of code/plan.py.
#
# Usage:  CUDA_VISIBLE_DEVICES=0 bash run_all.sh [extra train.py arguments, e.g. --cache-dir DIR]
# Environment: PYTHON (default python), RUNS (default runs), WORKERS (data-loading workers, default 48).
# The published runs used 48 workers; the random augmentation stream of a run depends on this number.
# Finished runs (runs/<name>/DONE) are skipped, so the script can be restarted at any time.
set -u
cd "$(dirname "$0")"
PYTHON=${PYTHON:-python}
RUNS=${RUNS:-runs}
WORKERS=${WORKERS:-48}

while true; do
  line=$("$PYTHON" code/plan.py next --runs-dir "$RUNS") || { echo "plan.py failed"; exit 1; }
  case "$line" in
    DONE) echo "all runs finished"; exit 0 ;;
    BLOCKED*) echo "$line"; exit 1 ;;
  esac
  name=${line%%|*}
  args=${line#*|}
  mkdir -p "$RUNS/$name"
  echo "$(date '+%F %T') start $name: $args"
  # shellcheck disable=SC2086  # $args holds several train.py arguments
  "$PYTHON" code/train.py --run-dir "$RUNS/$name" $args --workers "$WORKERS" "$@" > "$RUNS/$name/train.log" 2>&1
  rc=$?
  if [ $rc -eq 0 ] && [ -f "$RUNS/$name/DONE" ]; then
    echo "$(date '+%F %T') done  $name"
  else
    echo "$(date '+%F %T') FAILED $name (exit code $rc, see $RUNS/$name/train.log)"
    echo $rc >> "$RUNS/$name/FAILED"  # plan.py skips a run after two failures
  fi
done
