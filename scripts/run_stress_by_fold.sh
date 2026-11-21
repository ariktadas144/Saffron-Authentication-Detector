#!/usr/bin/env bash
# Run stress_test.py one fold at a time, each into its own new folder, so an interruption loses at most one fold.
# usage: bash scripts/run_stress_by_fold.sh RUN OUT_PREFIX   e.g. runs/cv_imagenet_v1 runs/stress_cv_imagenet_v1
set -u
cd "$(dirname "$0")/.."
RUN=$1; PREFIX=$2
for k in 0 1 2 3 4; do
  out="${PREFIX}_fold$k"
  if [ -f "$out/stress_results.csv" ]; then echo "fold $k: already done"; continue; fi
  if [ -e "$out" ]; then echo "fold $k: $out exists without results; remove it to rerun"; continue; fi
  echo "fold $k: start $(date)"
  TF_CPP_MIN_LOG_LEVEL=2 PYTHONUNBUFFERED=1 .venv/Scripts/python scripts/stress_test.py --manifest data/manifest.csv \
    --run "$RUN" --folds "$k" --out "$out" > "${out}.log" 2>&1
  if [ -f "$out/stress_results.csv" ]; then mv "${out}.log" "$out/stress_log.txt"; echo "fold $k: done $(date)"
  else echo "fold $k: FAILED, see ${out}.log"; fi
done
echo "all folds finished $(date)"
