#!/usr/bin/env bash
# Extra seeds for R1/R2: train, then evaluate on MatQnA rotations 0-3 (vision + text_only).
# Run from the project root:  bash scripts/run_seeds.sh r1_cephalo_s43 r1_cephalo_s44 ...
# Resumable: finished steps are skipped and training resumes from its last checkpoint.
# Each name needs configs/<name>.yaml; adapter -> checkpoints/<name>, preds -> results/<name>/rot{0..3}.
set -u
for name in "$@"; do
  if [ ! -f checkpoints/$name/adapter_model.safetensors ]; then
    # save every 100 steps (does not change training); resume from the last checkpoint after a crash
    extra="save_steps=100"
    ls -d checkpoints/$name/checkpoint-* > /dev/null 2>&1 && extra="$extra overwrite_output_dir=false"
    echo "[$(date +%H:%M)] train $name ($extra)"
    .venv-lf/Scripts/llamafactory-cli train configs/$name.yaml $extra >> results/${name}_train.log 2>&1 || { echo "train $name failed"; exit 1; }
  fi
  for k in 0 1 2 3; do
    [ -f results/$name/rot$k/summary.md ] && continue
    echo "[$(date +%H:%M)] eval $name rot$k"
    .venv/Scripts/python scripts/eval_matqna.py --dataset data/raw/matQnA/matQnA.parquet \
      --adapter checkpoints/$name --modes vision text_only --rotate $k --out results/$name/rot$k \
      > results/${name}_eval_rot$k.log 2>&1 || { echo "eval $name rot$k failed"; exit 1; }
  done
done
echo "[$(date +%H:%M)] all done"
