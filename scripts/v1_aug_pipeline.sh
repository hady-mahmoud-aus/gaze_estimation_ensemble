#!/usr/bin/env bash
# v1 augmentation study, fully unattended. Run from the repository root inside the gaze env:
#   nohup bash scripts/v1_aug_pipeline.sh > ~/v1_aug_pipeline.log 2>&1 &
# Two parallel GPU chains, then scoring/deploy/figures. Logs in ~/v1_aug/.
set -u
cd "$(dirname "$0")/.."
LOG=~/v1_aug; mkdir -p "$LOG"
echo "start $(date)"

# Do not overlap a main final run (scoring/deploy timings) if one is still going.
while pgrep -u "$USER" -f "experiments.v1_(fusion score-test|cache deploy|figures)" > /dev/null; do sleep 60; done

# Chain A: ViNet-S with augmentation (fine-tune on A + choice on B subset), refit on all 32, then test caches.
( set -e
  python -m experiments.v1_train_s run --augment
  python -m experiments.v1_train_s refit --augment
  for s in test_clean test_aug; do python -m experiments.v1_cache cache --branch Sa --set "$s"; done
) > "$LOG/chainA.log" 2>&1 &
A=$!

# Chain B: augmented DINOv2 heads + their caches, clean-cue clean+aug fusion fit, then (after S-aug choice) S-aug B caches and fits.
( set -e
  python -m experiments.v1_refit_cues --augment
  for s in B_clean B_aug test_clean test_aug; do python -m experiments.v1_cache cache --branch Da --set "$s"; done
  python -m experiments.v1_fusion fit-both --cues clean
  while [ ! -e results/v1/s_finetune_aug/choice.json ]; do kill -0 "$A" 2>/dev/null || { echo "chain A ended without an S-aug choice"; exit 1; }; sleep 60; done
  for s in B_clean B_aug; do python -m experiments.v1_cache cache --branch Sa --set "$s"; done
  python -m experiments.v1_fusion fit-augcues
  python -m experiments.v1_fusion fit-both --cues aug
) > "$LOG/chainB.log" 2>&1 &
B=$!

wait "$A"; RA=$?; wait "$B"; RB=$?
echo "chain A exit $RA, chain B exit $RB  $(date)"
if [ "$RA" -ne 0 ] || [ "$RB" -ne 0 ]; then echo "FAILED: see $LOG/chainA.log and $LOG/chainB.log"; exit 1; fi

( set -e
  [ -e results/v1/summary.json ] || python -m experiments.v1_fusion score-test
  python -m experiments.v1_fusion score-extra
  [ -e results/v1/deploy/deploy.json ] || python -m experiments.v1_cache deploy
  python -m experiments.v1_figures
) > "$LOG/final.log" 2>&1
echo "final exit $?  $(date)"
grep -E "PASS|Error|Traceback" "$LOG/final.log" | tail -n 8
