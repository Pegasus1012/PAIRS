#!/usr/bin/env bash
set -euo pipefail

ROOT="${PAIRS_WORKSPACE:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)}"
PYTHON="${PYTHON:-python}"
PYTHON="$(command -v -- "$PYTHON")"
EVAL_ROOT="$ROOT/repos/le-wm"
SWM_ROOT="$ROOT/repos/stable-worldmodel"
MODEL="$ROOT/checkpoints/pusht/lewm_object.ckpt"
DATA="$ROOT/data/pusht_expert_train.h5"
RUN_ROOT=${RUN_ROOT:-$ROOT/runs/pusht_candidate_count_ablation_v1}
GPU_COUNT=${GPU_COUNT:-4}
GPU_OFFSET=${GPU_OFFSET:-0}
TEST_EPISODES=${TEST_EPISODES:-50}
TRAIN_EPOCHS=${TRAIN_EPOCHS:-800}
TRAIN_PATIENCE=${TRAIN_PATIENCE:-100}
FORCE_TRAIN=${FORCE_TRAIN:-0}

# Three independently collected deployment datasets used by the main result.
SOURCES=(
  "$ROOT/runs/pusht_heterogeneous_closed_loop_20261030_v1"
  "$ROOT/runs/pusht_independent_repeat_seed31001"
  "$ROOT/runs/pusht_independent_repeat_seed31002"
)

# Fixed nested supports.  Each increment adds a symmetric pair before the
# factual zero correction is included at K=7.  This ordering is fixed before
# looking at the ablation outcomes.
angles_for_k() {
  case "$1" in
    2) echo "-30 30" ;;
    4) echo "-30 30 -15 15" ;;
    7) echo "-30 30 -15 15 -45 45 0" ;;
    *) echo "unsupported K=$1" >&2; return 2 ;;
  esac
}

if (( GPU_COUNT < 1 || GPU_COUNT > 4 )); then
  echo "GPU_COUNT must be in [1,4]" >&2
  exit 2
fi
for path in "$PYTHON" "$MODEL" "$DATA"; do
  [[ -e "$path" ]] || { echo "missing required artifact: $path" >&2; exit 2; }
done
for source in "${SOURCES[@]}"; do
  [[ -d "$source/collection" ]] || { echo "missing collection: $source" >&2; exit 2; }
done
mkdir -p "$RUN_ROOT"/{adapters,eval,logs}
export PYTHONPATH="$ROOT:$SWM_ROOT:$EVAL_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export SDL_VIDEODRIVER=dummy MUJOCO_GL=egl WANDB_MODE=offline PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1} MKL_NUM_THREADS=${MKL_NUM_THREADS:-1}

prepare_cache() {
  local cache=$1
  mkdir -p "$cache/pusht" "$cache/datasets"
  [[ -e "$cache/pusht/lewm_object.ckpt" ]] || ln -s "$MODEL" "$cache/pusht/lewm_object.ckpt"
  [[ -e "$cache/datasets/pusht_expert_train.h5" ]] || ln -s "$DATA" "$cache/datasets/pusht_expert_train.h5"
}

wait_batch() {
  local failed=0 pid
  for pid in "$@"; do wait "$pid" || failed=1; done
  (( failed == 0 )) || return 1
}

echo "PHASE 1/3 train K=2,4,7 adapters on three independent collections"
pids=()
for deployment in 0 1 2; do
  source=${SOURCES[$deployment]}
  for k in 2 4 7; do
    output="$RUN_ROOT/adapters/dep${deployment}_k${k}.pt"
    if [[ -s "$output" && "$FORCE_TRAIN" != 1 ]]; then
      echo "SKIP adapter dep=$deployment K=$k"
      continue
    fi
    read -r -a angles <<< "$(angles_for_k "$k")"
    "$PYTHON" -u "$ROOT/train_pusht_heterogeneous_adapter.py" \
      --collection "$source/collection" --output "$output" \
      --variant paired --seed "$deployment" --angles "${angles[@]}" \
      --informative-split --drop-incomplete-groups \
      --epochs "$TRAIN_EPOCHS" --patience "$TRAIN_PATIENCE" \
      > "$RUN_ROOT/logs/train_dep${deployment}_k${k}.log" 2>&1 &
    pids+=("$!")
    if (( ${#pids[@]} == GPU_COUNT )); then
      wait_batch "${pids[@]}" || exit 3
      pids=()
    fi
  done
done
if (( ${#pids[@]} )); then wait_batch "${pids[@]}" || exit 3; fi

run_eval() {
  local gpu=$1 deployment=$2 k=$3 split=$4 source=$5
  local arm="dep${deployment}_k${k}_split${split}"
  local cache="$RUN_ROOT/eval/$arm"
  local result="$cache/pusht/${arm}.npz"
  if [[ -s "$result" ]]; then echo "SKIP eval $arm"; return; fi
  prepare_cache "$cache"
  (
    cd "$EVAL_ROOT"
    CUDA_VISIBLE_DEVICES="$gpu" STABLEWM_HOME="$cache" \
      "$PYTHON" -u eval_object.py \
      policy=pusht/lewm cache_dir="$cache" seed=20261030 \
      eval.num_eval="$TEST_EPISODES" \
      eval.start_manifest="$source/manifests/test_seed${split}.npz" \
      eval.save_video=false output.filename="${arm}_results.txt" \
      output.structured_filename="${arm}.npz" \
      '+world.action_rotation_choices_degrees=[-30.0,30.0]' \
      +world.command_compensation_degrees=0 \
      +world.command_compensation_warmup_steps=3 \
      +world.response_context_steps=3 \
      eval.doppler_response_adapter="$RUN_ROOT/adapters/dep${deployment}_k${k}.pt"
  ) > "$RUN_ROOT/logs/eval_${arm}.log" 2>&1
  [[ -s "$result" ]] || { echo "missing result $result" >&2; return 1; }
}

echo "PHASE 2/3 evaluate every K on matched held-out starts"
pids=(); slot=0
for deployment in 0 1 2; do
  source=${SOURCES[$deployment]}
  for k in 2 4 7; do
    for split in 0 1 2; do
      run_eval "$((GPU_OFFSET + slot))" "$deployment" "$k" "$split" "$source" &
      pids+=("$!"); slot=$((slot + 1))
      if (( slot == GPU_COUNT )); then
        wait_batch "${pids[@]}" || exit 4
        pids=(); slot=0
      fi
    done
  done
done
if (( ${#pids[@]} )); then wait_batch "${pids[@]}" || exit 4; fi

echo "PHASE 3/3 deployment-clustered summary"
"$PYTHON" "$ROOT/summarize_pusht_candidate_count_ablation.py" \
  --run-root "$RUN_ROOT" --sources "${SOURCES[@]}" \
  --output "$RUN_ROOT/summary.json" | tee "$RUN_ROOT/summary.log"
echo "COMPLETE $RUN_ROOT/summary.json"
