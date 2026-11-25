#!/usr/bin/env bash
set -euo pipefail

ROOT="${PAIRS_WORKSPACE:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)}"
PYTHON="${PYTHON:-python}"
PYTHON="$(command -v -- "$PYTHON")"
EVAL_ROOT="$ROOT/repos/le-wm"
SWM_ROOT="$ROOT/repos/stable-worldmodel"
MODEL="$ROOT/checkpoints/pusht/lewm_object.ckpt"
DATA="$ROOT/data/pusht_expert_train.h5"
RUN_NAME=${RUN_NAME:-pusht_heterogeneous_closed_loop_20261030_v1}
RUN_ROOT=${RUN_ROOT:-$ROOT/runs/$RUN_NAME}
GPU_COUNT=${GPU_COUNT:-6}
GPU_OFFSET=${GPU_OFFSET:-0}
TRAIN_EPISODES=${TRAIN_EPISODES:-64}
TEST_EPISODES=${TEST_EPISODES:-50}
TRAIN_SEEDS=${TRAIN_SEEDS:-3}
MANIFEST_SEED=${MANIFEST_SEED:-20261030}
POLICY_SEED=${POLICY_SEED:-20261030}
WARMUP_STEPS=${WARMUP_STEPS:-3}
DROP_INCOMPLETE_GROUPS=${DROP_INCOMPLETE_GROUPS:-false}
ANGLES=(-45 -30 -15 0 15 30 45)
METHODS=(paired unpaired shuffled)

if (( GPU_COUNT < 1 || GPU_COUNT > 8 )); then
  echo "GPU_COUNT must be in [1,8]" >&2
  exit 2
fi
if (( GPU_OFFSET < 0 || GPU_OFFSET + GPU_COUNT > 8 )); then
  echo "invalid GPU_OFFSET/GPU_COUNT" >&2
  exit 2
fi
for path in "$PYTHON" "$MODEL" "$DATA"; do
  [[ -e "$path" ]] || { echo "missing required artifact: $path" >&2; exit 2; }
done
mkdir -p "$RUN_ROOT"/{collection,adapters,eval,logs,manifests}
"$PYTHON" - "$RUN_ROOT/config.json" "$MANIFEST_SEED" "$POLICY_SEED" "$TRAIN_EPISODES" "$TEST_EPISODES" "$TRAIN_SEEDS" <<'PY'
import json, sys
from pathlib import Path
path = Path(sys.argv[1])
config = {
    "manifest_seed": int(sys.argv[2]), "policy_seed": int(sys.argv[3]),
    "train_episodes": int(sys.argv[4]), "test_episodes": int(sys.argv[5]),
    "train_seeds": int(sys.argv[6]),
}
if path.exists() and json.loads(path.read_text()) != config:
    raise SystemExit(f"existing run has a different configuration: {path}")
path.write_text(json.dumps(config, indent=2) + "\n")
PY
export PYTHONPATH="$ROOT:$SWM_ROOT:$EVAL_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export SDL_VIDEODRIVER=dummy MUJOCO_GL=egl WANDB_MODE=offline PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1} MKL_NUM_THREADS=${MKL_NUM_THREADS:-1}

if [[ ! -s "$RUN_ROOT/manifests/train.npz" ]]; then
  "$PYTHON" "$ROOT/make_pusht_heterogeneous_manifests.py" \
    --dataset "$DATA" --output-dir "$RUN_ROOT/manifests" \
    --train-size "$TRAIN_EPISODES" --test-size "$TEST_EPISODES" \
    --test-splits "$TRAIN_SEEDS" --seed "$MANIFEST_SEED"
fi

arm_name() {
  local value=$1
  if (( value < 0 )); then printf 'comp_m%02d' "$((-value))"; else printf 'comp_p%02d' "$value"; fi
}

prepare_cache() {
  local cache=$1
  mkdir -p "$cache/pusht" "$cache/datasets"
  [[ -e "$cache/pusht/lewm_object.ckpt" ]] || ln -s "$MODEL" "$cache/pusht/lewm_object.ckpt"
  [[ -e "$cache/datasets/pusht_expert_train.h5" ]] || ln -s "$DATA" "$cache/datasets/pusht_expert_train.h5"
}

run_eval() {
  local gpu=$1 arm=$2 manifest=$3 episodes=$4 compensation=$5 adapter=${6:-}
  local phase=$7
  local cache="$RUN_ROOT/$phase/$arm"
  local result="$cache/pusht/${arm}.npz"
  if [[ -s "$result" ]]; then
    echo "SKIP $phase/$arm"
    return
  fi
  prepare_cache "$cache"
  local args=(
    policy=pusht/lewm cache_dir="$cache" seed="$POLICY_SEED"
    eval.num_eval="$episodes" eval.start_manifest="$manifest"
    eval.save_video=false output.filename="${arm}_results.txt"
    output.structured_filename="${arm}.npz"
    '+world.action_rotation_choices_degrees=[-30.0,30.0]'
    +world.command_compensation_degrees="$compensation"
    +world.command_compensation_warmup_steps="$WARMUP_STEPS"
    +world.response_context_steps="$WARMUP_STEPS"
  )
  if [[ -n "$adapter" ]]; then
    args+=(eval.doppler_response_adapter="$adapter")
  fi
  (
    cd "$EVAL_ROOT"
    CUDA_VISIBLE_DEVICES="$gpu" STABLEWM_HOME="$cache" \
      "$PYTHON" -u eval_object.py "${args[@]}"
  ) > "$RUN_ROOT/logs/${phase}_${arm}.log" 2>&1
  [[ -s "$result" ]] || { echo "missing result $result" >&2; return 1; }
}

wait_batch() {
  local failed=0 pid
  for pid in "$@"; do wait "$pid" || failed=1; done
  (( failed == 0 )) || return 1
}

echo "PHASE 1/4 collect same-start counterfactual groups"
pids=(); slot=0
for angle in "${ANGLES[@]}"; do
  arm=$(arm_name "$angle")
  run_eval "$((GPU_OFFSET + slot))" "$arm" "$RUN_ROOT/manifests/train.npz" \
    "$TRAIN_EPISODES" "$angle" "" collection &
  pids+=("$!"); slot=$((slot + 1))
  if (( slot == GPU_COUNT )); then
    wait_batch "${pids[@]}" || { echo "collection batch failed" >&2; exit 3; }
    pids=(); slot=0
  fi
done
if (( ${#pids[@]} )); then wait_batch "${pids[@]}" || exit 3; fi
run_eval "$GPU_OFFSET" placebo_p00 "$RUN_ROOT/manifests/train.npz" \
  "$TRAIN_EPISODES" 0 "" collection

"$PYTHON" - "$RUN_ROOT/collection" <<'PY'
import sys
from pathlib import Path
import numpy as np
root=Path(sys.argv[1])
def load(arm):
    with np.load(root/arm/'pusht'/f'{arm}.npz', allow_pickle=False) as f:
        return {k:np.asarray(f[k]) for k in f.files}
a,b=load('comp_p00'),load('placebo_p00')
for key in ('selection_indices','episode_successes','episode_scores','episode_response_contexts','episode_hidden_rotation_degrees'):
    exact = key in ('selection_indices','episode_successes','episode_hidden_rotation_degrees')
    same = np.array_equal(a[key],b[key]) if exact else np.allclose(a[key],b[key],atol=1e-6,rtol=0)
    if not same:
        raise SystemExit(f'identical-action placebo failed for {key}')
print('PLACEBO PASS: identical action has identical outcomes and contexts')
PY

echo "PHASE 2/4 train paired and attribution controls"
pids=()
for method in "${METHODS[@]}"; do
  for ((seed=0; seed<TRAIN_SEEDS; seed++)); do
    output="$RUN_ROOT/adapters/${method}_seed${seed}.pt"
    if [[ -s "$output" ]]; then
      echo "SKIP adapter $method seed=$seed"
    else
      train_args=(
        "$PYTHON" -u "$ROOT/train_pusht_heterogeneous_adapter.py"
        --collection "$RUN_ROOT/collection" --output "$output"
        --variant "$method" --seed "$seed"
      )
      if [[ "$DROP_INCOMPLETE_GROUPS" == true ]]; then
        train_args+=(--drop-incomplete-groups)
      fi
      "${train_args[@]}" \
        > "$RUN_ROOT/logs/train_${method}_seed${seed}.log" 2>&1 &
      pids+=("$!")
    fi
  done
done
if (( ${#pids[@]} )); then wait_batch "${pids[@]}" || { echo "training failed" >&2; exit 4; }; fi

echo "PHASE 3/4 evaluate unseen starts without online branching"
pids=(); slot=0
for method in frozen "${METHODS[@]}"; do
  for ((seed=0; seed<TRAIN_SEEDS; seed++)); do
    adapter=""
    [[ "$method" == frozen ]] || adapter="$RUN_ROOT/adapters/${method}_seed${seed}.pt"
    arm="${method}_seed${seed}"
    run_eval "$((GPU_OFFSET + slot))" "$arm" "$RUN_ROOT/manifests/test_seed${seed}.npz" \
      "$TEST_EPISODES" 0 "$adapter" eval &
    pids+=("$!"); slot=$((slot + 1))
    if (( slot == GPU_COUNT )); then
      wait_batch "${pids[@]}" || { echo "evaluation batch failed" >&2; exit 5; }
      pids=(); slot=0
    fi
  done
done
if (( ${#pids[@]} )); then wait_batch "${pids[@]}" || exit 5; fi

echo "PHASE 4/4 summarize paired causal attribution"
"$PYTHON" "$ROOT/summarize_pusht_heterogeneous_closed_loop.py" \
  --run-root "$RUN_ROOT" --output "$RUN_ROOT/summary.json" \
  --seeds "$TRAIN_SEEDS" --manifest-seed "$MANIFEST_SEED" \
  --policy-seed "$POLICY_SEED" --train-episodes "$TRAIN_EPISODES" \
  --test-episodes "$TEST_EPISODES" | tee "$RUN_ROOT/summary.log"
echo "COMPLETE $RUN_ROOT/summary.json"
