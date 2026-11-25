#!/usr/bin/env bash
# Factual-only online update with the same 512 environment-episode budget as
# 64 DOPPLER starts x (7 action branches + 1 placebo branch).
set -euo pipefail

ROOT="${PAIRS_WORKSPACE:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)}"
PYTHON=${PYTHON:-$ROOT/envs/lewm-clean/bin/python}
PYTHON="$(command -v -- "$PYTHON")"
EVAL_ROOT=$ROOT/repos/le-wm
SWM_ROOT=$ROOT/repos/stable-worldmodel
MODEL=$ROOT/checkpoints/pusht/lewm_object.ckpt
DATA=$ROOT/data/pusht_expert_train.h5
SOURCE_RUN=${SOURCE_RUN:?set SOURCE_RUN to one audited DOPPLER deployment}
RUN_NAME=${RUN_NAME:-pusht_factual_same_budget_v1}
RUN_ROOT=${RUN_ROOT:-$ROOT/runs/$RUN_NAME}
GPU_OFFSET=${GPU_OFFSET:-0}
GPU_COUNT=${GPU_COUNT:-8}
MANIFEST_SEED=${MANIFEST_SEED:-71031}
POLICY_SEED=${POLICY_SEED:-71031}
TRAINING_SEED_BASE=${TRAINING_SEED_BASE:-71031}
ROLLOUTS=${ROLLOUTS:-512}
WARMUP_STEPS=${WARMUP_STEPS:-3}
ANGLES=(-45 -30 -15 0 15 30 45)

(( GPU_COUNT >= 1 && GPU_COUNT <= 8 )) || { echo "GPU_COUNT must be in [1,8]" >&2; exit 2; }
for path in "$PYTHON" "$MODEL" "$DATA" "$SOURCE_RUN/manifests/train.npz"; do
  [[ -e "$path" ]] || { echo "missing required artifact: $path" >&2; exit 2; }
done
mkdir -p "$RUN_ROOT"/{manifests,collection,adapters,eval,logs}
export PYTHONPATH="$ROOT:$SWM_ROOT:$EVAL_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export SDL_VIDEODRIVER=dummy MUJOCO_GL=egl WANDB_MODE=offline PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

mapfile -t EXCLUDES < <(find "$SOURCE_RUN/manifests" -maxdepth 1 -name '*.npz' -type f | sort)
if [[ ! -s "$RUN_ROOT/manifests/master/train.npz" ]]; then
  "$PYTHON" "$ROOT/make_pusht_heterogeneous_manifests.py" \
    --dataset "$DATA" --output-dir "$RUN_ROOT/manifests/master" \
    --train-size "$ROLLOUTS" --test-size 2 --test-splits 1 \
    --seed "$MANIFEST_SEED" --exclude-manifests "${EXCLUDES[@]}"
fi
if [[ ! -s "$RUN_ROOT/manifests/arms/assignment.npz" ]]; then
  "$PYTHON" "$ROOT/pusht_factual_collection_io.py" split \
    --source "$RUN_ROOT/manifests/master/train.npz" \
    --output-dir "$RUN_ROOT/manifests/arms" \
    --total-rollouts "$ROLLOUTS" --seed "$MANIFEST_SEED"
fi

arm_name() { local x=$1; if ((x<0)); then printf 'comp_m%02d' "$((-x))"; else printf 'comp_p%02d' "$x"; fi; }
prepare_cache() {
  local cache=$1; mkdir -p "$cache/pusht" "$cache/datasets"
  [[ -e "$cache/pusht/lewm_object.ckpt" ]] || ln -s "$MODEL" "$cache/pusht/lewm_object.ckpt"
  [[ -e "$cache/datasets/pusht_expert_train.h5" ]] || ln -s "$DATA" "$cache/datasets/pusht_expert_train.h5"
}
run_eval() {
  local gpu=$1 arm=$2 manifest=$3 episodes=$4 adapter=${5:-}
  local cache="$RUN_ROOT/eval/$arm"
  local result="$cache/pusht/${arm}.npz"
  [[ -s "$result" ]] && { echo "SKIP $arm"; return; }
  prepare_cache "$cache"
  local args=(policy=pusht/lewm cache_dir="$cache" seed="$POLICY_SEED"
    eval.num_eval="$episodes" eval.start_manifest="$manifest" eval.save_video=false
    output.filename="${arm}_results.txt" output.structured_filename="${arm}.npz"
    '+world.action_rotation_choices_degrees=[-30.0,30.0]'
    +world.command_compensation_degrees=0
    +world.command_compensation_warmup_steps="$WARMUP_STEPS"
    +world.response_context_steps="$WARMUP_STEPS")
  [[ -z "$adapter" ]] || args+=(eval.doppler_response_adapter="$adapter")
  (cd "$EVAL_ROOT"; CUDA_VISIBLE_DEVICES="$gpu" STABLEWM_HOME="$cache" \
    "$PYTHON" -u eval_object.py "${args[@]}") >"$RUN_ROOT/logs/${arm}.log" 2>&1
  [[ -s "$result" ]]
}

echo 'PHASE 1/4 factual exploration: 512 unique starts, one action per start'
for ((offset=0; offset<${#ANGLES[@]}; offset+=GPU_COUNT)); do
  pids=()
  for ((slot=0; slot<GPU_COUNT && offset+slot<${#ANGLES[@]}; slot++)); do
    angle=${ANGLES[$((offset+slot))]}
    arm=$(arm_name "$angle")
    manifest="$RUN_ROOT/manifests/arms/${arm}.npz"
    episodes=$("$PYTHON" -c 'import numpy as np,sys; print(len(np.load(sys.argv[1])["selection_indices"]))' "$manifest")
    cache="$RUN_ROOT/collection/$arm"; prepare_cache "$cache"
    result="$cache/pusht/${arm}.npz"
    if [[ ! -s "$result" ]]; then
      (cd "$EVAL_ROOT"; CUDA_VISIBLE_DEVICES="$((GPU_OFFSET+slot))" STABLEWM_HOME="$cache" \
        "$PYTHON" -u eval_object.py policy=pusht/lewm cache_dir="$cache" seed="$POLICY_SEED" \
        eval.num_eval="$episodes" eval.start_manifest="$manifest" eval.save_video=false \
        output.filename="${arm}_results.txt" output.structured_filename="${arm}.npz" \
        '+world.action_rotation_choices_degrees=[-30.0,30.0]' \
        +world.command_compensation_degrees="$angle" \
        +world.command_compensation_warmup_steps="$WARMUP_STEPS" \
        +world.response_context_steps="$WARMUP_STEPS") >"$RUN_ROOT/logs/collect_${arm}.log" 2>&1 &
      pids+=("$!")
    fi
  done
  failed=0; for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
  (( failed == 0 )) || { echo 'factual collection failed' >&2; exit 3; }
done

"$PYTHON" "$ROOT/pusht_factual_collection_io.py" merge \
  --input-dir "$RUN_ROOT/collection" --output "$RUN_ROOT/collection/factual.npz" \
  --expected-rollouts "$ROLLOUTS"

echo 'PHASE 2/4 train factual-only adapters'
for seed in 0 1 2; do
  output="$RUN_ROOT/adapters/factual_seed${seed}.pt"
  [[ -s "$output" ]] || "$PYTHON" "$ROOT/train_pusht_factual_adapter.py" \
    --collection "$RUN_ROOT/collection/factual.npz" --output "$output" \
    --seed "$((TRAINING_SEED_BASE+seed))" >"$RUN_ROOT/logs/train_seed${seed}.log" 2>&1
done

echo 'PHASE 3/4 evaluate on the exact DOPPLER held-out manifests'
eval_methods=()
for seed in 0 1 2; do
  for method in frozen factual; do
    eval_methods+=("${seed}:${method}")
  done
done
for ((offset=0; offset<${#eval_methods[@]}; offset+=GPU_COUNT)); do
  pids=()
  for ((slot=0; slot<GPU_COUNT && offset+slot<${#eval_methods[@]}; slot++)); do
    item=${eval_methods[$((offset+slot))]}
    seed=${item%%:*}; method=${item##*:}
    manifest="$SOURCE_RUN/manifests/test_seed${seed}.npz"
    adapter=""; [[ "$method" == frozen ]] || adapter="$RUN_ROOT/adapters/factual_seed${seed}.pt"
    run_eval "$((GPU_OFFSET+slot))" "${method}_seed${seed}" "$manifest" 50 "$adapter" &
    pids+=("$!")
  done
  failed=0; for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
  (( failed == 0 )) || { echo 'factual held-out evaluation failed' >&2; exit 4; }
done

echo 'PHASE 4/4 summarize'
"$PYTHON" "$ROOT/summarize_pusht_factual_same_budget.py" \
  --run-root "$RUN_ROOT" --source-run "$SOURCE_RUN" \
  --rollouts "$ROLLOUTS" --output "$RUN_ROOT/summary.json" \
  | tee "$RUN_ROOT/summary.log"
echo "COMPLETE $RUN_ROOT/summary.json"
