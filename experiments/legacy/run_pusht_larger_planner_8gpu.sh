#!/usr/bin/env bash
# Higher-compute CEM baseline on exactly the DOPPLER held-out starts.
set -euo pipefail

ROOT="${PAIRS_WORKSPACE:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)}"
PYTHON=${PYTHON:-$ROOT/envs/lewm-clean/bin/python}
PYTHON="$(command -v -- "$PYTHON")"
EVAL_ROOT=$ROOT/repos/le-wm
SWM_ROOT=$ROOT/repos/stable-worldmodel
MODEL=$ROOT/checkpoints/pusht/lewm_object.ckpt
DATA=$ROOT/data/pusht_expert_train.h5
RUN_NAME=${RUN_NAME:-pusht_larger_planner_v1}
RUN_ROOT=${RUN_ROOT:-$ROOT/runs/$RUN_NAME}
GPU_OFFSET=${GPU_OFFSET:-0}
GPU_COUNT=${GPU_COUNT:-8}
NUM_SAMPLES=${NUM_SAMPLES:-1200}
TOPK=${TOPK:-120}
WARMUP_STEPS=${WARMUP_STEPS:-3}

sources=(
  "$ROOT/runs/pusht_heterogeneous_closed_loop_20261030_v1"
  "$ROOT/runs/pusht_independent_repeat_seed31001"
  "$ROOT/runs/pusht_independent_repeat_seed31002"
)

(( GPU_COUNT >= 1 && GPU_COUNT <= 8 )) || {
  echo 'GPU_COUNT must be in [1,8]' >&2; exit 2;
}
mkdir -p "$RUN_ROOT"/{eval,logs}
export PYTHONPATH="$ROOT:$SWM_ROOT:$EVAL_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export SDL_VIDEODRIVER=dummy MUJOCO_GL=egl WANDB_MODE=offline PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

prepare_cache() {
  local cache=$1
  mkdir -p "$cache/pusht" "$cache/datasets"
  [[ -e "$cache/pusht/lewm_object.ckpt" ]] || ln -s "$MODEL" "$cache/pusht/lewm_object.ckpt"
  [[ -e "$cache/datasets/pusht_expert_train.h5" ]] || ln -s "$DATA" "$cache/datasets/pusht_expert_train.h5"
}
run_eval() {
  local gpu=$1 deployment=$2 seed=$3
  local arm="larger_dep${deployment}_seed${seed}"
  local cache="$RUN_ROOT/eval/$arm"
  local result="$cache/pusht/${arm}.npz"
  [[ -s "$result" ]] && { echo "SKIP $arm"; return; }
  prepare_cache "$cache"
  (cd "$EVAL_ROOT"; CUDA_VISIBLE_DEVICES="$gpu" STABLEWM_HOME="$cache" \
    "$PYTHON" -u eval_object.py policy=pusht/lewm cache_dir="$cache" seed=91041 \
      eval.num_eval=50 eval.start_manifest="${sources[$deployment]}/manifests/test_seed${seed}.npz" \
      eval.save_video=false output.filename="${arm}_results.txt" \
      output.structured_filename="${arm}.npz" \
      solver.num_samples="$NUM_SAMPLES" solver.topk="$TOPK" \
      '+world.action_rotation_choices_degrees=[-30.0,30.0]' \
      +world.command_compensation_degrees=0 \
      +world.command_compensation_warmup_steps="$WARMUP_STEPS" \
      +world.response_context_steps="$WARMUP_STEPS") >"$RUN_ROOT/logs/${arm}.log" 2>&1
  [[ -s "$result" ]]
}
export -f prepare_cache run_eval
export ROOT PYTHON EVAL_ROOT SWM_ROOT MODEL DATA RUN_ROOT NUM_SAMPLES TOPK WARMUP_STEPS

specs=()
for deployment in 0 1 2; do
  for seed in 0 1 2; do specs+=("${deployment}:${seed}"); done
done
for ((offset=0; offset<${#specs[@]}; offset+=GPU_COUNT)); do
  pids=()
  for ((slot=0; slot<GPU_COUNT && offset+slot<${#specs[@]}; slot++)); do
    item=${specs[$((offset+slot))]}
    deployment=${item%%:*}; seed=${item##*:}
    run_eval "$((GPU_OFFSET+slot))" "$deployment" "$seed" & pids+=("$!")
  done
  failed=0; for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
  (( failed == 0 )) || { echo 'larger-planner evaluation failed' >&2; exit 4; }
done

"$PYTHON" "$ROOT/summarize_pusht_larger_planner.py" \
  --run-root "$RUN_ROOT" --sources "${sources[@]}" \
  --num-samples "$NUM_SAMPLES" --output "$RUN_ROOT/summary.json" \
  | tee "$RUN_ROOT/summary.log"
echo "COMPLETE $RUN_ROOT/summary.json"
