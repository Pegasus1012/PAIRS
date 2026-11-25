#!/usr/bin/env bash
set -euo pipefail

ROOT="${PAIRS_WORKSPACE:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)}"
: "${CJEPA:?Set CJEPA to the compatible C-JEPA integration checkout}"
: "${CJEPA_SOURCE:?Set CJEPA_SOURCE to the corresponding continuous-mask source checkout}"
: "${REPRO:?Set REPRO to the compatible C-JEPA reproduction dependencies}"
: "${CJEPA_CHECKPOINT:?Set CJEPA_CHECKPOINT to the historical serialized object checkpoint}"
PYTHON="${PYTHON:-python}"
PYTHON="$(command -v -- "$PYTHON")"
EVAL_ROOT="$ROOT/repos/le-wm"
SWM_ROOT="$ROOT/repos/stable-worldmodel"
MODEL="$CJEPA_CHECKPOINT"
DATA="$ROOT/data/pusht_expert_train.h5"
SOURCE_RUN=${SOURCE_RUN:-$ROOT/runs/pusht_heterogeneous_closed_loop_20261030_v1}
RUN_NAME=${RUN_NAME:-cjepa_doppler_heterogeneous_20261030_v1}
RUN_ROOT=${RUN_ROOT:-$ROOT/runs/$RUN_NAME}
GPU_COUNT=${GPU_COUNT:-6}
TEST_SPLITS=${TEST_SPLITS:-3}
TEST_EPISODES=${TEST_EPISODES:-50}
CHUNK_SIZE=${CHUNK_SIZE:-10}
WARMUP_STEPS=${WARMUP_STEPS:-3}
LEGACY_DINOWM="$REPRO/vendor/stable-worldmodel-221ac820a1adea75bed99df45ab592bb5f42306c/stable_worldmodel/wm/dinowm.py"
THIRD_PARTY_ROOT="$CJEPA/src/third_party"
VIDEOSAUR_ROOT="$THIRD_PARTY_ROOT/videosaur"
LOCAL_MODEL=${LOCAL_MODEL:-${TMPDIR:-/tmp}/doppler_cjepa_official_object.ckpt}

if (( GPU_COUNT < 1 || GPU_COUNT > 8 )); then
  echo "GPU_COUNT must be in [1,8]" >&2
  exit 2
fi
for path in "$PYTHON" "$MODEL" "$DATA" "$LEGACY_DINOWM" "$VIDEOSAUR_ROOT"; do
  [[ -e "$path" ]] || { echo "missing required artifact: $path" >&2; exit 2; }
done
mkdir -p "$RUN_ROOT"/{eval,eval_chunks,logs,manifests}

# torch.load on the historical serialized model performs many small reads.
# Stage it once on node-local storage instead of making every evaluation worker
# independently deserialize it from GPFS.
if [[ ! -s "$LOCAL_MODEL" ]] || [[ $(stat -c %s "$LOCAL_MODEL") != $(stat -c %s "$MODEL") ]]; then
  staged="${LOCAL_MODEL}.tmp.$$"
  cp "$MODEL" "$staged"
  mv "$staged" "$LOCAL_MODEL"
fi
MODEL="$LOCAL_MODEL"

# Keep the current Stable-WorldModel first.  C-JEPA paths supply only the
# historical checkpoint classes and VideoSAUR encoder used by torch.load.
export PYTHONPATH="$ROOT:$SWM_ROOT:$EVAL_ROOT:$CJEPA/compat:$CJEPA:$CJEPA/src:$THIRD_PARTY_ROOT:$CJEPA_SOURCE/src/third_party/stable-pretraining${PYTHONPATH:+:$PYTHONPATH}"
export SDL_VIDEODRIVER=dummy MUJOCO_GL=egl WANDB_MODE=offline PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1} MKL_NUM_THREADS=${MKL_NUM_THREADS:-1}

prepare_cache() {
  local cache=$1
  mkdir -p "$cache/pusht" "$cache/datasets"
  [[ -e "$cache/pusht/cjepa_official_object.ckpt" ]] || ln -s "$MODEL" "$cache/pusht/cjepa_official_object.ckpt"
  [[ -e "$cache/datasets/pusht_expert_train.h5" ]] || ln -s "$DATA" "$cache/datasets/pusht_expert_train.h5"
}

result_complete() {
  local result=$1 expected=$2
  "$PYTHON" - "$result" "$expected" <<'PY' >/dev/null 2>&1
import sys
from pathlib import Path
import numpy as np
path, expected = Path(sys.argv[1]), int(sys.argv[2])
if not path.is_file() or path.stat().st_size == 0:
    raise SystemExit(1)
try:
    with np.load(path, allow_pickle=False) as result:
        successes = np.asarray(result["episode_successes"])
        indices = np.asarray(result["selection_indices"])
except Exception:
    raise SystemExit(1)
raise SystemExit(0 if len(successes) == expected and len(indices) == expected else 1)
PY
}

run_eval_chunk() {
  local gpu=$1 arm=$2 seed=$3 chunk_id=$4 manifest=$5 episodes=$6
  local tag="${arm}_seed${seed}_chunk${chunk_id}"
  local cache="$RUN_ROOT/eval_chunks/$tag"
  local result="$cache/pusht/${tag}.npz"
  if result_complete "$result" "$episodes"; then echo "SKIP $tag"; return; fi
  prepare_cache "$cache"
  local args=(
    policy=pusht/cjepa_official cache_dir="$cache" seed=20261030
    eval.num_eval="$episodes"
    eval.start_manifest="$manifest"
    eval.save_video=false
    output.filename="${tag}_results.txt"
    output.structured_filename="${tag}.npz"
    +eval.cjepa_compat=true
    +eval.cjepa_legacy_dinowm="$LEGACY_DINOWM"
    '+world.action_rotation_choices_degrees=[-30.0,30.0]'
    +world.command_compensation_degrees=0
    +world.command_compensation_warmup_steps="$WARMUP_STEPS"
    +world.response_context_steps="$WARMUP_STEPS"
  )
  if [[ "$arm" == doppler ]]; then
    args+=(eval.doppler_response_adapter="$SOURCE_RUN/adapters/paired_seed${seed}.pt")
  fi
  (
    cd "$EVAL_ROOT"
    CUDA_VISIBLE_DEVICES="$gpu" STABLEWM_HOME="$cache" \
      "$PYTHON" -u eval_object.py "${args[@]}"
  ) > "$RUN_ROOT/logs/${tag}.log" 2>&1
  result_complete "$result" "$episodes" || {
    echo "missing or incomplete result $result" >&2
    return 1
  }
}

if (( CHUNK_SIZE < 1 )); then
  echo "CHUNK_SIZE must be positive" >&2
  exit 2
fi
for ((seed=0; seed<TEST_SPLITS; seed++)); do
  "$PYTHON" "$ROOT/pusht_chunked_eval_io.py" split \
    --source "$SOURCE_RUN/manifests/test_seed${seed}.npz" \
    --output-dir "$RUN_ROOT/manifests/test_seed${seed}" \
    --chunk-size "$CHUNK_SIZE"
done

echo "Evaluate official C-JEPA checkpoint and C-JEPA+DOPPLER in resumable chunks"
pids=(); slot=0
for arm in frozen doppler; do
  for ((seed=0; seed<TEST_SPLITS; seed++)); do
    for manifest in "$RUN_ROOT/manifests/test_seed${seed}"/chunk_*.npz; do
      chunk_id=$(basename "$manifest" .npz | sed 's/^chunk_//')
      episodes=$("$PYTHON" -c 'import numpy as np,sys; print(len(np.load(sys.argv[1])["selection_indices"]))' "$manifest")
      run_eval_chunk "$slot" "$arm" "$seed" "$chunk_id" "$manifest" "$episodes" &
      pids+=("$!")
      slot=$((slot + 1))
      if (( slot == GPU_COUNT )); then
        failed=0
        for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
        (( failed == 0 )) || exit 3
        pids=(); slot=0
      fi
    done
  done
done
if (( ${#pids[@]} )); then
  failed=0
  for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
  (( failed == 0 )) || exit 3
fi

for arm in frozen doppler; do
  for ((seed=0; seed<TEST_SPLITS; seed++)); do
    chunks=()
    for manifest in "$RUN_ROOT/manifests/test_seed${seed}"/chunk_*.npz; do
      chunk_id=$(basename "$manifest" .npz | sed 's/^chunk_//')
      chunks+=("$RUN_ROOT/eval_chunks/${arm}_seed${seed}_chunk${chunk_id}/pusht/${arm}_seed${seed}_chunk${chunk_id}.npz")
    done
    "$PYTHON" "$ROOT/pusht_chunked_eval_io.py" merge \
      --chunks "${chunks[@]}" \
      --output "$RUN_ROOT/eval/${arm}_seed${seed}/pusht/${arm}_seed${seed}.npz"
  done
done

"$PYTHON" "$ROOT/summarize_cjepa_doppler_heterogeneous.py" \
  --run-root "$RUN_ROOT" --seeds "$TEST_SPLITS" \
  --output "$RUN_ROOT/summary.json" | tee "$RUN_ROOT/summary.log"
echo "COMPLETE $RUN_ROOT/summary.json"
