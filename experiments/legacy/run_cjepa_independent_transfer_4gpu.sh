#!/usr/bin/env bash
# Evaluate one independently collected DOPPLER adapter per deployment on C-JEPA.
set -euo pipefail

ROOT="${PAIRS_WORKSPACE:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)}"
GPU_OFFSET=${GPU_OFFSET:-0}
GPU_COUNT=${GPU_COUNT:-4}
RUN_PREFIX=${RUN_PREFIX:-cjepa_doppler_independent_transfer_v1}

(( GPU_COUNT >= 1 && GPU_COUNT <= 8 )) || { echo 'GPU_COUNT must be in [1,8]' >&2; exit 2; }

sources=(
  "$ROOT/runs/pusht_heterogeneous_closed_loop_20261030_v1"
  "$ROOT/runs/pusht_independent_repeat_seed31001"
  "$ROOT/runs/pusht_independent_repeat_seed31002"
)
runs=()
for deployment in 0 1 2; do
  run_root="$ROOT/runs/${RUN_PREFIX}_dep${deployment}"
  runs+=("$run_root")
  echo "C-JEPA INDEPENDENT TRANSFER $((deployment + 1))/3"
  SOURCE_RUN="${sources[$deployment]}" RUN_ROOT="$run_root" \
    RUN_NAME="${RUN_PREFIX}_dep${deployment}" TEST_SPLITS=1 TEST_EPISODES=50 \
    GPU_OFFSET="$GPU_OFFSET" GPU_COUNT="$GPU_COUNT" CHUNK_SIZE=10 \
    bash "$ROOT/run_cjepa_doppler_heterogeneous_6gpu.sh"
done

aggregate="$ROOT/runs/${RUN_PREFIX}_aggregate/aggregate.json"
"${PYTHON:-python}" "$ROOT/aggregate_cjepa_independent_transfer.py" \
  --runs "${runs[@]}" --output "$aggregate" | tee "${aggregate%.json}.log"
echo "COMPLETE $aggregate"
