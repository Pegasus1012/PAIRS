# Simulation integrations

The portable CPU package is independent of simulator installation. `experiments/legacy/` and the task-specific suites preserve collection, restoration, fitting and rollout logic, with machine paths parameterized.

## World-model integration

```bash
python scripts/setup_external.py
python scripts/prepare_runtime.py \
  --assets ../PAIRS_release_data \
  --checkpoint /path/to/lewm_object.ckpt \
  --dataset /path/to/pusht_expert_train.h5
```

The commands fetch upstream code at the exact commits in `third_party/dependencies.json` and apply the exported local overlays. `prepare_runtime.py` creates a fresh ignored `artifacts/runtime` tree. It does not install historical evaluation outputs as cached new results. It does not start training or evaluation.

The original LE-WM project documents the PushT dataset and model at `https://huggingface.co/quentinll/lewm-pusht` and its Hugging Face collection. The historical object checkpoint is a serialized model object, distinct from a modern weights-only export. Verify the historical checkpoint digest in `configs/base_assets.json`; a weights-only file cannot be silently substituted for the object checkpoint.

Install the simulator and world-model dependencies from their pinned upstream packages in a separate environment. For a fresh PushT collection/evaluation, the prepared original launcher is:

```bash
RUN_NAME=release_new_run GPU_COUNT=1 PYTHON=python \
  bash artifacts/runtime/run_pusht_heterogeneous_closed_loop_6gpu.sh
```

The filename records its historical default worker count; `GPU_COUNT=1` selects a single worker. This is an opt-in GPU workflow and has not been executed as part of assembling the release. Full-predictor training source is under `artifacts/runtime/action_effect_experiments_repair_v2/`; it requires its own regenerated matched latent pool, not the compact policy-head pool.

## Task-specific controllers

`experiments/door/` and `experiments/metaworld/` contain original code/configuration and snapshot wrappers. The runtime preparation copies these into separate work directories and attaches the exported base weights where available.

Historical runtime versions used for replay were RoboSuite `1.4.1` with MuJoCo `3.1.5`, and MetaWorld `2.0.0` with MuJoCo `2.3.7`. They should not be assumed interchangeable or installed into a single forced MuJoCo environment. The original source/configuration explains each controller and its simulator state restoration. A new clean-environment rollout needs an explicit simulator validation before being described as reproduced.

The PushCube controller source uses `PAIRS_BENCH_ROOT` for its benchmark wrappers, defaulting to the prepared `vendor` directory. ManiSkill/SAPIEN rendering additionally depends on the host GPU and graphics-driver runtime.
