# Environment setup

Run commands from the repository root. The CPU workflow and simulation integrations use separate environments.

## CPU workflow

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install -e '.[train,test,plot]'
CUDA_VISIBLE_DEVICES='' python scripts/check_environment.py --profile cpu
```

Run the example, train an adapter, recount results, and check the exported files:

```bash
python scripts/predict_example.py
python -m pairs.train_pusht \
  --collection data/pusht/repeat_0/collection \
  --output outputs/paired_seed0.pt --variant paired --seed 0 \
  --drop-incomplete-groups
python -m pairs.evaluation --output outputs/recount.json
python -m pytest -q
python scripts/validate_release.py --repository-only
python scripts/plot_figure_s1.py
```

These commands use the included response features, candidate outcomes and evaluation arrays. The original RGB training dataset is needed for simulator collection, not for this offline workflow. The locally checked package versions are recorded in `configs/local_cpu_runtime.json`.

## Additional data and weights

Place the companion asset directory alongside the repository, or supply its location explicitly:

```bash
python -m pairs.evaluation --assets ../PAIRS_release_data \
  --output outputs/all_archived_results.json
python scripts/validate_release.py --assets ../PAIRS_release_data
```

See [DATA.md](DATA.md) for fields, checkpoints and export provenance.

## PushT simulation

In a separate Python 3.10 environment, fetch the pinned upstream revisions and install their dependencies:

```bash
python scripts/setup_external.py
python -m pip install --upgrade pip setuptools wheel
python -m pip install -e './external/stable-worldmodel[format,train]'
python -m pip install -r requirements/pusht.txt
```

The pinned LE-WM source is added to the search path by the prepared scripts; it has no installable `pyproject.toml` or `setup.py`.

Attach the historical object checkpoint and original HDF5 dataset:

```bash
python scripts/prepare_runtime.py \
  --assets ../PAIRS_release_data \
  --checkpoint /path/to/lewm_object.ckpt \
  --dataset /path/to/pusht_expert_train.h5
python scripts/check_environment.py --profile pusht
```

Replace `/path/to/...` with the actual files. Expected asset information is in `configs/base_assets.json`. Collection commands are in [SIMULATION.md](SIMULATION.md).

## Other simulator environments

Use one environment per runtime:

| Tasks | Dependency file | Recorded simulator |
|---|---|---|
| Door | `requirements/door.txt` | RoboSuite 1.4.1, MuJoCo 3.1.5 |
| Drawer / Button | `requirements/metaworld.txt` | Pinned MetaWorld V2 commit, MuJoCo 2.3.7 |
| PushCube | `requirements/pushcube.txt` | Pinned ManiSkill commit, SAPIEN 3.0.0b1 |

For example:

```bash
python3.10 -m venv .venv-metaworld
source .venv-metaworld/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements/metaworld.txt
```

The native task scripts also require PyTorch. The historical environments used `2.6.0.dev20241112`; its wheel availability is not assumed. Recover the original build or record a compatible build for a new run. Exact recorded versions and VCS commits are in `configs/simulator_runtime_versions.json`.

Keep the native task environments separate from the offline package: the archived MetaWorld NumPy version differs from the offline package's dependency range. Check each environment after installation:

```bash
python scripts/check_environment.py --profile metaworld
# Other profiles: door, pushcube, pusht.
# Add --strict-versions to require recorded package versions.
```

The checker tests imports and versions, without resetting or rendering a simulator. CPU workflows were checked locally; fresh GPU simulator installations and complete new rollouts have not all been validated. See [STATUS.md](STATUS.md) for the remaining reproduction boundaries.
