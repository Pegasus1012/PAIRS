# PAIRS

Research code and archived artifacts for **PAIRS: Causal Adaptation of World Model Agents through Test-time Paired Action Attribution**.

PAIRS compares task outcomes of alternative action branches executed from a shared restored context, then fits a lightweight action adapter. This release separates the portable PushT adapter from simulator integrations and identifies each experiment by its actual execution interface and updated module.

## Quick start: CPU, no simulator or original RGB dataset

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install -e '.[train,test,plot]'
CUDA_VISIBLE_DEVICES='' python scripts/check_environment.py --profile cpu
python scripts/predict_example.py
python -m pairs.train_pusht \
  --collection data/pusht/repeat_0/collection \
  --output outputs/paired_seed0.pt --variant paired --seed 0 \
  --drop-incomplete-groups
python -m pairs.evaluation --output outputs/recount.json
python -m pytest -q
```

Training uses the actual archived command/response features and candidate outcomes. The checkpoint example contains the archived paired head. Offline head training does not run a new closed-loop success evaluation.

## Contents

| Directory | Contents |
|---|---|
| `src/pairs/` | Response features, bounded adapter, original preference training, inference and result aggregation |
| `data/pusht/` | Three complete compact candidate-outcome collections, readiness masks and start manifests |
| `data/evaluation/` | All compact evaluation arrays for the included PushT, predictor, outcome-source, planner-transfer and historical PushCube comparisons |
| `experiments/` | Original task controllers, BC/scorer controls, collection code and controlled predictor training |
| `third_party/` | Exact upstream revisions, integration overlays and available notices |
| `results/` | Export provenance, paper-transcribed cells, and recomputed statistics kept as distinct records |
| `examples/` | One portable, tensor-only adapter checkpoint |
| `scripts/` | External dependency setup, fresh runtime preparation and release validation |

The separate `PAIRS_release_data` directory contains all exported adapter/predictor weights, Door and MetaWorld raw records and traces, BC weights, and selected videos. It is excluded from Git. For a local checkout it can be attached as `artifacts/release_data` or passed using `--assets`:

```bash
python -m pairs.evaluation --assets ../PAIRS_release_data \
  --output outputs/all_archived_results.json
python scripts/validate_release.py --assets ../PAIRS_release_data
```

## Experiment identities and coverage

| Experiment | Execution interface | Included verification path |
|---|---|---|
| PushT paired / Unpaired / Shuffled | Frozen visual LE-WM planner and response-conditioned action head | Offline head training and complete 450-episode per-method recount |
| Controlled PushT predictor study | Same LE-WM, factual or paired-effect predictor objectives, and policy-head control | Training source, fitted weights and 450-episode recount; original latent training cache is absent |
| C-JEPA reuse | Adapter acquired with LE-WM, reused by C-JEPA | Three transfer repeats, 150 episodes per method, and integration sources |
| Historical PushCube | Fixed delay-sensitive controller with action adaptation | Actual controller source and complete archived comparison flags |
| Door | Fixed OSC-pose controller and task-outcome scorer | Collection/training/evaluation source and full raw records |
| Drawer / Button | Frozen state BC and task-outcome scorer | BC source/weights, pairing controls and full raw records |

`Factual` action-policy/scorer controls and factual **predictor** adaptation are separate implementations. `Unpaired` and `Shuffled` are correspondence controls. Names are preserved rather than inferred from equal numerical values. The predictor objectives are paper-inspired instances; this repository does not label controller or scorer runs as official AdaJEPA/Do-JEPA executions.

`results/paper_reported_numbers.json` transcribes the fixed manuscript. Recount commands read per-episode records and never replace missing data with that transcription. See [the result map](RESULTS.md) for verified and unresolved correspondences.

## Simulation workflows

The offline package needs NumPy and, for training/inference, PyTorch. Full rollouts additionally require the upstream world-model stack or the appropriate benchmark runtime. RoboSuite and MetaWorld integrations use different historical MuJoCo versions and should be installed in separate environments.

For detailed environment commands and package/source versions, see [the environment guide](ENVIRONMENT.md).

See [simulation setup](SIMULATION.md), [data fields and provenance](DATA.md), and [release status](STATUS.md). GPU collection/evaluation is not automatically launched by installation or tests.

## Attribution

Original PAIRS code is provided under MIT. Project-generated numeric measurements are offered under CC BY 4.0 as described in [DATA_LICENSE.md](../DATA_LICENSE.md). Third-party software, benchmark assets and base weights retain their respective terms; see [THIRD_PARTY.md](../THIRD_PARTY.md). The release exports project-generated measurements and checkpoints with machine-local metadata redacted. Numeric arrays and tensor values are preserved.

Companion artifact downloads are listed in the [GitHub release](https://github.com/Pegasus1012/PAIRS/releases/tag/v0.1.0).
