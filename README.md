# PAIRS

Code and experiment artifacts for **PAIRS: Causal Adaptation of World Model Agents through Test-time Paired Action Attribution**.

PAIRS learns reusable action corrections from paired task outcomes while keeping the base agent fixed.

## Installation

Use Python 3.10 and run from the repository root:

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install -e '.[train,test]'
```

## Quick start

Run inference, train a PushT adapter, and recompute archived evaluation statistics on CPU:

```bash
python scripts/predict_example.py
python -m pairs.train_pusht \
  --collection data/pusht/repeat_0/collection \
  --output outputs/paired_seed0.pt --variant paired --seed 0 \
  --drop-incomplete-groups
python -m pairs.evaluation --output outputs/recount.json
```

Compact paired data and evaluation arrays are included in `data/`. Additional weights, traces and videos are provided in the [companion data release](https://github.com/Pegasus1012/PAIRS/releases/tag/v0.1.0).

## Documentation

- [Environment setup](docs/ENVIRONMENT.md)
- [Simulation and collection](docs/SIMULATION.md)
- [Data and checkpoints](docs/DATA.md)
- [Experiment coverage and reproduction status](docs/RELEASE_GUIDE.md)
- [Supplement-to-code map and numerical checks](docs/SUPPLEMENT.md)

## License and citation

Original code: [MIT](LICENSE). Numeric experiment data: [CC BY 4.0](DATA_LICENSE.md). See [third-party notices](THIRD_PARTY.md) and [citation metadata](CITATION.cff).
