# Data and checkpoint exports

## Compact PushT collections

`data/pusht/repeat_*/collection/comp_*/pusht/*.npz` stores the original candidate outcomes and response features for each collection. Seven action-correction candidates and the zero-correction placebo are retained. The recorded candidate magnitudes are `[-45, -30, -15, 0, 15, 30, 45]` degrees.

Important fields include `selection_indices`, `episode_response_contexts`, `episode_response_context_ready`, `episode_successes`, `episode_scores`, and the original seeds/condition identifiers. The three collections contain 64, 62 and 64 complete response contexts. Unready rows remain in the exports and are removed only by the declared training option. Hidden condition values are audit fields and are not adapter inputs.

The response vector contains three steps of observed two-dimensional commands and displacements, twelve values in total. The feature expansion produces thirty values. Outcome utility is `2 * success + peak_overlap`; relative bins preserve ties. Contexts are separated before fitting normalization and selecting the validation checkpoint.

These compact collections are sufficient for the released policy-head training. They do not contain every RGB image, full physical snapshot, or cached latent trajectory needed by every other experiment.

`data/factual_policy/` additionally preserves the independent factual-policy acquisition arrays and start manifests. Candidate-count and larger-search evaluation arrays retain their original run identifiers. They are separate experiments, not extra rows appended to a different protocol's evaluation set.

## Evaluation arrays

Every compact evaluation file retains all of its per-episode flags, not only displayed successful examples. Collections, repeats and evaluation splits retain their identifiers. Standard flags are `episode_successes` (or historical `successes`), with aligned start identifiers and available context fields.

PushT correspondence and controlled-predictor protocols each contain 450 episodes per included method. C-JEPA transfer contains 150 episodes per method. The collector labels `paired`, `factual`, `unpaired`, and `shuffled` retain their recorded meanings; the exporter does not reassign method names.

## Separate data directory

`PAIRS_release_data/checkpoints/` contains 27 PushT policy heads, controlled predictor and policy weights, and available task-specific BC weights. `results/door` and `results/metaworld` contain complete acquisition/evaluation records and recorded traces for the exported suites, including additional controls. `videos/` contains selected qualitative examples and their selection manifest.

Controller JSON records retain both `success` (attained within the horizon) and `terminal_success` (final-step flag). The recount tool reports both. Goal reference pictures in qualitative material do not introduce a new evaluation target.

The controlled predictor v7 training logs reference an original `collection` directory that is no longer present. That latent/action-embedding cache is not replaced with a different version's pool. Existing predictor weights and evaluation arrays are released independently of that missing cache.

## Export transformations

Numeric NPZ arrays are copied without changing values. JSON metadata has machine-specific paths replaced with symbolic identifiers. Tensor checkpoints are exported as tensor-only payloads: NumPy normalization arrays become tensors with identical dtype and values, and embedded metadata paths are redacted. Original and public-file SHA256 digests are recorded in `results/export_provenance.json`; file hashes may differ because of serialization and metadata redaction.

Project-generated measurements accompany the research code. Underlying third-party datasets, rendered assets and pretrained base models retain their original terms; this repository's code license does not relicense those sources. Base RGB datasets and frozen third-party checkpoints are obtained from their original providers rather than copied into Git.

## Download the companion artifacts

From a new checkout, download and unpack the release beside the code repository:

```bash
curl -L --fail -o ../PAIRS_release_data_v0.1.0.tar.gz \
  https://github.com/Pegasus1012/PAIRS/releases/download/v0.1.0/PAIRS_release_data_v0.1.0.tar.gz
tar -xzf ../PAIRS_release_data_v0.1.0.tar.gz -C ..
python -m pairs.evaluation --assets ../PAIRS_release_data --output outputs/all_archived_results.json
```

The archive SHA256 is recorded in `results/release.json` and the release checksum file.
