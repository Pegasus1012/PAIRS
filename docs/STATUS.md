# Release status

This release includes the checked CPU workflow, archived results and simulator integration sources. Verification coverage is recorded below.

CPU tests and result recount outputs are recorded in `results/local_validation.json` when checks finish. These checks cover archived data completeness, matched candidate groups, tie handling, tensor-only checkpoint inference, offline training and metadata integrity. They do not stand in for GPU simulator evaluations.

Remaining reproducibility boundaries:

1. Original controlled predictor v7 latent collection/pilot caches are absent. Model weights and all compact evaluations are available; from-cache retraining is not currently verified.
2. Several currently installed simulator/planner sources differ from the historical protocol lock. Their expected/current hashes and upstream revisions are indexed separately. Present-day overlays are not claimed to be the exact historical run snapshot.
3. Some printed main-table cells and baseline identities remain unmatched; see `RESULTS.md`.
4. Base datasets, upstream checkpoints, simulator assets and third-party source retain their own distribution terms. Included notices and license metadata identify the available local evidence. No unspecified data-host URL or invented model source is supplied.

These boundaries do not prevent using the released compact paired data to train and inspect the PAIRS action adapter, or recomputing the archived evaluation statistics.
