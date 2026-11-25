# Third-party components

Original PAIRS code is separated from simulator/framework integrations. Inclusion here does not change the license of any upstream code, model or dataset.

| Component | Source | Local evidence |
|---|---|---|
| LE-WM | `https://github.com/lucas-maes/le-wm` | MIT license preserved as `third_party/le-wm.LICENSE`; commit and overlays in `dependencies.json` |
| stable-worldmodel | `https://github.com/galilai-group/stable-worldmodel` | Pinned package metadata declares MIT; authors Lucas Maes, Quentin Le Lidec and Randall Balestriero. No standalone LICENSE file exists in the inspected checkout |
| Task-causal benchmark wrappers | Original task-specific experiment snapshots under `experiments/*/vendor/` | Preserved with actual interfaces; references to external simulator modules retain upstream attribution |
| MetaWorld / RoboSuite / ManiSkill / SAPIEN | Their original benchmark projects and installed runtimes | External dependencies; full environment installations and simulator assets are not bundled |
| Base datasets and model weights | Original LE-WM / benchmark providers | Download or attach separately; code licenses alone do not establish weight/data redistribution terms |

Integration overlays export the current local worktree files against the pinned upstream revisions. Local modifications are identified by source/public checksums and the historical drift report. They are not presented as unmodified upstream implementations.

The local artifact directory includes project adapter weights and available predictor/BC exports for author review. Before an external data-host upload, check the applicable base-weight/data terms for those artifacts. No claim that all third-party material is relicensed under this repository's MIT license is made.

The official [LE-WM PushT model card](https://huggingface.co/quentinll/lewm-pusht) declares MIT. The companion controlled-predictor exports retain the upstream notice in `LEWM_LICENSE` and source attribution in `WEIGHT_SOURCES.json`; the historical base object checkpoint itself is not bundled.
