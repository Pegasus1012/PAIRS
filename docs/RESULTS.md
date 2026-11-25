# Result-to-artifact map

The fixed manuscript's printed cells are stored separately in `results/paper_reported_numbers.json`. `python -m pairs.evaluation` recomputes archived flags without reading that file.

| Comparison | Recount source | Interpretation |
|---|---|---|
| PushT correspondence | `data/evaluation/pusht/` | Frozen visual LE-WM and paired / Unpaired / Shuffled action heads |
| Controlled adaptation target | `data/evaluation/controlled_predictor/` | `wm_factual` and `wm_paired` update the full predictor; `policy` updates the action head |
| Outcome source | `data/evaluation/outcome_source/` | A separate label-source protocol; keep it separate from adaptation-target figures |
| Cross-planner reuse | `data/evaluation/cjepa/` | Three C-JEPA transfer repeats, fifty episodes per method per repeat |
| Factual policy | `data/evaluation/factual_policy/` | Reward-weighted action-adapter fitting, with its own frozen control; distinct from the factual predictor experiment |
| Candidate count | `data/evaluation/candidate_count/` | All three candidate-count settings and repeats; recompute gains using their actual frozen control |
| Larger CEM | `data/evaluation/larger_planner/` | Complete higher-compute planner evaluation, compared with the correspondence protocol's frozen/paired records |
| Historical PushCube | `data/evaluation/pushcube_controller/` | Delay-sensitive controller experiment, not a verified frozen visual LE-WM evaluation |
| Door | Separate assets `results/door/` | Fixed OSC-pose controller; report both success-once and terminal metrics |
| Drawer / Button | Separate assets `results/metaworld/` | Frozen state BC and scorer controls; retain nominal/shifted and additional control arms |

The recovered PushT paired result and frozen baseline correspond to the 450-episode records. The controlled predictor study is a different evaluation protocol with its own frozen baseline and policy-head control. Their results are not substituted for each other.

Five printed main-table numerical sources are still unmatched to a verified task/method/aggregation combination: PushCube `91.7`, `80.4`, `63.3`; Door `90.1`; Drawer `98.2`. This states missing provenance, not that the printed numbers have been disproved. Some other printed cells match controller or scorer records rather than the predictor/backbone identity in the text; the table above preserves the actual identity.

In the archived candidate-count experiment, gains are relative to a frozen rate of approximately `23.8`, while its printed Before column says `23.3`. The separate C-JEPA transfer baseline is approximately `23.3`. Printed values remain unchanged in the transcription; the release does not force a recount to match a printed value.

Qualitative clips are selected examples, including independently selected starts in some tasks. Their outcomes and selection metadata are included; they do not replace complete evaluation records or establish a matched-start comparison where the selection was independent.
