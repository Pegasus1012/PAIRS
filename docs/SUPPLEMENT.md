# Supplement-to-code map

This map identifies the implementations and archived data used by the supplementary analyses. It does not assign predictor identities to controller runs or infer provenance from matching numbers. The archived v0.1.0 data and experiment implementations are unchanged.

## Analyses and figures

| Supplement item | Released source | Check |
|---|---|---|
| A: paired preferences and action ranking | `src/pairs/train_pusht.py`: `relative_bins`, `comparisons`, `objective` | Ties do not create strict preferences; the conditional theorem concerns measured candidates, not adapter generalization |
| Figure S1(a): correspondence repeats | `data/evaluation/pusht/` | Three collection repeats, 150 evaluations per repeat and method |
| Figure S1(b): C-JEPA reuse | `data/evaluation/cjepa/` | Three repeats, 50 evaluations per repeat and method; no adapter retraining |
| B.2: preferences when every candidate fails | `data/pusht/repeat_*/collection/` and `relative_bins` | Retained contexts 64/62/64; all-fail contexts 8/9/12; contexts with strict pairs 7/8/8 |
| B.3: larger planning search | `data/evaluation/larger_planner/` and `data/evaluation/pusht/` | The same source starts, start steps and hidden rotations; frozen 107/450, larger search 123/450, paired 243/450 |
| Controlled predictor objectives | `experiments/legacy/action_effect_experiments_repair_v2/train_fullwm.py` | Full predictor updates; factual transition MSE, optionally plus matched first-block effect MSE; original latent training cache is not bundled |
| Figure S2 and five videos | Companion release `videos/video_manifest.json` and task implementations below | Selected qualitative executions; some methods use independently selected contexts |

Run the numerical appendix checks from the repository root:

```bash
python scripts/check_supplement.py
python scripts/plot_figure_s1.py
```

The plotting script uses a portable serif font by default. To use the manuscript font, install Times New Roman separately and pass `--font 'Times New Roman'`. This does not change plotted values. Sample standard deviations are computed across collection repeats with `ddof=1`; fitting seeds and episodes are separate units.

## Actual execution and update interfaces

| Task/study | Base interface | Adapted module and labels |
|---|---|---|
| Reference PushT correspondence | Frozen visual LE-WM | Bounded action head: Paired, Unpaired and Shuffled |
| Controlled PushT predictor study | Same visual LE-WM | `wm_factual`: predictor transition MSE; `wm_paired`: predictor transition plus effect MSE; `policy`: action-head control |
| PushT factual-policy experiment | Visual LE-WM with its own matched frozen arm | Action-policy fitting; distinct from `wm_factual` |
| Released PushCube controller experiment | Fixed delay-sensitive controller | Action adaptation; `experiments/legacy/pushcube_doppler_closed_loop.py` |
| Released Door controller experiment | Fixed OSC-pose controller | Task-outcome scorer; `experiments/door/code/` |
| Released Drawer/Button experiments | Frozen state BC | Task-outcome scorer; `experiments/metaworld/code/` |

`Factual adaptation` in the qualitative examples denotes an action-policy/scorer control. `Unpaired` and `Shuffled` change outcome correspondence. Neither label identifies a predictor-adaptation method. The controlled predictor objectives are the AdaJEPA-style/Do-JEPA-style instances described in the supplement.

## Reference PushT adapter settings

`src/pairs/core.py` constructs 30 features from three command/displacement pairs. The head is a 30–64–64–1 MLP with LayerNorm and SiLU, and a scaled tanh output bounded to ±60 degrees. Candidate corrections are −45, −30, −15, 0, 15, 30 and 45 degrees. The pair score uses a 15-degree distance scale.

`src/pairs/train_pusht.py` uses utility `2 * success + peak_overlap`, three relative-rank bins with tie handling, context-balanced softplus pair loss, AdamW at 0.003, weight decay 0.0001 and correction penalty 0.002. The reference defaults use full-context batches, a 75/25 context split, at most 800 epochs and patience 100. The controlled policy arm uses success-only preferences. Saved checkpoint metadata specifies each run's actual settings.

The predictor fitting code freezes the visual/action encoders and prediction projection, updates the full predictor with AdamW at 0.00005 and weight decay 0.0001, uses batches of at most eight contexts, clips gradient norm at 1.0, and selects a validation checkpoint within 200 epochs with patience 40.

## Metrics and scope

The controller recount exposes `success_once` and `success_terminal` separately. `success_once` means the benchmark flag was attained at least once during the rollout; `success_terminal` is the final-step flag. Video badges use success attained within the displayed trajectory. These definitions can yield different rates.

Video labels are Frozen, Factual adaptation, Unpaired, Shuffled and PAIRS (Ours). Recorded cases and their selection conditions are preserved in the companion manifest. Selected clips do not estimate aggregate success or establish matched starts where contexts differ.

The released arrays support the checks above. They do not resolve the main-table provenance and method-identity questions documented in [RESULTS.md](RESULTS.md). Offline training, archived-result recounts and new simulator evaluations remain distinct operations.
