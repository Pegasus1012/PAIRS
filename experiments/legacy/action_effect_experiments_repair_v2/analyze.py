"""Direct effect-error audit versus shift; short-horizon, decision-time only."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from protocol import ANGLES, arm, bootstrap_mean_ci, load_npz, ranking_metrics, write_json


def audit_collection(collection):
    outcomes, traces = [], []
    for angle in ANGLES:
        tag = arm(angle)
        outcomes.append(load_npz(collection / tag / "pusht" / f"{tag}.npz"))
        traces.append(load_npz(collection / tag / "trace.npz"))
    ref = ANGLES.index(0)
    for row, trace in zip(outcomes, traces):
        for key in ("selection_indices", "seeds", "episode_hidden_rotation_degrees"):
            if not np.array_equal(row[key], outcomes[ref][key]):
                raise ValueError(f"unmatched {key}")
        if not np.allclose(trace["z"][:, :4], traces[ref]["z"][:, :4], atol=1e-6, rtol=0):
            raise ValueError("prefix differs across candidates")
        if not np.array_equal(trace["block_times"], traces[ref]["block_times"]):
            raise ValueError("block boundaries differ")
        if not np.allclose(trace["context"], traces[ref]["context"], atol=1e-6, rtol=0):
            raise ValueError("observable response contexts differ")
        if not np.array_equal(trace["ready"], traces[ref]["ready"]):
            raise ValueError("response readiness differs across candidates")
        if not np.allclose(trace["goal_z"], traces[ref]["goal_z"], atol=1e-6, rtol=0):
            raise ValueError("goal encodings differ across candidates")
    placebo = load_npz(collection / "placebo_p00/pusht/placebo_p00.npz")
    for key in ("selection_indices", "episode_successes", "episode_scores", "episode_response_contexts"):
        if not np.array_equal(placebo[key], outcomes[ref][key]):
            raise ValueError(f"placebo mismatch: {key}")
    placebo_trace = load_npz(collection / "placebo_p00/trace.npz")
    if not np.allclose(placebo_trace["z"], traces[ref]["z"], atol=1e-6, rtol=0):
        raise ValueError("identical-action placebo latent trajectory mismatch")
    # Exclusion depends on prefix completion, survival and precommitted command
    # agreement, not on the sign of the model's error or a preferred winner.
    ready = np.stack([t["ready"].astype(bool) for t in traces]).all(0)
    survival = np.stack([t["block_valid"][:, 0] for t in traces]).all(0)
    fixed_plan = np.stack([t["decision_commands_match"] for t in traces]).all(0)
    if (ready & survival & ~fixed_plan).any():
        raise ValueError("complete first block differs from decision-time commands")
    keep = ready & survival & fixed_plan
    if not keep.any():
        raise ValueError("no matched, completed first blocks; report this failure")
    pred = np.stack([t["base_prediction"][:, 0] for t in traces], 1)[keep]
    actual = np.stack([t["z"][:, 8] for t in traces], 1)[keep]
    pred_delta = pred - pred[:, ref:ref+1]
    actual_delta = actual - actual[:, ref:ref+1]
    # Exclude the mechanically zero self-reference pair.
    candidates = np.arange(len(ANGLES)) != ref
    effect_mse = ((pred_delta[:, candidates] - actual_delta[:, candidates]) ** 2).mean((1, 2))
    effect_mae = np.abs(pred_delta[:, candidates] - actual_delta[:, candidates]).mean((1, 2))
    delta_scale = (actual_delta[:, candidates] ** 2).mean((1, 2))
    goal = traces[ref]["goal_z"][keep, None]
    predicted_utility = -((pred - goal) ** 2).mean(-1)
    actual_latent_utility = -((actual - goal) ** 2).mean(-1)
    # task_scores[:, 7] is the outcome AFTER eight physical actions.
    short_scores = np.stack([t["task_scores"][:, 7] for t in traces], 1)[keep]
    measured_ranking = ranking_metrics(predicted_utility, actual_latent_utility)
    task_ranking = ranking_metrics(predicted_utility, short_scores)
    return dict(selection_indices=outcomes[ref]["selection_indices"][keep],
                effect_mse=effect_mse, effect_mae=effect_mae, actual_effect_energy=delta_scale,
                latent_ordering_error=measured_ranking["ordering_error"],
                latent_spearman=measured_ranking["spearman"],
                latent_selection_regret=measured_ranking["selection_regret"],
                short_task_ordering_error=task_ranking["ordering_error"],
                short_task_spearman=task_ranking["spearman"],
                short_task_selection_regret=task_ranking["selection_regret"]), dict(
                    total=len(ready), retained=int(keep.sum()),
                    prefix_incomplete=int((~ready).sum()),
                    first_block_incomplete=int((~survival).sum()),
                    decision_commands_changed=int((~fixed_plan).sum()))


def summarize(root):
    all_rows, exclusions = {}, {}
    for severity in (0, 15, 30, 45):
        rows = []
        exclusions[str(severity)] = []
        for dep in range(3):
            row, counts = audit_collection(root / "severity" / f"dep{dep}_shift{severity}")
            row["deployment"] = np.full(len(row["selection_indices"]), dep)
            rows.append(row)
            exclusions[str(severity)].append(counts)
        all_rows[severity] = {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}
    # Severity comparisons use the intersection of retained starts at ALL
    # severities; otherwise survival changes can masquerade as a shift trend.
    common = set.intersection(*[{(int(d), int(s)) for d, s in zip(r["deployment"], r["selection_indices"])}
                               for r in all_rows.values()])
    if not common:
        raise ValueError("no common starts across severities")
    stats, selected = {}, {}
    for severity, row in all_rows.items():
        lookup = {(int(d), int(s)): i for i, (d, s) in enumerate(zip(row["deployment"], row["selection_indices"]))}
        ids = [lookup[k] for k in sorted(common)]
        selected[severity] = {k: v[ids] for k, v in row.items()}
        stats[str(severity)] = {k: bootstrap_mean_ci(v[ids]) for k, v in row.items()
                               if k not in ("selection_indices", "deployment")}
        # Ratio of means: no explosive per-start division for zero effects.
        stats[str(severity)]["relative_effect_mse"] = float(
            row["effect_mse"][ids].mean() / max(row["actual_effect_energy"][ids].mean(), 1e-12))
    changes = {}
    for severity in (15, 30, 45):
        changes[str(severity)] = {k: bootstrap_mean_ci(selected[severity][k] - selected[0][k])
                                 for k in ("effect_mse", "latent_ordering_error", "short_task_selection_regret")}
    result = dict(schema="doppler.effect_error_vs_shift.v1", common_starts=len(common),
                  statistics=stats, paired_change_from_nominal=changes, exclusions=exclusions,
                  ci_scope="paired-start bootstrap, conditional on three fixed deployments; not deployment-population CI",
                  estimand="five physical commands fixed at response-prefix completion; first-block latent effect and goal-ranking error",
                  limitation="single execution per candidate; errors combine model error and outcome noise, not isolated statistical bias; no terminal-outcome attribution claim")
    write_json(root / "severity_summary.json", result)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, required=True)
    args = p.parse_args()
    summarize(args.run)
