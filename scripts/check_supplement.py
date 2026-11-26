"""Recount supplementary analyses from released arrays, without printed-cell fallback."""
import argparse
import json
from pathlib import Path

import numpy as np

from pairs.evaluation import recount
from pairs.train_pusht import load_grid, relative_bins


ROOT = Path(__file__).resolve().parents[1]
ANGLES = [-45, -30, -15, 0, 15, 30, 45]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/supplement_check.json")
    args = parser.parse_args()
    rows = []
    for repeat in range(3):
        contexts, success, _, utility, _ = load_grid(
            ROOT / f"data/pusht/repeat_{repeat}/collection", ANGLES, True
        )
        labels = relative_bins(utility, 3)
        all_fail = (success == 0).all(axis=1)
        strict = labels.max(axis=1) > labels.min(axis=1)
        rows.append({
            "repeat": repeat + 1,
            "complete": len(contexts),
            "all_fail": int(all_fail.sum()),
            "with_strict_pair": int((all_fail & strict).sum()),
        })
    expected = [(64, 8, 7), (62, 9, 8), (64, 12, 8)]
    for row, values in zip(rows, expected):
        actual = tuple(row[k] for k in ["complete", "all_fail", "with_strict_pair"])
        if actual != values:
            raise ValueError(f"Supplementary preference counts differ: {row}")

    result = recount(ROOT / "data/evaluation")
    for suite, method, count, total in [
        ("pusht", "frozen", 107, 450),
        ("pusht", "paired", 243, 450),
        ("larger_planner", "larger", 123, 450),
        ("cjepa", "frozen", 35, 150),
        ("cjepa", "doppler", 76, 150),
    ]:
        stats = result[suite][method]
        if (stats["successes"], stats["episodes"]) != (count, total):
            raise ValueError(f"Supplementary recount differs: {suite}/{method}")

    matched = 0
    for repeat in range(3):
        for seed in range(3):
            large = ROOT / f"data/evaluation/larger_planner/larger_dep{repeat}_seed{seed}/pusht/larger_dep{repeat}_seed{seed}.npz"
            frozen = ROOT / f"data/evaluation/pusht/repeat_{repeat}/frozen_seed{seed}/pusht/frozen_seed{seed}.npz"
            with np.load(large, allow_pickle=False) as a, np.load(frozen, allow_pickle=False) as b:
                for key in ["selection_indices", "eval_episodes", "eval_start_steps", "episode_hidden_rotation_degrees"]:
                    np.testing.assert_array_equal(a[key], b[key], err_msg=f"Unmatched {key}")
            matched += 1
    report = {
        "status": "PASS",
        "preference_counts": rows,
        "figure_s1": {key: result[key] for key in ["pusht", "cjepa"]},
        "larger_search": result["larger_planner"],
        "matched_larger_search_blocks": matched,
        "scope": "Supplementary archived-data checks only; not main-table provenance verification or new simulator evaluation",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(f"PASS: supplementary counts, Figure S1 and {matched} matched search blocks")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
