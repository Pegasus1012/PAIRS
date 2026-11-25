"""One real CPU physics/model integration smoke; never a publication result."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch

from protocol import ROOT, load_npz
from runtime import install_hooks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--predictor-reference", type=Path,
                        help="Run real CEM with a nonzero diagnostic adapter; dimensions from a previous trace")
    parser.add_argument("--full-predictor", action="store_true",
                        help="Run original predictor-weight replacement through real CPU CEM")
    args = parser.parse_args()
    torch.set_num_threads(1)
    sys.path.insert(0, str(ROOT))
    import collect_pusht_doppler_groups as collector
    original_compose = collector.compose

    def small_compose(**kwargs):
        kwargs["overrides"] += ["solver.num_samples=2", "solver.topk=2", "solver.n_steps=1",
                                "eval.eval_budget=13", "plan_config.horizon=2", "plan_config.receding_horizon=2",
                                "+world.action_rotation_choices_degrees=[-30.0,30.0]",
                                "+world.command_compensation_degrees=30", "+world.command_compensation_warmup_steps=3",
                                "+world.response_context_steps=3"]
        return original_compose(**kwargs)

    collector.compose = small_compose
    install_hooks(trace_path=None if args.predictor_reference or args.full_predictor else args.output)
    setup = SimpleNamespace(planner_seed=20261106, policy_family="lewm", contact_rotation=0.,
                            action_rotation_state_split_x=None, contact_response_steps=0,
                            dataset=ROOT / "data/pusht_expert_train.h5",
                            checkpoint=ROOT / "checkpoints/pusht/lewm_object.ckpt", device="cpu")
    cfg, dataset, world, policy, process = collector.build_runtime(setup)
    if args.full_predictor:
        from model_adapter import install
        state={k:v.detach().cpu().clone() for k,v in policy.solver.model.predictor.state_dict().items()}
        # Nonzero diagnostic update, with all encoders and original disk checkpoint preserved.
        for value in state.values():
            if value.is_floating_point():
                value.add_(.00001)
                break
        torch.save(dict(kind='full_predictor',predictor_state_dict=state),args.output)
        install(policy.solver.model,args.output)
    if args.predictor_reference:
        from model_adapter import CenteredEffectAdapter, install
        reference = load_npz(args.predictor_reference)
        adapter = CenteredEffectAdapter(reference["z"].shape[-1], reference["action_emb"].shape[-1], width=10)
        with torch.no_grad():
            adapter.net[-1].weight.normal_(std=.001)
        torch.save(dict(spec=adapter.spec, state_dict=adapter.state_dict(),
                        noop_emb=torch.tensor(reference["noop_emb"])), args.output)
        install(policy.solver.model, args.output)
    manifest = load_npz(ROOT / "runs/pusht_heterogeneous_closed_loop_20261030_v1/manifests/train.npz")
    row = dataset.get_row_data(manifest["selection_indices"][:1])
    metrics = world.evaluate(dataset=dataset, episodes_idx=row["episode_idx"].tolist(),
        start_steps=row["step_idx"].tolist(), goal_offset=25, eval_budget=13,
        callables=collector.OmegaConf.to_container(cfg.eval.callables, resolve=True), video=None)
    if args.predictor_reference or args.full_predictor:
        assert np.isfinite(metrics["episode_scores"]).all()
        print("REAL_FULL_PREDICTOR_CPU_SMOKE_PASS" if args.full_predictor else "REAL_PREDICTOR_CPU_SMOKE_PASS", flush=True)
        world.envs.close()
        return
    trace = load_npz(args.output)
    assert trace["z"].shape[:2] == (1, 14), trace["z"].shape
    assert trace["block_times"].tolist() == [3, 8]
    assert trace["decision_commands_match"].all()
    assert np.isfinite(trace["base_prediction"]).all()
    print("REAL_CPU_SMOKE_PASS", trace["z"].shape, trace["action_emb"].shape,
          "diagnostic_success", metrics["episode_successes"].tolist(), flush=True)
    world.envs.close()


if __name__ == "__main__":
    main()
