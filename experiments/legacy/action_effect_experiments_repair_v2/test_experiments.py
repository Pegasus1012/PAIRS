"""CPU tests for pair alignment, ranking, training, and planner integration."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from analyze import audit_collection
from model_adapter import CenteredEffectAdapter, install
from protocol import ANGLES, arm, load_npz, ranking_metrics


def fixture(root, n=24):
    rng = np.random.default_rng(12)
    initial = rng.normal(size=(n, 8)).astype(np.float32)
    context = rng.normal(size=(n, 12)).astype(np.float32)
    goal = rng.normal(size=(n, 8)).astype(np.float32)
    times = np.array([3, 8])
    for tag, angle in [(arm(a), a) for a in ANGLES] + [("placebo_p00", 0)]:
        directory = root / tag
        (directory / "pusht").mkdir(parents=True)
        a = np.zeros((n, 2, 3), np.float32)
        a[..., 0] = angle / 45
        z = np.repeat(initial[:, None], 14, axis=1)
        effect = (angle / 45) * context[:, :1] * np.arange(1, 9)[None] * .01
        z[:, 8:] += effect[:, None]
        base = np.repeat(initial[:, None], 2, axis=1)
        scores = np.zeros((n, 13), np.float32)
        scores[:, 7] = -(angle / 45) ** 2
        np.savez(directory / "trace.npz", z=z, context=context, goal_z=goal,
                 base_prediction=base, action_emb=a, noop_emb=np.zeros(3, np.float32),
                 block_times=times, block_valid=np.ones((n, 2), bool),
                 ready=np.ones(n, bool), decision_commands_match=np.ones(n, bool),
                 task_scores=scores)
        np.savez(directory / "pusht" / f"{tag}.npz", selection_indices=np.arange(n),
                 seeds=np.arange(n), episode_hidden_rotation_degrees=np.tile([-30, 30], n//2),
                 episode_response_contexts=context, episode_response_context_ready=np.ones(n,bool), episode_successes=np.zeros(n, bool),
                 episode_scores=np.full(n, -(angle / 45) ** 2))


class ExperimentTests(unittest.TestCase):
    def test_full_predictor_preserves_prefix_and_handles_cem_boolean_lists(self):
        class Predictor(nn.Module):
            def __init__(self):
                super().__init__()
                self.gain=nn.Parameter(torch.tensor(1.))
            def forward(self,z,a): return z+self.gain*a
        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                self.predictor=Predictor();self.pred_proj=nn.Identity()
            def predict(self,z,a): return self.pred_proj(self.predictor(z,a))
            def get_cost(self,info,candidates):
                n=candidates.shape[0]*candidates.shape[1]
                return self.predict(torch.zeros(n,1,2),torch.ones(n,1,2))
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint=Path(tmp)/'full.pt'
            torch.save(dict(kind='full_predictor',predictor_state_dict={'gain':torch.tensor(3.)}),checkpoint)
            model=Model();install(model,checkpoint)
            output=model.get_cost({'doppler_response_ready':[[False],[True]]},torch.zeros(2,4,1,2))
            torch.testing.assert_close(output[:4],torch.ones(4,1,2))
            torch.testing.assert_close(output[4:],torch.full((4,1,2),3.))
            self.assertEqual(float(model.predictor.gain),1.)
            with self.assertRaisesRegex(RuntimeError,'readiness'):
                model.predict(torch.zeros(1,1,2),torch.zeros(1,1,2))

    def test_trace_runtime_uses_executed_commands_and_first_block(self):
        from collections import deque
        from runtime import install_hooks

        class Scaler:
            def transform(self, value):
                return value

            inverse_transform = transform

        class TinyModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.action_encoder = nn.Linear(10, 3)

            def encode(self, data):
                return {"emb": data["pixels"].float().mean((-1, -2, -3))[..., None].repeat(1, 1, 8)}

            def predict(self, z, action):
                return z + action[..., :1]

        class Policy:
            def __init__(self):
                self.solver = SimpleNamespace(model=TinyModel())
                self.process = {"action": Scaler()}
                self._action_buffer = [deque([torch.tensor([.1, .2])] * 25) for _ in range(2)]

            def _prepare_info(self, data):
                return {k: torch.tensor(v) for k, v in data.items()}

            def get_action(self, info):
                for buffer in self._action_buffer:
                    if not buffer:
                        buffer.extend([torch.tensor([.1, .2])] * 25)
                return torch.stack([buffer.popleft() for buffer in self._action_buffer]).numpy()

        class World:
            def __init__(self):
                self.num_envs = 2
                self.policy = Policy()
                env = SimpleNamespace(command_compensation_degrees=30., command_compensation_warmup_steps=3)
                self.envs = SimpleNamespace(envs=[SimpleNamespace(unwrapped=env) for _ in range(2)])
                self.infos = dict(pixels=np.zeros((2, 1, 2, 2, 3), np.uint8),
                    goal=np.ones((2, 1, 2, 2, 3), np.uint8),
                    doppler_response_context=np.zeros((2, 1, 12), np.float32),
                    doppler_response_ready=np.zeros((2, 1), bool),
                    task_score=np.zeros((2, 1), np.float32))

            def _get_actions(self):
                return self.policy.get_action(self.infos)

            def _run_iter(self, *, max_steps, on_step=None):
                for t in range(min(max_steps,10)):
                    self.infos["doppler_response_ready"][:] = t >= 3
                    self._get_actions()
                    self.infos["pixels"][:] = t + 1
                    if on_step:
                        on_step(self)
                yield 0, 0

        module, policies = ModuleType("stable_worldmodel"), ModuleType("stable_worldmodel.policy")
        module.World, policies.WorldModelPolicy = World, Policy
        with tempfile.TemporaryDirectory() as temp, patch.dict(sys.modules,
                {"stable_worldmodel": module, "stable_worldmodel.policy": policies}):
            path = Path(temp) / "trace.npz"
            install_hooks(trace_path=path)
            world = World()
            list(world._run_iter(max_steps=13))
            row = load_npz(path)
            self.assertEqual(row["z"].shape, (2, 14, 8))
            self.assertFalse(row["alive"][:,10:].any())
            self.assertFalse(row["block_valid"][:,1].any())
            np.testing.assert_array_equal(row["z"][:,-1],row["z"][:,10])
            np.testing.assert_array_equal(row["block_times"], [3, 8])
            np.testing.assert_array_equal(row["decision_commands_match"], [True, True])
            self.assertFalse(np.allclose(row["commands"][:, 2], row["commands"][:, 3]))

    def test_ranking_ties_and_regret(self):
        out = ranking_metrics([[1, 0], [0, 1], [0, 0]], [[1, 0], [1, 0], [1, 0]])
        np.testing.assert_allclose(out["ordering_error"], [0, 1, .5])
        np.testing.assert_allclose(out["selection_regret"], [0, 1, .5])
        self.assertTrue(np.isnan(ranking_metrics([[0, 1]], [[1, 1]])["ordering_error"][0]))

    def test_pair_audit_and_tamper(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            fixture(root)
            row, counts = audit_collection(root)
            self.assertEqual(counts["retained"], 24)
            self.assertTrue((row["effect_mse"] > 0).all())
            path = root / arm(30) / "pusht" / f"{arm(30)}.npz"
            payload = load_npz(path)
            payload["selection_indices"] = payload["selection_indices"][::-1]
            np.savez(path, **payload)
            with self.assertRaisesRegex(ValueError, "unmatched"):
                audit_collection(root)

    def test_centering_and_planner_context_alignment(self):
        class Dummy(nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = nn.Parameter(torch.zeros(1))

            def predict(self, emb, act):
                return emb + act[..., :1]

            def get_cost(self, info, candidates):
                b, s, t, a = candidates.shape
                z = info["emb"].reshape(b*s, t, 8)
                pred = self.predict(z, candidates.reshape(b*s, t, a))
                return pred.sum((1, 2)).reshape(b, s)

        with tempfile.TemporaryDirectory() as temp:
            adapter = CenteredEffectAdapter(8, 3)
            z, action, c = torch.randn(6, 1, 8), torch.randn(6, 1, 3), torch.randn(6, 1, 12)
            with torch.no_grad():
                adapter.net[-1].weight.normal_()
            torch.testing.assert_close(adapter(z, action, action, c), torch.zeros_like(z))
            path = Path(temp) / "adapter.pt"
            torch.save(dict(spec=adapter.spec, state_dict=adapter.state_dict(), noop_emb=torch.zeros(3)), path)
            model = Dummy()
            installed = install(model, path)
            obs = {"emb": z.reshape(2, 3, 1, 8), "doppler_response_context": c.reshape(2, 3, 1, 12),
                   "doppler_response_ready": torch.ones(2, 3, 1, dtype=torch.bool)}
            candidates = action.reshape(2, 3, 1, 3)
            actual = model.get_cost(obs, candidates)
            expected = (z + action[..., :1] + installed(z, action, torch.zeros(3), c)).sum((1, 2)).reshape(2, 3)
            torch.testing.assert_close(actual, expected)
            obs["doppler_response_ready"] = [[True], [True]]
            torch.testing.assert_close(model.get_cost(obs, candidates), expected)
            obs["doppler_response_ready"] = torch.ones(2, 3, 1, dtype=torch.bool)
            obs["doppler_response_ready"][:] = False
            torch.testing.assert_close(model.get_cost(obs, candidates),
                                       (z + action[..., :1]).sum((1, 2)).reshape(2, 3))
            with self.assertRaisesRegex(RuntimeError, "aligned"):
                model.predict(z, action)

    def test_train_on_synthetic_pool(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            fixture(root / "pool")
            # Prefix-incomplete starts must be removed before BOTH split recipes.
            for trace_path in (root / "pool").glob("*/trace.npz"):
                trace = load_npz(trace_path)
                trace["ready"][0] = False
                np.savez(trace_path, **trace)
            for result_path in (root / "pool").glob("*/pusht/*.npz"):
                result = load_npz(result_path)
                result["episode_response_context_ready"][0] = False
                result["episode_response_contexts"][0] = 0
                np.savez(result_path, **result)
            output = root / "adapter.pt"
            subprocess.run([sys.executable, str(Path(__file__).with_name("train.py")),
                "--collection", str(root / "pool"), "--output", str(output),
                "--device", "cpu", "--epochs", "4"], check=True)
            data = torch.load(output, weights_only=False)
            meta = data["metadata"]
            self.assertEqual(meta["dropped_incomplete_groups"], 1)
            self.assertNotIn(0, meta["train_selection_indices"] + meta["validation_selection_indices"])
            ids = np.random.default_rng(70000).permutation(23) + 1
            self.assertEqual(meta["validation_selection_indices"], ids[:8].tolist())
            self.assertFalse(set(meta["train_selection_indices"]) & set(meta["validation_selection_indices"]))
            self.assertTrue(np.isfinite(meta["best_validation_loss"]))
            adapter = CenteredEffectAdapter(**data["spec"])
            adapter.load_state_dict(data["state_dict"], strict=True)


if __name__ == "__main__":
    unittest.main()
