import os

os.environ["MUJOCO_GL"] = "egl"

import time
from pathlib import Path
import re
import importlib
import importlib.util
import sys

import hydra
import numpy as np
import stable_pretraining as spt
import torch
from omegaconf import DictConfig, OmegaConf
from sklearn import preprocessing
from torchvision.transforms import v2 as transforms
import stable_worldmodel as swm


def _adajepa_cfg(cfg, key, default=None):
    return OmegaConf.select(cfg, f"eval.adajepa.{key}", default=default)


def _load_adajepa_state(model, filename):
    if not filename:
        return
    path = Path(str(filename))
    if not path.is_file():
        raise FileNotFoundError(path)
    payload = torch.load(path, map_location="cpu", weights_only=False)
    state = payload.get("model_state_dict", payload)
    model.load_state_dict(state, strict=True)
    print(f"Loaded factual WM adaptation state from {path}", flush=True)


def _evaluate_sequential_starts(
    world,
    policy,
    dataset,
    eval_episodes,
    eval_start_idx,
    cfg,
):
    """Evaluate starts one by one so AdaJEPA adaptation is episode-local."""
    rows = []
    for rank, (episode, start) in enumerate(zip(eval_episodes, eval_start_idx)):
        # Reinitializes planner buffers for frozen and adaptive policies alike.
        policy.set_env(world.envs)
        if hasattr(policy, "reset_adaptation"):
            policy.reset_adaptation(restore_weights=True)
        row = world.evaluate(
            dataset=dataset,
            start_steps=[int(start)],
            goal_offset=cfg.eval.goal_offset_steps,
            eval_budget=cfg.eval.eval_budget,
            episodes_idx=[int(episode)],
            callables=OmegaConf.to_container(
                cfg.eval.get("callables"), resolve=True
            ),
            video=None,
        )
        rows.append(row)
        print(
            f"SEQUENTIAL {rank + 1}/{len(eval_episodes)} "
            f"success={bool(row['episode_successes'][0])} "
            f"score={float(row['episode_scores'][0]):.6f}",
            flush=True,
        )

    successes = np.concatenate([row["episode_successes"] for row in rows])
    scores = np.concatenate([row["episode_scores"] for row in rows])
    merged = {
        "success_rate": float(successes.mean() * 100.0),
        "episode_successes": successes,
        "mean_score": float(scores.mean()),
        "episode_scores": scores,
        "seeds": np.concatenate(
            [np.atleast_1d(row["seeds"]) for row in rows]
        ),
    }
    episode_keys = sorted(
        set.intersection(
            *[
                {key for key in row if key.startswith("episode_")}
                for row in rows
            ]
        )
    )
    for key in episode_keys:
        if key not in merged:
            merged[key] = np.concatenate(
                [np.atleast_1d(row[key]) for row in rows], axis=0
            )
    return merged


def _enable_cjepa_compat(cfg):
    """Install the import/runtime shims required by released C-JEPA objects.

    This changes neither the checkpoint nor its planning computation.  It only
    restores the historical module name embedded in the serialized object and
    recovers the DINO block-12 input expected by the released VideoSAUR
    encoder under newer transformers versions.
    """
    if not OmegaConf.select(cfg, "eval.cjepa_compat", default=False):
        return

    legacy_name = OmegaConf.select(cfg, "eval.cjepa_legacy_dinowm", default=None)
    if not legacy_name:
        raise ValueError("eval.cjepa_legacy_dinowm is required for C-JEPA")
    legacy_path = Path(str(legacy_name))
    if not legacy_path.is_file():
        raise FileNotFoundError(legacy_path)
    module_name = "stable_worldmodel.wm.dinowm"
    if module_name not in sys.modules:
        spec = importlib.util.spec_from_file_location(module_name, legacy_path)
        if spec is None or spec.loader is None:
            raise ImportError(f"cannot load historical C-JEPA module: {legacy_path}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)

    def make_forward(original_forward):
        def forward(self, images):
            layer12 = self.backbone.encoder.layer[11]
            captured = {}

            def capture_pre12(_module, args):
                captured["hidden"] = args[0]

            handle = layer12.register_forward_pre_hook(capture_pre12)
            try:
                with torch.no_grad():
                    output = self.backbone(images, output_hidden_states=True)
            finally:
                handle.remove()
            backbone_features = output.last_hidden_state.detach()[:, 1:, :]
            features = backbone_features.clone()
            if self.pos_embed:
                features = self.pos_embed(features)
            if self.output_transform:
                features = self.output_transform(features)
            hidden = captured.get("hidden")
            if hidden is None:
                return original_forward(self, images)
            attention = layer12.attention.attention
            keys = attention.key(layer12.norm1(hidden))[:, 1:]
            return {
                "features": features,
                "backbone_features": backbone_features,
                self.main_features_key: backbone_features,
                "vit_block_keys12": keys,
            }

        return forward

    patched = set()
    for name in (
        "src.third_party.videosaur.videosaur.modules.encoders",
        "videosaur.modules.encoders",
        "videosaur.videosaur.modules.encoders",
    ):
        try:
            module = importlib.import_module(name)
        except ImportError:
            continue
        frame_encoder = module.FrameEncoder
        if frame_encoder in patched or getattr(frame_encoder, "_doppler_compat", False):
            continue
        frame_encoder.forward = make_forward(frame_encoder.forward)
        frame_encoder._doppler_compat = True
        patched.add(frame_encoder)


def _find_module_with_attribute(module, attribute):
    """Return the first nested torch module exposing ``attribute``.

    Historical Stable-WorldModel checkpoints serialize a training container
    around the deployable cost model.  This is the same recursive selection
    performed by the released ``AutoCostModel`` loader.
    """
    if hasattr(module, attribute):
        return module.eval() if isinstance(module, torch.nn.Module) else module
    for child in module.children():
        found = _find_module_with_attribute(child, attribute)
        if found is not None:
            return found
    return None

def img_transform(cfg):
    transform = transforms.Compose(
        [
            transforms.ToImage(),
            transforms.ToDtype(torch.float32, scale=True),
            transforms.Normalize(**spt.data.dataset_stats.ImageNet),
            transforms.Resize(size=cfg.eval.img_size),
        ]
    )
    return transform


def get_episodes_length(dataset, episodes):
    col_name = "episode_idx" if "episode_idx" in dataset.column_names else "ep_idx"

    episode_idx = dataset.get_col_data(col_name)
    step_idx = dataset.get_col_data("step_idx")
    lengths = []
    for ep_id in episodes:
        lengths.append(np.max(step_idx[episode_idx == ep_id]) + 1)
    return np.array(lengths)


def get_dataset(cfg, dataset_name):
    dataset_path = Path(cfg.cache_dir or swm.data.utils.get_cache_dir())
    dataset = swm.data.HDF5Dataset(
        dataset_name,
        keys_to_cache=cfg.dataset.keys_to_cache,
        cache_dir=dataset_path,
    )
    return dataset


def _sanitize_filename(name):
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(name)).strip("_") or "result"


def _load_fixed_starts(cfg, dataset, valid_mask):
    manifest_name = OmegaConf.select(cfg, "eval.start_manifest", default=None)
    if not manifest_name:
        return None
    manifest_path = Path(str(manifest_name))
    if not manifest_path.is_absolute():
        manifest_path = Path(__file__).resolve().parent / manifest_path
    with np.load(manifest_path, allow_pickle=False) as manifest:
        indices = np.asarray(manifest["selection_indices"], dtype=np.int64)
        dataset_name = str(manifest["dataset_name"])
        goal_offset = int(manifest["goal_offset_steps"])
        eval_budget = int(manifest["eval_budget"])
    if dataset_name != str(cfg.eval.dataset_name):
        raise ValueError(
            f"Held-out manifest dataset {dataset_name} differs from {cfg.eval.dataset_name}"
        )
    if goal_offset != int(cfg.eval.goal_offset_steps):
        raise ValueError("Held-out manifest goal offset differs from evaluation config")
    if eval_budget != int(cfg.eval.eval_budget):
        raise ValueError("Held-out manifest budget differs from evaluation config")
    if len(indices) != int(cfg.eval.num_eval):
        raise ValueError("Held-out manifest size differs from eval.num_eval")
    if np.any(indices < 0) or np.any(indices >= len(valid_mask)):
        raise ValueError("Held-out manifest contains out-of-range dataset rows")
    if not np.all(valid_mask[indices]):
        raise ValueError("Held-out manifest contains invalid near-boundary starts")
    if not np.array_equal(indices, np.sort(indices)):
        raise ValueError("Held-out manifest indices must be sorted")
    print(f"Loaded {len(indices)} fixed starts from {manifest_path}")
    return indices

@hydra.main(version_base=None, config_path="./config/eval", config_name="pusht")
def run(cfg: DictConfig):
    """Run evaluation of dinowm vs random policy."""
    assert (
        cfg.plan_config.horizon * cfg.plan_config.action_block <= cfg.eval.eval_budget
    ), "Planning horizon must be smaller than or equal to eval_budget"

    # The faithful AdaJEPA protocol resets one model copy per evaluation
    # episode.  A single environment is therefore reused sequentially.
    if OmegaConf.select(cfg, "eval.sequential_starts", default=False):
        cfg.world.num_envs = 1

    # create world environment
    cfg.world.max_episode_steps = 2 * cfg.eval.eval_budget
    world = swm.World(**cfg.world, image_shape=(224, 224))

    # create the transform
    transform = {
        "pixels": img_transform(cfg),
        "goal": img_transform(cfg),
    }

    dataset = get_dataset(cfg, cfg.eval.dataset_name)
    stats_dataset = dataset  # get_dataset(cfg, cfg.dataset.stats)
    col_name = "episode_idx" if "episode_idx" in dataset.column_names else "ep_idx"
    ep_indices, _ = np.unique(stats_dataset.get_col_data(col_name), return_index=True)

    process = {}
    for col in cfg.dataset.keys_to_cache:
        if col in ["pixels"]:
            continue
        processor = preprocessing.StandardScaler()
        col_data = stats_dataset.get_col_data(col)
        col_data = col_data[~np.isnan(col_data).any(axis=1)]
        processor.fit(col_data)
        process[col] = processor

        if col != "action":
            process[f"goal_{col}"] = process[col]

    # -- run evaluation
    policy = cfg.get("policy", "random")

    if policy != "random":
        _enable_cjepa_compat(cfg)
        cache_root = Path(cfg.cache_dir or swm.data.utils.get_cache_dir())
        object_checkpoint = cache_root / f"{cfg.policy}_object.ckpt"
        if object_checkpoint.exists():
            model = torch.load(
                object_checkpoint,
                map_location="cpu",
                weights_only=False,
            )
        else:
            model = swm.wm.utils.load_pretrained(cfg.policy)
        if OmegaConf.select(cfg, "eval.cjepa_compat", default=False):
            cost_model = _find_module_with_attribute(model, "get_cost")
            if cost_model is None:
                raise RuntimeError(
                    "C-JEPA checkpoint has no nested planning model with get_cost"
                )
            model = cost_model
        _load_adajepa_state(model, _adajepa_cfg(cfg, "load_state"))
        model = model.to("cuda")
        model = model.eval()
        model.requires_grad_(False)
        model.interpolate_pos_encoding = True
        # TD-MPC2 is trained directly in the environment action coordinates
        # and its tanh actor/CEM planner require actions in [-1, 1].  The
        # legacy LeWM models were trained on standardized actions, so the
        # generic evaluator normally keeps an action StandardScaler.  Applying
        # that scaler to TD-MPC2 silently changes both its planning domain and
        # the action executed in the simulator.
        if model.__class__.__name__ == "TDMPC2":
            process.pop("action", None)
        config = swm.PlanConfig(**cfg.plan_config)
        if "model" in cfg.solver:
            del cfg.solver["model"]
        # stable-worldmodel >=0.0.6 makes the learned world model itself
        # Costable (`get_cost`).  The former planning.GoalMSE /
        # ShootingCostEvaluator compatibility layer no longer exists.
        solver = hydra.utils.instantiate(cfg.solver, model=model)
        mppi_preference_path = OmegaConf.select(
            cfg, "eval.doppler_mppi_preference", default=None
        )
        if mppi_preference_path:
            if not isinstance(solver, swm.solver.TDMPC2MPPISolver):
                raise TypeError(
                    "DOPPLER MPPI preference guidance requires TDMPC2MPPISolver"
                )
            preference_scorer = swm.doppler.PushTMPPIPreferenceGuidance(
                mppi_preference_path, device="cuda"
            )
            if not preference_scorer.metadata.get("training_gate_pass", False):
                raise RuntimeError(
                    "refusing MPPI guidance from a PAIRS scorer that failed Gate 1"
                )
            solver.preference_scorer = preference_scorer
            solver.preference_weight = float(OmegaConf.select(
                cfg, "eval.doppler_mppi_preference_weight", default=1.0
            ))
        plan_selector = None
        action_adapter = None
        reranker_path = OmegaConf.select(
            cfg, "eval.doppler_reranker", default=None
        )
        residual_policy_path = OmegaConf.select(
            cfg, "eval.doppler_residual_policy", default=None
        )
        internalized_policy_path = OmegaConf.select(
            cfg, "eval.doppler_internalized_policy", default=None
        )
        basis_policy_path = OmegaConf.select(
            cfg, "eval.doppler_basis_policy", default=None
        )
        selected_doppler_heads = sum(bool(path) for path in (
            reranker_path, residual_policy_path, internalized_policy_path,
            basis_policy_path,
        ))
        if selected_doppler_heads > 1:
            raise ValueError(
                "select exactly one DOPPLER plan head"
            )
        if reranker_path:
            plan_selector = swm.doppler.PushTEliteReranker(
                reranker_path, device="cuda"
            )
            if not plan_selector.metadata.get("training_gate_pass", False):
                raise RuntimeError(
                    "refusing to deploy a DOPPLER reranker that failed Gate 1"
                )
        elif residual_policy_path:
            plan_selector = swm.doppler.PushTResidualPlanAdapter(
                residual_policy_path, device="cuda"
            )
            if not plan_selector.metadata.get("training_gate_pass", False):
                diagnostic = bool(OmegaConf.select(
                    cfg, "eval.doppler_diagnostic_allow_failed_gate",
                    default=False,
                ))
                manifest = OmegaConf.select(
                    cfg, "eval.start_manifest", default=None
                )
                if not diagnostic:
                    raise RuntimeError(
                        "refusing to deploy a residual policy that failed Gate 1"
                    )
                if (not manifest or "diagnostic" not in Path(str(manifest)).name
                        or int(cfg.eval.num_eval) > 20):
                    raise ValueError(
                        "failed-gate residual diagnostics require a named "
                        "diagnostic manifest of at most 20 starts"
                    )
                print(
                    "DIAGNOSTIC ONLY: evaluating a residual policy that failed "
                    "Gate 1 on development starts; not a formal held-out result"
                )
        elif internalized_policy_path:
            plan_selector = swm.doppler.PushTInternalizedPlanAdapter(
                internalized_policy_path, device="cuda"
            )
            if not plan_selector.metadata.get("training_gate_pass", False):
                raise RuntimeError(
                    "refusing to deploy a counterfactual-internalized policy "
                    "that failed its held-out task-return gate"
                )
        elif basis_policy_path:
            plan_selector = swm.doppler.load_pusht_basis_plan_adapter(
                basis_policy_path,
                device="cuda",
                application_mode=OmegaConf.select(
                    cfg,
                    "eval.doppler_basis_application_mode",
                    default="repeated",
                ),
            )
            if not plan_selector.metadata.get("training_gate_pass", False):
                raise RuntimeError(
                    "refusing to deploy a shared-basis policy that failed "
                    "its held-out task-return gate"
                )
        adapter_path = OmegaConf.select(
            cfg, "eval.doppler_response_adapter", default=None
        )
        matrix_adapter_path = OmegaConf.select(
            cfg, "eval.doppler_matrix_response_adapter", default=None
        )
        system_id_adapter = bool(OmegaConf.select(
            cfg, "eval.system_id_response_adapter", default=False
        ))
        if sum(bool(x) for x in (adapter_path, matrix_adapter_path, system_id_adapter)) > 1:
            raise ValueError(
                "select one response adapter or system ID"
            )
        if adapter_path:
            action_adapter = swm.doppler.PushTResponseAdapter(
                adapter_path,
                device="cuda",
                activation_threshold_degrees=OmegaConf.select(
                    cfg,
                    "eval.doppler_activation_threshold_degrees",
                    default=None,
                ),
            )
            if not action_adapter.metadata.get("training_gate_pass", False):
                raise RuntimeError(
                    "refusing to deploy a response adapter that failed its "
                    "held-out grouped-preference gate"
                )
        elif matrix_adapter_path:
            action_adapter = swm.doppler.PushTResponseMatrixAdapter(
                matrix_adapter_path, device="cuda"
            )
            if not action_adapter.metadata.get("training_gate_pass", False):
                raise RuntimeError(
                    "refusing to deploy a matrix adapter that failed its "
                    "held-out grouped-preference gate"
                )
        elif system_id_adapter:
            action_adapter = swm.doppler.PushTSystemIDAdapter(
                activation_threshold_degrees=float(OmegaConf.select(
                    cfg,
                    "eval.system_id_activation_threshold_degrees",
                    default=5.0,
                ))
            )
        if _adajepa_cfg(cfg, "enabled", False):
            from adajepa_baseline import LeWMAdaJEPAWorldModelPolicy

            policy = LeWMAdaJEPAWorldModelPolicy(
                solver=solver,
                config=config,
                process=process,
                transform=transform,
                plan_selector=plan_selector,
                action_adapter=action_adapter,
                model=model,
                predictor_lr=float(_adajepa_cfg(cfg, "predictor_lr", 5e-4)),
                encoder_lr=float(_adajepa_cfg(cfg, "encoder_lr", 1e-5)),
                adaptation_steps=int(
                    _adajepa_cfg(cfg, "adaptation_steps", 1)
                ),
                recent_chunks=int(_adajepa_cfg(cfg, "recent_chunks", 5)),
                adapt_encoder_head=bool(
                    _adajepa_cfg(cfg, "adapt_encoder_head", True)
                ),
                persistent=bool(_adajepa_cfg(cfg, "persistent", False)),
            )
        else:
            policy = swm.policy.WorldModelPolicy(
                solver=solver,
                config=config,
                process=process,
                transform=transform,
                plan_selector=plan_selector,
                action_adapter=action_adapter,
            )

    else:
        policy = swm.policy.RandomPolicy()

    results_path = (
        Path(swm.data.utils.get_cache_dir(), cfg.policy).parent
        if cfg.policy != "random"
        else Path(__file__).parent
    )

    # sample the episodes and the starting indices
    episode_len = get_episodes_length(dataset, ep_indices)
    max_start_idx = episode_len - cfg.eval.goal_offset_steps - 1
    max_start_idx_dict = {ep_id: max_start_idx[i] for i, ep_id in enumerate(ep_indices)}
    # Map each dataset row’s episode_idx to its max_start_idx
    col_name = "episode_idx" if "episode_idx" in dataset.column_names else "ep_idx"
    max_start_per_row = np.array(
        [max_start_idx_dict[ep_id] for ep_id in dataset.get_col_data(col_name)]
    )

    # remove all the lines of dataset for which dataset['step_idx'] > max_start_per_row
    valid_mask = dataset.get_col_data("step_idx") <= max_start_per_row
    valid_indices = np.nonzero(valid_mask)[0]
    print(valid_mask.sum(), "valid starting points found for evaluation.")

    random_episode_indices = _load_fixed_starts(cfg, dataset, valid_mask)
    if random_episode_indices is None:
        g = np.random.default_rng(cfg.seed)
        sampled = g.choice(len(valid_indices), size=cfg.eval.num_eval, replace=False)
        # sort increasingly to avoid issues with HDF5Dataset indexing
        random_episode_indices = np.sort(valid_indices[sampled])

    print(random_episode_indices)

    eval_episodes = dataset.get_row_data(random_episode_indices)[col_name]
    eval_start_idx = dataset.get_row_data(random_episode_indices)["step_idx"]

    if len(eval_episodes) < cfg.eval.num_eval:
        raise ValueError("Not enough episodes with sufficient length for evaluation.")

    world.set_policy(policy)

    results_path.mkdir(parents=True, exist_ok=True)

    start_time = time.time()
    if OmegaConf.select(cfg, "eval.sequential_starts", default=False):
        metrics = _evaluate_sequential_starts(
            world,
            policy,
            dataset,
            eval_episodes,
            eval_start_idx,
            cfg,
        )
    else:
        metrics = world.evaluate(
            dataset=dataset,
            start_steps=eval_start_idx.tolist(),
            goal_offset=cfg.eval.goal_offset_steps,
            eval_budget=cfg.eval.eval_budget,
            episodes_idx=eval_episodes.tolist(),
            callables=OmegaConf.to_container(
                cfg.eval.get("callables"), resolve=True
            ),
            video=(
                results_path
                if OmegaConf.select(cfg, "eval.save_video", default=True)
                else None
            ),
        )
    if hasattr(policy, "finalize_persistent_adaptation"):
        policy.finalize_persistent_adaptation(world.infos)
    end_time = time.time()

    if hasattr(policy, "adaptation_summary"):
        metrics.update(policy.adaptation_summary())
    save_state = _adajepa_cfg(cfg, "save_state")
    if save_state:
        if not hasattr(policy, "save_model_state"):
            raise RuntimeError("save_state requires eval.adajepa.enabled=true")
        policy.save_model_state(save_state)
        print(f"Saved factual WM adaptation state to {save_state}", flush=True)

    print(metrics)

    results_path = results_path / cfg.output.filename
    results_path.parent.mkdir(parents=True, exist_ok=True)

    with results_path.open("a") as f:
        f.write("\n")  # separate from previous runs

        f.write("==== CONFIG ====\n")
        f.write(OmegaConf.to_yaml(cfg))
        f.write("\n")

        f.write("==== RESULTS ====\n")
        f.write(f"metrics: {metrics}\n")
        f.write(f"selection_indices: {random_episode_indices.tolist()}\n")
        f.write(f"eval_episodes: {eval_episodes.tolist()}\n")
        f.write(f"eval_start_steps: {eval_start_idx.tolist()}\n")
        f.write(f"evaluation_time: {end_time - start_time} seconds\n")

    structured_name = OmegaConf.select(
        cfg, "output.structured_filename", default=None
    )
    if structured_name:
        structured_path = results_path.parent / str(structured_name)
    else:
        structured_path = results_path.parent / (
            f"{results_path.stem}__{_sanitize_filename(cfg.policy)}.npz"
        )
    payload = {
        "policy": np.asarray([str(cfg.policy)]),
        "selection_indices": np.asarray(random_episode_indices, dtype=np.int64),
        "eval_episodes": np.asarray(eval_episodes, dtype=np.int64),
        "eval_start_steps": np.asarray(eval_start_idx, dtype=np.int64),
        "evaluation_time": np.asarray([end_time - start_time], dtype=np.float64),
        "goal_offset_steps": np.asarray([int(cfg.eval.goal_offset_steps)], dtype=np.int64),
        "eval_budget": np.asarray([int(cfg.eval.eval_budget)], dtype=np.int64),
    }
    for key, value in metrics.items():
        payload[key] = np.asarray(value)
    np.savez(structured_path, **payload)
    print(f"Saved structured results to {structured_path}")


if __name__ == "__main__":
    run()
