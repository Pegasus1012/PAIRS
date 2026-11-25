#!/usr/bin/env python3
"""Prepare, lock, pilot, and run the two action-effect experiments.

All outputs are new. Existing training/evaluation starts are explicitly
confirmation sets. GPU checks precede any simulation job.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from protocol import ANGLES, ROOT, SEEDS, SOURCES, arm, load_npz, sha256, write_json

HERE = Path(__file__).resolve().parent
BASE = ROOT / "checkpoints/pusht/lewm_object.ckpt"
DATA = ROOT / "data/pusht_expert_train.h5"


def prepare(out, policy_labels="success-only", full_wm=False):
    out.mkdir(parents=True, exist_ok=True)
    fingerprints = {str(p): sha256(p) for p in sorted(HERE.glob("*.py"))}
    fingerprints[str(BASE)] = sha256(BASE)
    for relative in ("train_pusht_heterogeneous_adapter.py", "repos/le-wm/eval_object.py",
                     "repos/le-wm/config/eval/pusht.yaml",
                     "repos/stable-worldmodel/stable_worldmodel/policy.py",
                     "repos/stable-worldmodel/stable_worldmodel/world/world.py",
                     "repos/stable-worldmodel/stable_worldmodel/envs/pusht/env.py",
                     "repos/stable-worldmodel/stable_worldmodel/solver/cem.py",
                     "repos/stable-worldmodel/stable_worldmodel/wm/lewm/lewm.py"):
        path = ROOT / relative
        fingerprints[str(path)] = sha256(path)
    for path in (ROOT/'experiment_repairs_v2/rng_isolation.py', ROOT/'repos/stable-worldmodel/stable_worldmodel/doppler.py'):
        fingerprints[str(path)] = sha256(path)
    sources = []
    for dep, source in enumerate(SOURCES):
        run = ROOT / "runs" / source
        paths = [run / "manifests/train.npz"] + [run / f"manifests/test_seed{s}.npz" for s in range(3)]
        manifests = [load_npz(p) for p in paths]
        train = set(manifests[0]["selection_indices"].tolist())
        heldout = set()
        for row in manifests[1:]:
            indices = set(row["selection_indices"].tolist())
            if train & indices or heldout & indices:
                raise ValueError("source train/test starts overlap")
            heldout |= indices
        for p in paths:
            fingerprints[str(p)] = sha256(p)
        sources.append(dict(deployment=dep, source=str(run), planner_seed=SEEDS[dep],
                            train_starts=len(train), test_starts=len(heldout)))
        pilot = out / "manifests" / f"pilot_dep{dep}.npz"
        row = manifests[0]
        rotations = row["hidden_rotation_degrees"]
        ids = np.sort([np.flatnonzero(rotations < 0)[0], np.flatnonzero(rotations > 0)[0]])
        payload = {k: v[ids] if v.ndim and len(v) == len(rotations) else v for k, v in row.items()}
        pilot.parent.mkdir(parents=True, exist_ok=True)
        if not pilot.exists():
            np.savez(pilot, **payload)
        elif any(not np.array_equal(v, load_npz(pilot)[k]) for k, v in payload.items()):
            raise ValueError("pilot manifest drift")
    config = dict(schema="doppler.action_effect_experiments.protocol.v1", sources=sources,
                  fingerprints=fingerprints, candidate_degrees=ANGLES, warmup_physical_steps=3,
                  action_block=5, receding_horizon_blocks=5, eval_budget=50,
                  common_prefix_replan="all methods flush and replan once at first prefix completion (step 3); then every 25 actions",
                  model_control="centered context-conditioned predictor-output residual; original world model frozen",
                  predictor_objective="group-mean factual one-block MSE + first-block paired-effect MSE + .002 residual L2",
                  predictor_width="nearest integer width to 6337 trainable parameters; analytic formula, no sweep",
                  predictor_lr=.0005, epochs=800, patience=100,
                  policy_objective=policy_labels, full_wm_arms=full_wm,
                  training_seeds=[0, 1, 2], severity_degrees=[0, 15, 30, 45],
                  severity_manifest="test_seed0 per deployment, 50 starts each, same starts at all severities",
                  estimand="first five fixed commands after prefix; latent effect error plus short-horizon goal/task ranking",
                  evaluation_scope="previously reported held-out starts; confirmation, not a new sealed test",
                  stopping="pilot placebo/prefix/command audit first; no selective omission of a failed deployment")
    lock = out / "protocol_lock.json"
    if lock.exists() and json.loads(lock.read_text()) != config:
        raise RuntimeError("protocol or input drift; create a new --out rather than overwrite the lock")
    if not lock.exists():
        write_json(lock, config)
    return config


def execute(command, log, env):
    command = list(map(str, command))
    cache_dir = next((x.split("=", 1)[1] for x in command if x.startswith("cache_dir=")), None)
    if cache_dir is not None:
        env = env.copy()
        env['STABLEWM_HOME'] = str(Path(cache_dir).resolve())
        # Hydra must write beside this job, not into the shared repository's
        # date-based outputs directory (which another account may own).
        if not any(x.startswith("hydra.run.dir=") for x in command):
            command.append(f"hydra.run.dir={Path(cache_dir).resolve() / '.hydra-run'}")
        if not any(x.startswith("hydra.job.chdir=") for x in command):
            command.append("hydra.job.chdir=false")
    log.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    with log.open("w") as stream:
        result = subprocess.run([str(x) for x in command], env=env, cwd=ROOT / "repos/le-wm",
                                stdout=stream, stderr=subprocess.STDOUT)
    write_json(log.with_suffix(".execution.json"), dict(command=list(map(str, command)),
        wall_seconds=time.monotonic() - started, returncode=result.returncode,
        visible_gpu=env.get("CUDA_VISIBLE_DEVICES")))
    if result.returncode:
        raise RuntimeError(f"job failed ({result.returncode}); see {log}")
    structured = next((x.split("=", 1)[1] for x in command if x.startswith("output.structured_filename=")), None)
    if cache_dir and structured and not any(x in command for x in ("--cfg", "--help", "--hydra-help")):
        artifact = Path(cache_dir) / 'pusht' / structured
        if not artifact.is_file():
            raise RuntimeError(f"evaluator exited successfully but result is missing: {artifact}; see {log}")


def evaluation_job(out, target, manifest, dep, compensation=0, severity=30,
                   trace=False, predictor=None, policy=None):
    tag = target.name
    result = target / "pusht" / f"{tag}.npz"
    trace_path = target / "trace.npz"
    if result.exists() and (not trace or trace_path.exists()):
        return None
    target.mkdir(parents=True, exist_ok=True)
    for artifact, name in ((BASE, "pusht/lewm_object.ckpt"), (DATA, "datasets/pusht_expert_train.h5")):
        dest = target / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            dest.symlink_to(artifact)
    count = len(load_npz(manifest)["selection_indices"])
    rotations = [0.] if severity == 0 else [-float(severity), float(severity)]
    command = ["RUNTIME", HERE / "runtime.py", "policy=pusht/lewm", f"cache_dir={target}",
               f"seed={SEEDS[dep]}", f"eval.num_eval={count}", f"eval.start_manifest={manifest}",
               "eval.save_video=false", f"output.filename={tag}.txt", f"output.structured_filename={tag}.npz",
               f"+world.action_rotation_choices_degrees={rotations}",
               f"+world.command_compensation_degrees={compensation}",
               "+world.command_compensation_warmup_steps=3", "+world.response_context_steps=3"]
    if policy:
        command.append(f"eval.doppler_response_adapter={policy}")
    extra = {}
    if trace:
        extra["DOPPLER_TRACE"] = str(trace_path)
    if predictor:
        extra["DOPPLER_EFFECT_ADAPTER"] = str(predictor)
    return command, out / "logs" / f"{target.relative_to(out).as_posix().replace('/', '__')}.log", extra


def run_jobs(jobs, python, gpus):
    jobs = [job for job in jobs if job is not None]

    def worker(slot):
        env = os.environ.copy()
        env.update(CUDA_VISIBLE_DEVICES=str(gpus[slot]), SDL_VIDEODRIVER="dummy", MUJOCO_GL="egl",
                   WANDB_MODE="offline", PYTHONUNBUFFERED="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
        env["PYTHONPATH"] = os.pathsep.join(map(str, [HERE, ROOT, ROOT / "repos/le-wm", ROOT / "repos/stable-worldmodel"])) + os.pathsep + env.get("PYTHONPATH", "")
        for command, log, extra in jobs[slot::len(gpus)]:
            job_env = env.copy()
            # Prevent inherited hooks leaking into another arm.
            job_env.pop("DOPPLER_TRACE", None)
            job_env.pop("DOPPLER_EFFECT_ADAPTER", None)
            job_env.update(extra)
            command = list(command)
            if command[0] == "RUNTIME":
                command[0] = python
            execute(command, log, job_env)
    with ThreadPoolExecutor(max_workers=len(gpus)) as pool:
        list(pool.map(worker, range(len(gpus))))


def pipeline(args):
    out = args.out.resolve()
    prepare(out, args.policy_labels, args.full_wm)
    if args.prepare_only:
        write_json(out / "status.json", dict(status="prepared", gpu_evaluation_started=False))
        print(f"Prepared {out / 'protocol_lock.json'}")
        return
    try:
        check = subprocess.run([str(args.python), "-c",
            "import torch; assert torch.cuda.is_available(), 'No visible CUDA GPU'; print(torch.cuda.device_count())"],
            capture_output=True, text=True, timeout=180)
        if check.returncode:
            raise RuntimeError(check.stderr.strip() or "CUDA preflight failed")
        count = int(check.stdout.strip().splitlines()[-1])
        if any(g < 0 or g >= count for g in args.gpus):
            raise RuntimeError(f"requested GPUs {args.gpus}; visible GPU count is {count}")
    except (OSError, RuntimeError, subprocess.TimeoutExpired) as error:
        write_json(out / "status.json", dict(status="blocked_runtime", reason=str(error),
                                            gpu_evaluation_started=False))
        raise SystemExit(f"Cannot start GPU runs: {error}")
    from analyze import audit_collection, summarize
    write_json(out / "status.json", dict(status="running", phase="pilot", gpu_evaluation_started=True))
    # Mandatory two-start gate for each independent source, 8 branch episodes/start.
    pilot_jobs = []
    for dep in range(3):
        manifest = out / "manifests" / f"pilot_dep{dep}.npz"
        for tag, angle in [(arm(a), a) for a in ANGLES] + [("placebo_p00", 0)]:
            pilot_jobs.append(evaluation_job(out, out / "pilot" / f"dep{dep}" / tag,
                                            manifest, dep, angle, trace=True))
    run_jobs(pilot_jobs, args.python, args.gpus)
    pilot_audits = [audit_collection(out / "pilot" / f"dep{dep}")[1] for dep in range(3)]
    write_json(out / "pilot_audit.json", dict(deployments=pilot_audits, passed=True))
    if args.stage == "pilot":
        write_json(out / "status.json", dict(status="pilot_complete", formal_results_available=False))
        return
    if args.stage in ("formal", "control"):
        write_json(out / "status.json", dict(status="running", phase="formal_collection"))
        jobs = []
        for dep, source in enumerate(SOURCES):
            manifest = ROOT / "runs" / source / "manifests/train.npz"
            for tag, angle in [(arm(a), a) for a in ANGLES] + [("placebo_p00", 0)]:
                jobs.append(evaluation_job(out, out / "collection" / f"dep{dep}" / tag,
                                           manifest, dep, angle, trace=True))
        run_jobs(jobs, args.python, args.gpus)
        for dep in range(3):
            audit_collection(out / "collection" / f"dep{dep}")
        jobs = []
        for dep in range(3):
            collection = out / "collection" / f"dep{dep}"
            for seed in range(3):
                for method in (("predictor", "policy", "wm_paired", "wm_factual") if args.full_wm else ("predictor", "policy")):
                    dest = out / "models" / f"{method}_dep{dep}_seed{seed}.pt"
                    if dest.exists():
                        continue
                    script = (HERE / "train_fullwm.py" if method.startswith("wm_") else
                          HERE / "train.py" if method == "predictor" else ROOT / "train_pusht_heterogeneous_adapter.py")
                    command = ["RUNTIME", script, "--collection", collection, "--output", dest, "--seed", str(seed)]
                    if method == "policy":
                        command += ["--variant", "paired", "--drop-incomplete-groups"]
                        if args.policy_labels == "success-only": command += ["--success-only"]
                    if method.startswith("wm_"): command += ["--objective", method.removeprefix("wm_")]
                    jobs.append((command, out / "logs" / f"train_{method}_dep{dep}_seed{seed}.log", {}))
        run_jobs(jobs, args.python, args.gpus)
        jobs = []
        for dep, source in enumerate(SOURCES):
            for split in range(3):
                manifest = ROOT / "runs" / source / "manifests" / f"test_seed{split}.npz"
                for method in (("frozen", "predictor", "policy", "wm_paired", "wm_factual") if args.full_wm else ("frozen", "predictor", "policy")):
                    model = out / "models" / f"{method}_dep{dep}_seed{split}.pt"
                    jobs.append(evaluation_job(out, out / "eval" / f"dep{dep}_split{split}_{method}", manifest, dep,
                                               predictor=model if method in ("predictor", "wm_paired", "wm_factual") else None,
                                               policy=model if method == "policy" else None))
        run_jobs(jobs, args.python, args.gpus)
        summarize_control(out, full_wm=args.full_wm)
    if args.stage in ("formal", "severity"):
        jobs = []
        for dep, source in enumerate(SOURCES):
            manifest = ROOT / "runs" / source / "manifests/test_seed0.npz"
            for severity in (0, 15, 30, 45):
                for tag, angle in [(arm(a), a) for a in ANGLES] + [("placebo_p00", 0)]:
                    jobs.append(evaluation_job(out, out / "severity" / f"dep{dep}_shift{severity}" / tag,
                                               manifest, dep, angle, severity, trace=True))
        run_jobs(jobs, args.python, args.gpus)
        summarize(out)
    write_json(out / "status.json", dict(status="complete", stage=args.stage, formal_results_available=True))


def summarize_control(out, full_wm=False):
    from protocol import bootstrap_mean_ci
    rows = []
    for dep in range(3):
        successes = {method: [] for method in (("frozen", "predictor", "policy", "wm_paired", "wm_factual") if full_wm else ("frozen", "predictor", "policy"))}
        for split in range(3):
            paths = {method: out / "eval" / f"dep{dep}_split{split}_{method}" / "pusht" /
                     f"dep{dep}_split{split}_{method}.npz" for method in successes}
            data = {method: load_npz(path) for method, path in paths.items()}
            for method, row in data.items():
                for key in ("selection_indices", "seeds", "episode_response_contexts", "episode_hidden_rotation_degrees"):
                    if not np.allclose(row[key], data["frozen"][key], atol=1e-6, rtol=0):
                        raise ValueError(f"unmatched evaluation: {key}")
                successes[method].extend(row["episode_successes"].astype(int).tolist())
        rows.append({k: np.asarray(v) for k, v in successes.items()})
    statistics = {}
    contrasts = [("predictor", "frozen"), ("policy", "frozen"), ("policy", "predictor")]
    if full_wm: contrasts += [("wm_paired", "frozen"), ("wm_factual", "frozen"), ("policy", "wm_paired"), ("wm_paired", "wm_factual")]
    for first, second in contrasts:
        delta = np.stack([100. * (r[first] - r[second]) for r in rows])
        rng = np.random.default_rng(20261106)
        draws = []
        for _ in range(10000):
            selected = rng.integers(3, size=3)
            draws.append(np.mean([delta[d, rng.integers(delta.shape[1], size=delta.shape[1])].mean() for d in selected]))
        statistics[f"{first}_minus_{second}"] = dict(gain_pp=float(delta.mean()),
            ci95_hierarchical_pp=np.quantile(draws, [.025, .975]).tolist(),
            per_deployment_gain_pp=delta.mean(1).tolist(), rescues=int((delta > 0).sum()), harms=int((delta < 0).sum()))
    write_json(out / "control_summary.json", dict(schema="doppler.predictor_vs_policy_control.v1",
        episodes_per_method=sum(len(r["frozen"]) for r in rows),
        success_percent={k: float(100 * np.concatenate([r[k] for r in rows]).mean()) for k in rows[0]},
        comparisons=statistics, limitation="local predictor residual and optional original-predictor-weight updates; not official Do-JEPA; same-pool factual loss is not independent factual acquisition; not equal parameter or optimization compute"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=ROOT / "sota_diagnostics_v1/action_effect_experiments_v1")
    p.add_argument("--python", type=Path, default=ROOT / "envs/lewm-clean/bin/python")
    p.add_argument("--gpus", nargs="+", type=int, default=[0, 1, 2, 3])
    p.add_argument("--stage", choices=["pilot", "formal", "control", "severity"], default="formal")
    p.add_argument("--prepare-only", action="store_true")
    p.add_argument("--policy-labels", choices=["success-only", "ordinal"], default="success-only")
    p.add_argument("--full-wm", action="store_true", help="Add all-predictor-weight paired and same-pool factual-loss arms")
    args = p.parse_args()
    if len(set(args.gpus)) != len(args.gpus):
        p.error("GPU indices must be distinct")
    try:
        pipeline(args)
    except Exception as error:
        write_json(args.out / "status.json", dict(status="failed", reason=str(error), formal_results_available=False))
        raise
