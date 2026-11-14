"""Run a disturbance experiment over checkpoints x conditions x fixed episode seeds."""

from __future__ import annotations

import hashlib
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from quantrl.checkpoint import deterministic_policy_function, load_checkpoint, load_policy
from quantrl.disturbances.config import ConditionSpec, ExperimentConfig
from quantrl.disturbances.metrics import first_success_step, kaplan_meier_median, recovery_outcome
from quantrl.disturbances.rollout import (
    EpisodeTrajectory,
    FrozenNormalizer,
    normalizer_digest,
    run_disturbed_episode,
)
from quantrl.envs.factory import check_goal_env, env_dimensions, make_env
from quantrl.eval.stats import bootstrap_confidence_interval
from quantrl.utils.run_info import collect_run_metadata
from quantrl.utils.seeding import seed_everything

EXPLORATORY_NOTE = (
    "Exploratory pilot: few episodes, one training seed per task, severities chosen before "
    "seeing results. Not final research evidence."
)


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _primary(condition: ConditionSpec) -> dict[str, Any]:
    if condition.is_baseline:
        return {"disturbance_type": "none", "severity": 0.0, "onset": None, "duration": None}
    if len(condition.disturbances) == 1:
        spec = condition.disturbances[0]
        return {
            "disturbance_type": spec.type,
            "severity": float(spec.severity),
            "onset": spec.onset,
            "duration": spec.duration,
        }
    return {
        "disturbance_type": "+".join(d.type for d in condition.disturbances),
        "severity": float("nan"),
        "onset": condition.onset,
        "duration": None,
    }


def episode_row(
    trajectory: EpisodeTrajectory,
    condition: ConditionSpec,
    env_id: str,
    checkpoint: str,
) -> dict[str, Any]:
    horizon = trajectory.horizon
    first = first_success_step(trajectory.successes)
    row: dict[str, Any] = {
        "env_id": env_id,
        "checkpoint": checkpoint,
        "condition": condition.name,
        **_primary(condition),
        "disturbances_json": json.dumps([d.to_dict() for d in condition.disturbances]),
        "episode_seed": trajectory.episode_seed,
        "horizon": horizon,
        "initial_distance": float(trajectory.distances[0]),
        "final_distance": float(trajectory.distances[-1]),
        "final_success": bool(trajectory.successes[-1]),
        "ever_success": first is not None,
        "first_success_step": first,
        "episode_return": float(trajectory.rewards.sum()),
        "clipped_action_fraction": float(
            np.mean(np.any(trajectory.pre_clip_actions != trajectory.executed_actions, axis=1))
        ),
        "mean_action_deviation": float(
            np.mean(np.linalg.norm(trajectory.executed_actions - trajectory.base_actions, axis=1))
        ),
        "mean_observation_error": float(np.mean(trajectory.observation_error)),
        "original_goal": json.dumps(trajectory.original_goal.round(6).tolist()),
        "final_goal": json.dumps(trajectory.desired_goals[-1].round(6).tolist()),
    }
    onset = condition.onset
    if onset is None:
        row.update(
            success_at_onset=None,
            recovered=None,
            recovery_time=None,
            recovery_censored=None,
            censor_time=None,
        )
    else:
        outcome = recovery_outcome(trajectory.successes, onset, horizon)
        # success at the onset state, judged against the goal active right after any shift
        active_goal = trajectory.desired_goals[min(onset + 1, horizon)]
        at_onset = float(np.linalg.norm(trajectory.achieved_goals[onset] - active_goal))
        row.update(
            success_at_onset=bool(at_onset < trajectory.distance_threshold),
            recovered=outcome.recovered,
            recovery_time=outcome.recovery_time,
            recovery_censored=outcome.censored,
            censor_time=outcome.censor_time,
        )
    event = trajectory.goal_events[0] if trajectory.goal_events else None
    if event is not None:
        step = event["step"]
        old_goal_successes = trajectory.distances_to_original_goal[step + 1 :] < (
            trajectory.distance_threshold
        )
        row.update(
            goal_shift_step=step,
            goal_shift_distance=event["shift_distance"],
            goal_shift_attempts=event["attempts"],
            shifted_goal=json.dumps(np.round(event["new_goal"], 6).tolist()),
            success_at_old_goal_after_shift=bool(old_goal_successes.any()),
        )
    return row


def trajectory_rows(
    trajectory: EpisodeTrajectory, condition: ConditionSpec, env_id: str
) -> list[dict[str, Any]]:
    rows = []
    for state in range(trajectory.horizon + 1):
        row: dict[str, Any] = {
            "env_id": env_id,
            "condition": condition.name,
            "episode_seed": trajectory.episode_seed,
            "t": state,
            "distance": trajectory.distances[state],
            "distance_to_original_goal": trajectory.distances_to_original_goal[state],
        }
        for axis in range(trajectory.achieved_goals.shape[1]):
            row[f"achieved_{axis}"] = trajectory.achieved_goals[state, axis]
            row[f"goal_{axis}"] = trajectory.desired_goals[state, axis]
        if state == 0:
            row["success"] = trajectory.initial_success
        else:
            step = state - 1
            row["success"] = bool(trajectory.successes[step])
            row["reward"] = trajectory.rewards[step]
            for axis in range(trajectory.base_actions.shape[1]):
                row[f"base_action_{axis}"] = trajectory.base_actions[step, axis]
                row[f"executed_action_{axis}"] = trajectory.executed_actions[step, axis]
                row[f"pre_clip_action_{axis}"] = trajectory.pre_clip_actions[step, axis]
            row["observation_error"] = trajectory.observation_error[step]
            for label, active in trajectory.active.items():
                row[f"active_{label}"] = bool(active[step])
        rows.append(row)
    return rows


def summarize(episodes: pd.DataFrame, resamples: int, confidence: float) -> pd.DataFrame:
    keys = ["env_id", "condition", "disturbance_type", "severity", "onset", "duration"]
    baseline = episodes[episodes["disturbance_type"] == "none"][
        ["env_id", "episode_seed", "final_success"]
    ].rename(columns={"final_success": "baseline_final_success"})
    rows = []
    for key, group in episodes.groupby(keys, dropna=False, sort=False):
        success = group["final_success"].to_numpy(dtype=float)
        low, high = bootstrap_confidence_interval(success, resamples, confidence)
        firsts = group["first_success_step"].dropna().to_numpy(dtype=float)
        row: dict[str, Any] = dict(zip(keys, key, strict=True))
        row.update(
            episodes=len(group),
            success_rate=success.mean(),
            success_ci_low=low,
            success_ci_high=high,
            mean_final_distance=group["final_distance"].mean(),
            median_final_distance=group["final_distance"].median(),
            ever_success_rate=group["ever_success"].mean(),
            median_first_success_step=float(np.median(firsts)) if firsts.size else None,
            mean_return=group["episode_return"].mean(),
            mean_clipped_action_fraction=group["clipped_action_fraction"].mean(),
        )
        if group["recovered"].notna().all():
            recovered = group["recovered"].astype(bool).to_numpy()
            times = np.where(recovered, group["recovery_time"].fillna(0), group["censor_time"])
            recovered_times = group.loc[recovered, "recovery_time"].to_numpy(dtype=float)
            row.update(
                success_at_onset_count=int(group["success_at_onset"].astype(bool).sum()),
                recovery_rate=recovered.mean(),
                censored_count=int((~recovered).sum()),
                km_median_recovery_time=kaplan_meier_median(times, recovered),
                median_recovery_time_recovered_only=float(np.median(recovered_times))
                if recovered_times.size
                else None,
            )
        if "success_at_old_goal_after_shift" in group:
            values = group["success_at_old_goal_after_shift"].dropna()
            if len(values):
                row["old_goal_success_after_shift_count"] = int(values.astype(bool).sum())
        paired = group.merge(baseline, on=["env_id", "episode_seed"], how="inner")
        if len(paired) == len(group):
            ours = paired["final_success"].astype(bool)
            theirs = paired["baseline_final_success"].astype(bool)
            row.update(
                paired_lost_vs_baseline=int((theirs & ~ours).sum()),
                paired_gained_vs_baseline=int((~theirs & ours).sum()),
            )
        rows.append(row)
    return pd.DataFrame(rows)


def run_experiment(
    config: ExperimentConfig, output_dir: Path, verbose: bool = True
) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(config.perturbation_seed, deterministic=True)
    torch.set_num_threads(config.torch_threads)
    started = time.perf_counter()
    metadata: dict[str, Any] = {
        "experiment": config.to_dict(),
        "note": EXPLORATORY_NOTE if config.stage == "pilot" else None,
        "run": collect_run_metadata(config.perturbation_seed),
        "device": "cpu",
        "python": platform.python_version(),
        "policy": "deterministic actor output tanh(mean), frozen weights and normalizer",
        "episode_seeds": [config.episode_seeds[0], config.episode_seeds[-1] + 1],
        "checkpoints": [],
    }
    episode_rows: list[dict[str, Any]] = []
    step_rows: list[dict[str, Any]] = []
    for checkpoint_path in config.checkpoints:
        sha_before = file_sha256(checkpoint_path)
        loaded = load_policy(checkpoint_path)
        actor_state = {k: v.clone() for k, v in loaded.actor.state_dict().items()}
        loaded.actor.requires_grad_(False)
        frozen = FrozenNormalizer(loaded.normalizer)
        original_digest = normalizer_digest(loaded.normalizer)
        policy = deterministic_policy_function(loaded.actor)
        env = make_env(loaded.config.env)
        check_goal_env(env)
        dimensions = env_dimensions(env)
        if dimensions.episode_length != loaded.dimensions["episode_length"]:
            raise RuntimeError("environment horizon differs from the checkpoint's horizon")
        env_id = loaded.config.env.env_id
        checkpoint_started = time.perf_counter()
        for condition in config.conditions:
            for episode_seed in config.episode_seeds:
                trajectory = run_disturbed_episode(
                    env, policy, frozen, condition, episode_seed, config.perturbation_seed
                )
                episode_rows.append(episode_row(trajectory, condition, env_id, checkpoint_path))
                if config.save_trajectories:
                    step_rows.extend(trajectory_rows(trajectory, condition, env_id))
            if verbose:
                done = [
                    r
                    for r in episode_rows
                    if r["env_id"] == env_id and r["condition"] == condition.name
                ]
                rate = np.mean([r["final_success"] for r in done])
                print(f"[{env_id}] {condition.name:<42s} success {rate:.2f}", flush=True)
        env.close()
        frozen.verify()
        if normalizer_digest(loaded.normalizer) != original_digest:
            raise RuntimeError("the loaded policy normalizer changed during evaluation")
        for key, value in loaded.actor.state_dict().items():
            if not torch.equal(value, actor_state[key]):
                raise RuntimeError(f"actor parameter {key} changed during evaluation")
        if file_sha256(checkpoint_path) != sha_before:
            raise RuntimeError(f"{checkpoint_path} changed on disk during evaluation")
        metadata["checkpoints"].append(
            {
                "path": checkpoint_path,
                "sha256": sha_before,
                "env_id": env_id,
                "total_steps": int(load_checkpoint(checkpoint_path)["total_steps"]),
                "training_seed": loaded.config.seed,
                "dimensions": loaded.dimensions,
                "normalizer_sha256": original_digest,
                "evaluation_seconds": round(time.perf_counter() - checkpoint_started, 2),
            }
        )

    episodes = pd.DataFrame(episode_rows)
    summary = summarize(episodes, config.bootstrap_resamples, config.confidence)
    summary.insert(0, "stage", config.stage)
    paths = {
        "episodes": output_dir / "episodes.csv",
        "summary": output_dir / "summary.csv",
        "metadata": output_dir / "metadata.json",
    }
    episodes.to_csv(paths["episodes"], index=False)
    summary.to_csv(paths["summary"], index=False)
    if config.save_trajectories:
        paths["trajectories"] = output_dir / "trajectories.csv.gz"
        pd.DataFrame(step_rows).to_csv(paths["trajectories"], index=False)
        from quantrl.disturbances.plots import plot_distance_trajectories, plot_success

        paths["success_plot"] = output_dir / "success_by_severity.png"
        paths["distance_plot"] = output_dir / "distance_trajectories.png"
        plot_success(summary, paths["success_plot"], config.stage)
        plot_distance_trajectories(
            pd.DataFrame(step_rows), episodes, paths["distance_plot"], config.stage
        )
    metadata["wall_seconds"] = round(time.perf_counter() - started, 2)
    metadata["finished_at"] = datetime.now(timezone.utc).isoformat()
    metadata["files"] = {key: path.name for key, path in paths.items()}
    paths["metadata"].write_text(json.dumps(metadata, indent=2, default=str) + "\n")
    return paths
