"""Offline distillation with immutable teacher trajectories and exact CPU resumption."""

from __future__ import annotations

import copy
import hashlib
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from quantrl.algos.sac import SACAgent, gradient_norm, require_finite
from quantrl.checkpoint import load_checkpoint, load_policy, save_checkpoint
from quantrl.config import QuantConfig, validate_config
from quantrl.envs.factory import check_goal_env, check_goal_observation, env_dimensions, make_env
from quantrl.quant.layers import activation_quantizers, actor_linear_factory
from quantrl.quant.ptq import calibrate_activation_ranges, load_full_precision_weights
from quantrl.resume import load_resume_state, save_resume_state
from quantrl.training import check_action
from quantrl.utils.device import resolve_device
from quantrl.utils.seeding import seed_everything


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_seed_splits(**splits: list[int]) -> None:
    used: set[int] = set()
    for name, seeds in splits.items():
        if not seeds or any(type(s) is not int or s < 0 for s in seeds):
            raise ValueError(f"{name} needs nonempty nonnegative integer seeds")
        if len(set(seeds)) != len(seeds) or used.intersection(seeds):
            raise ValueError(f"{name}: seed overlap or duplicates")
        used.update(seeds)


@torch.no_grad()
def collect_teacher_dataset(teacher_path: str | Path, seeds: list[int]) -> dict[str, Any]:
    validate_seed_splits(collection=seeds)
    teacher = load_policy(teacher_path)
    if teacher.config.quant.method not in ("fp32", "fp32_finetune"):
        raise ValueError("Teacher must be full precision")
    teacher.actor.requires_grad_(False).eval()
    env = make_env(teacher.config.env)
    inputs, means, log_stds, actions, episode_seeds = [], [], [], [], []
    raw_observations, raw_goals = [], []
    try:
        check_goal_env(env)
        dimensions = env_dimensions(env)
        for seed in seeds:
            observation, _ = env.reset(seed=seed)
            done = False
            while not done:
                check_goal_observation(observation, dimensions)
                x = teacher.normalizer(observation["observation"], observation["desired_goal"])
                mean, log_std = teacher.actor(torch.from_numpy(x[None]))
                action = mean.tanh()[0].numpy()
                check_action(action, dimensions)
                inputs.append(x.copy())
                raw_observations.append(observation["observation"].copy())
                raw_goals.append(observation["desired_goal"].copy())
                means.append(mean[0].numpy().copy())
                log_stds.append(log_std[0].numpy().copy())
                actions.append(action.copy())
                episode_seeds.append(seed)
                observation, _, terminated, truncated, _ = env.step(action)
                done = terminated or truncated
    finally:
        env.close()
    return {
        "inputs": np.stack(inputs),
        "means": np.stack(means),
        "log_stds": np.stack(log_stds),
        "actions": np.stack(actions),
        "raw_observations": np.stack(raw_observations),
        "raw_goals": np.stack(raw_goals),
        "episode_seeds": np.asarray(episode_seeds),
        "provenance": {
            "teacher_sha256": file_sha256(teacher_path),
            "teacher_path": str(teacher_path),
            "seeds": seeds,
            "transitions": len(inputs),
            "env_id": teacher.config.env.env_id,
            "normalizer": teacher.normalizer.state_dict(),
            "collection_policy": "deterministic tanh(mean)",
            "format_version": 1,
        },
    }


def dataset_sha256(dataset: dict[str, Any]) -> str:
    digest = hashlib.sha256(dataset["provenance"]["teacher_sha256"].encode())
    for key in (
        "inputs",
        "means",
        "log_stds",
        "actions",
        "episode_seeds",
        "raw_observations",
        "raw_goals",
    ):
        value = np.ascontiguousarray(dataset[key])
        digest.update(str((key, value.shape, value.dtype)).encode())
        digest.update(value.tobytes())
    return digest.hexdigest()


@dataclass(frozen=True)
class BCConfig:
    steps: int = 500
    batch_size: int = 256
    learning_rate: float = 1e-4
    kl_weight: float = 0.0
    seed: int = 0
    device: str = "cpu"
    checkpoint_interval: int = 100

    def validate(self) -> None:
        for name in ("steps", "batch_size", "checkpoint_interval"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        if not np.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate must be finite and positive")
        if not np.isfinite(self.kl_weight) or self.kl_weight < 0:
            raise ValueError("kl_weight must be finite and nonnegative")
        resolve_device(self.device)


def agreement_loss(actor, inputs, means, log_stds):
    mean, log_std = actor(inputs)
    mse = F.mse_loss(mean.tanh(), means.tanh())
    # KL(teacher || student), diagonal pre-squash Gaussian, sum over action dimensions.
    kl = (
        (
            log_std
            - log_stds
            + ((2 * log_stds).exp() + (means - mean).square()) / (2 * (2 * log_std).exp())
            - 0.5
        )
        .sum(-1)
        .mean()
    )
    return mse, kl


def train_behavior_cloning(
    teacher_path: str | Path,
    dataset: dict[str, Any],
    validation: dict[str, Any],
    quant: QuantConfig,
    config: BCConfig,
    output_dir: Path,
    resume: bool = False,
) -> dict[str, Any]:
    config.validate()
    validate_seed_splits(
        train=dataset["provenance"]["seeds"], validation=validation["provenance"]["seeds"]
    )
    teacher_hash = file_sha256(teacher_path)
    if any(d["provenance"]["teacher_sha256"] != teacher_hash for d in (dataset, validation)):
        raise ValueError("Dataset teacher provenance mismatch")
    teacher = load_policy(teacher_path)
    if teacher.config.quant.method not in ("fp32", "fp32_finetune"):
        raise ValueError("Teacher must be full precision")
    if quant.quantize_critics:
        raise ValueError("Distillation currently requires FP32 critics")
    run_config = copy.deepcopy(teacher.config)
    run_config.quant = copy.deepcopy(quant)
    run_config.quant.method = "qat_finetune"
    run_config.train.init_checkpoint = str(teacher_path)
    validate_config(run_config)
    seed_everything(config.seed, True)
    torch.set_num_threads(1)
    device = resolve_device(config.device)
    agent = SACAgent(
        teacher.actor.input_dim,
        teacher.actor.action_dim,
        run_config.sac,
        device,
        actor_linear_factory=actor_linear_factory(quant),
    )
    source = load_checkpoint(teacher_path)
    # Teacher critics/temperature are retained; BC never optimizes them.
    for key in ("critic", "critic_target"):
        getattr(agent, key).load_state_dict(source["agent"][key])
    agent.critic_optimizer.load_state_dict(source["agent"]["critic_optimizer"])
    agent.alpha_optimizer.load_state_dict(source["agent"]["alpha_optimizer"])
    with torch.no_grad():
        agent.log_alpha.copy_(source["agent"]["log_alpha"].to(device))
    load_full_precision_weights(agent.actor, source["agent"]["actor"])
    calibrate_activation_ranges(agent.actor, dataset["inputs"])
    for q in activation_quantizers(agent.actor):
        q.unfreeze()
    optimizer = torch.optim.Adam(agent.actor.parameters(), lr=config.learning_rate)
    rng = np.random.default_rng(config.seed)
    identity = {
        "teacher_sha256": teacher_hash,
        "train_sha256": dataset_sha256(dataset),
        "validation_sha256": dataset_sha256(validation),
        "quant": asdict(quant),
        "bc": {k: v for k, v in asdict(config).items() if k != "steps"},
    }
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    state_path = output_dir / "bc_resume.pt"
    start, history = 0, []
    if state_path.exists():
        if not resume:
            raise FileExistsError(f"{state_path}: pass resume=True to continue")
        state = load_resume_state(state_path)
        if state["identity"] != identity or state["step"] > config.steps:
            raise ValueError("BC resume configuration or provenance mismatch")
        agent.actor.load_state_dict(state["actor"])
        optimizer.load_state_dict(state["optimizer"])
        rng.bit_generator.state = state["rng"]
        start, history = state["step"], state["history"]
    elif resume:
        raise FileNotFoundError(state_path)

    def metrics(data):
        agent.actor.eval()
        with torch.no_grad():
            x, mean, std = [
                torch.as_tensor(data[k], device=device) for k in ("inputs", "means", "log_stds")
            ]
            mse, kl = agreement_loss(agent.actor, x, mean, std)
        require_finite(start, validation_mse=mse, validation_kl=kl)
        return {"action_mse": mse.item(), "gaussian_kl": kl.item()}

    if not history:
        history.append({"step": 0, **metrics(validation)})
    tensors = {
        k: torch.as_tensor(dataset[k], device=device) for k in ("inputs", "means", "log_stds")
    }
    for step in range(start + 1, config.steps + 1):
        indices = torch.as_tensor(
            rng.integers(len(dataset["inputs"]), size=config.batch_size), device=device
        )
        agent.actor.train()
        mse, kl = agreement_loss(
            agent.actor, *(tensors[k][indices] for k in ("inputs", "means", "log_stds"))
        )
        loss = mse if config.kl_weight == 0 else mse + config.kl_weight * kl
        require_finite(step, loss=loss, kl=kl)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        require_finite(step, grad=gradient_norm(agent.actor.parameters()))
        optimizer.step()
        if step % config.checkpoint_interval == 0 or step == config.steps:
            history.append({"step": step, **metrics(validation)})
            save_resume_state(
                state_path,
                {
                    "identity": identity,
                    "step": step,
                    "actor": agent.actor.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "rng": rng.bit_generator.state,
                    "history": history,
                },
            )
    # Fresh actor SAC optimizer deliberately avoids reusing teacher or BC moments.
    metadata = {
        "distillation": identity,
        "teacher_steps": source["total_steps"],
        "bc_steps": config.steps,
        "collection_transitions": len(dataset["inputs"]),
        "validation_transitions": len(validation["inputs"]),
        "history": history,
        "rl_initialization": "exact_quantized_actor_teacher_critics_fresh_actor_adam",
    }
    save_checkpoint(
        output_dir / "checkpoint.pt",
        run_config,
        agent.state_dict(),
        teacher.normalizer,
        teacher.dimensions,
        metadata,
        0,
    )
    return metadata
