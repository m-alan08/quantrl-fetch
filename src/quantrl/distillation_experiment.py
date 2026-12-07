"""Bounded development experiments; no held-out evaluation or network access."""

from __future__ import annotations

import copy
import json
import resource
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import torch

from quantrl.algos.bc import (
    BCConfig,
    agreement_loss,
    collect_teacher_dataset,
    file_sha256,
    train_behavior_cloning,
    validate_seed_splits,
)
from quantrl.algos.post_training import run_post_training
from quantrl.algos.sac import SACAgent
from quantrl.checkpoint import (
    deterministic_policy_function,
    load_checkpoint,
    load_policy,
    save_checkpoint,
)
from quantrl.config import QuantConfig, save_config
from quantrl.envs.factory import make_env
from quantrl.eval.evaluate import evaluate_policy
from quantrl.quant.layers import actor_linear_factory
from quantrl.quant.ptq import quantize_actor_post_training
from quantrl.resume import save_resume_state
from quantrl.training import train
from quantrl.utils.device import describe_device
from quantrl.utils.run_info import collect_run_metadata


@dataclass
class DistillationPlan:
    output_dir: str = "runs/distillation_v1"
    results_dir: str = "results/distillation_v1"
    tasks: dict[str, list[int]] = field(default_factory=lambda: {"reach": [3, 4], "push": [4, 5]})
    seeds: list[int] = field(default_factory=lambda: [0, 1, 2])
    collection_episodes: int = 20
    validation_episodes: int = 20
    eval_episodes: int = 20
    bc_steps: int = 500
    batch_size: int = 256
    bc_lr: float = 1e-4
    kl_weight: float = 0.0
    rl_steps: int = 1000
    rl_lr: float = 1e-4
    updates_per_step: float = 0.2
    collection_offset: int = 7_000_000
    validation_offset: int = 8_000_000
    development_offset: int = 9_000_000
    heldout_offset: int = 10_000_000

    def validate(self) -> None:
        if not self.tasks or set(self.tasks) - {"reach", "push"}:
            raise ValueError("tasks must contain reach and/or push")
        if not self.seeds or len(set(self.seeds)) != len(self.seeds):
            raise ValueError("seeds must be nonempty and unique")
        if any(type(s) is not int or s < 0 for s in self.seeds):
            raise ValueError("training seeds must be nonnegative integers")
        for bits in self.tasks.values():
            if (
                not bits
                or len(set(bits)) != len(bits)
                or any(type(b) is not int or b not in range(2, 17) for b in bits)
            ):
                raise ValueError("bit widths must be unique integers from 2 to 16")
        for name in ("collection_episodes", "validation_episodes", "eval_episodes", "rl_steps"):
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.rl_steps % 50:
            raise ValueError("rl_steps must be a multiple of the 50-step Fetch episode")
        BCConfig(
            steps=self.bc_steps,
            batch_size=self.batch_size,
            learning_rate=self.bc_lr,
            kl_weight=self.kl_weight,
        ).validate()
        if not 0 < self.rl_lr < 1 or not 0 < self.updates_per_step <= 1:
            raise ValueError("Invalid bounded RL learning rate or update ratio")
        validate_seed_splits(
            training=self.seeds,
            collection=list(
                range(self.collection_offset, self.collection_offset + self.collection_episodes)
            ),
            validation=list(
                range(self.validation_offset, self.validation_offset + self.validation_episodes)
            ),
            development=list(
                range(self.development_offset, self.development_offset + self.eval_episodes)
            ),
            heldout=list(range(self.heldout_offset, self.heldout_offset + 100)),
        )
        if (
            min(
                self.collection_offset,
                self.validation_offset,
                self.development_offset,
                self.heldout_offset,
            )
            < 7_000_000
        ):
            raise ValueError("Reserve previous studies seed ranges below 7 million")


def atomic_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def run_experiment(plan: DistillationPlan) -> list[dict[str, Any]]:
    plan.validate()
    torch.set_num_threads(1)
    root, result_dir = Path(plan.output_dir), Path(plan.results_dir)
    root.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(parents=True, exist_ok=True)
    plan_path = result_dir / "plan.json"
    if plan_path.exists() and json.loads(plan_path.read_text()) != asdict(plan):
        raise ValueError("Existing experiment plan differs: choose a new output directory")
    atomic_json(plan_path, asdict(plan))
    result_path = result_dir / "results.json"
    rows = json.loads(result_path.read_text()) if result_path.exists() else []
    completed = {(r["task"], r["seed"], r["bits"], r["method"]) for r in rows}
    metadata = {**collect_run_metadata(0), **describe_device(torch.device("cpu"))}
    invocation_path = result_dir / "invocation.json"
    if invocation_path.exists():
        history_path = result_dir / "invocation_history.json"
        history = json.loads(history_path.read_text()) if history_path.exists() else []
        history.append(json.loads(invocation_path.read_text()))
        atomic_json(history_path, history)
    atomic_json(result_dir / "invocation.json", metadata)
    start = time.perf_counter()

    for task, widths in plan.tasks.items():
        for seed in plan.seeds:
            teacher_path = Path(f"runs/fetch_{task}_fp32_seed{seed}/checkpoint.pt")
            teacher = load_policy(teacher_path)
            teacher_source = load_checkpoint(teacher_path)
            teacher_hash = file_sha256(teacher_path)
            task_root = root / f"{task}_seed{seed}"
            task_root.mkdir(parents=True, exist_ok=True)
            datasets = []
            for split, offset, episodes in (
                ("train", plan.collection_offset, plan.collection_episodes),
                ("validation", plan.validation_offset, plan.validation_episodes),
            ):
                path = task_root / f"{split}.pt"
                seeds = list(range(offset, offset + episodes))
                if path.exists():
                    data = torch.load(path, weights_only=False)
                    if (
                        data["provenance"]["teacher_sha256"] != teacher_hash
                        or data["provenance"]["seeds"] != seeds
                    ):
                        raise ValueError("Cached dataset provenance mismatch")
                else:
                    data = collect_teacher_dataset(teacher_path, seeds)
                    save_resume_state(path, data)
                datasets.append(data)
            dataset, validation = datasets
            # Store portable, structured provenance separately from tensor files.
            atomic_json(
                result_dir / f"{task}_seed{seed}_dataset.json",
                {
                    "teacher": str(teacher_path),
                    "teacher_sha256": teacher_hash,
                    "teacher_steps": teacher_source["total_steps"],
                    "train_seeds": dataset["provenance"]["seeds"],
                    "validation_seeds": validation["provenance"]["seeds"],
                    "train_transitions": len(dataset["inputs"]),
                    "validation_transitions": len(validation["inputs"]),
                    "train_file": str(task_root / "train.pt"),
                    "validation_file": str(task_root / "validation.pt"),
                },
            )

            def evaluate(
                actor,
                normalizer,
                bits,
                method,
                checkpoint_path,
                *,
                task=task,
                seed=seed,
                teacher=teacher,
                validation=validation,
                teacher_source=teacher_source,
                teacher_hash=teacher_hash,
                **cost,
            ):
                key = (task, seed, bits, method)
                if key in completed:
                    prior = next(
                        r for r in rows if (r["task"], r["seed"], r["bits"], r["method"]) == key
                    )
                    if prior["checkpoint_sha256"] != file_sha256(checkpoint_path):
                        raise ValueError(f"Completed checkpoint changed: {checkpoint_path}")
                    return
                actor.eval()
                env = make_env(teacher.config.env)
                try:
                    result, outcomes = evaluate_policy(
                        env,
                        deterministic_policy_function(actor),
                        normalizer,
                        list(
                            range(
                                plan.development_offset,
                                plan.development_offset + plan.eval_episodes,
                            )
                        ),
                        bootstrap_resamples=2000,
                    )
                finally:
                    env.close()
                with torch.no_grad():
                    mse, kl = agreement_loss(
                        actor,
                        torch.as_tensor(
                            normalizer(validation["raw_observations"], validation["raw_goals"])
                        ),
                        torch.as_tensor(validation["means"]),
                        torch.as_tensor(validation["log_stds"]),
                    )
                row = {
                    "task": task,
                    "seed": seed,
                    "bits": bits,
                    "method": method,
                    "evaluation_split": "development",
                    "checkpoint": str(checkpoint_path),
                    "checkpoint_sha256": file_sha256(checkpoint_path),
                    "teacher_steps": teacher_source["total_steps"],
                    "teacher_sha256": teacher_hash,
                    "bc_updates": 0,
                    "rl_steps": 0,
                    "collection_steps": 0,
                    **cost,
                    **result.to_dict(),
                    "validation_action_mse": mse.item(),
                    "validation_gaussian_kl": kl.item(),
                    "agreement_inputs": "policy_normalizer(raw_observations, raw_goals)",
                    "outcomes": [asdict(o) for o in outcomes],
                }
                row["total_training_interactions"] = (
                    row["teacher_steps"] + row["collection_steps"] + row["rl_steps"]
                )
                row["validation_collection_steps"] = len(validation["inputs"])
                rows.append(row)
                atomic_json(result_path, rows)
                completed.add(key)
                print(
                    f"{task} seed={seed} bits={bits} {method}: success={result.success_rate:.3f}",
                    flush=True,
                )

            evaluate(teacher.actor, teacher.normalizer, 32, "fp32", teacher_path)
            for bits in widths:
                quant = QuantConfig(
                    method="qat_finetune",
                    weight_bits=bits,
                    activation_bits=bits,
                    per_channel_weights=True,
                )
                bit_root = task_root / f"w{bits}"
                bit_root.mkdir(parents=True, exist_ok=True)
                ptq_path = bit_root / "ptq.pt"
                if not ptq_path.exists():
                    actor = quantize_actor_post_training(
                        teacher.actor, teacher.config.sac, quant, dataset["inputs"]
                    )
                    source = copy.deepcopy(teacher_source)
                    config = copy.deepcopy(teacher.config)
                    config.quant = quant
                    config.train.init_checkpoint = str(teacher_path)
                    # Fresh SAC actor moments are shared by both online arms.
                    agent = SACAgent(
                        actor.input_dim,
                        actor.action_dim,
                        config.sac,
                        actor_linear_factory=actor_linear_factory(quant),
                    )
                    source["agent"]["actor"] = actor.state_dict()
                    source["agent"]["actor_optimizer"] = agent.actor_optimizer.state_dict()
                    save_checkpoint(
                        ptq_path,
                        config,
                        source["agent"],
                        teacher.normalizer,
                        teacher.dimensions,
                        {"exact_quantized_initialization": True, "teacher_sha256": teacher_hash},
                        0,
                    )
                ptq = load_policy(ptq_path)
                evaluate(
                    ptq.actor,
                    ptq.normalizer,
                    bits,
                    "ptq",
                    ptq_path,
                    collection_steps=len(dataset["inputs"]),
                )
                # Re-evaluate existing conventional QAT checkpoints; never retrain these sweeps.
                for method in ("qat_scratch", "qat_finetune"):
                    historical = Path(
                        f"runs/fetch_{task}_fp32_{method}_w{bits}a{bits}_seed{seed}/checkpoint.pt"
                    )
                    if historical.exists():
                        policy = load_policy(historical)
                        evaluate(
                            policy.actor,
                            policy.normalizer,
                            bits,
                            method + "_historical",
                            historical,
                            rl_steps=load_checkpoint(historical)["total_steps"],
                            teacher_steps=0
                            if method == "qat_scratch"
                            else teacher_source["total_steps"],
                        )

                bc_root = bit_root / "bc"
                bc_config = BCConfig(
                    steps=plan.bc_steps,
                    batch_size=plan.batch_size,
                    learning_rate=plan.bc_lr,
                    kl_weight=plan.kl_weight,
                    seed=seed,
                )
                before_bc = time.perf_counter()
                bc_metadata = train_behavior_cloning(
                    teacher_path,
                    dataset,
                    validation,
                    quant,
                    bc_config,
                    bc_root,
                    resume=(bc_root / "bc_resume.pt").exists(),
                )
                atomic_json(result_dir / f"{task}_seed{seed}_w{bits}_bc.json", bc_metadata)
                bc_path = bc_root / "checkpoint.pt"
                bc = load_policy(bc_path)
                evaluate(
                    bc.actor,
                    bc.normalizer,
                    bits,
                    "kd",
                    bc_path,
                    bc_updates=plan.bc_steps,
                    collection_steps=len(dataset["inputs"]),
                    stage_wall_seconds=time.perf_counter() - before_bc,
                )

                adaptive_path = bit_root / "ptq_adaptive.pt"
                if not adaptive_path.exists():
                    adaptive = load_checkpoint(ptq_path)
                    for key in adaptive["agent"]["actor"]:
                        if key.endswith("input_quantizer.frozen"):
                            adaptive["agent"]["actor"][key].fill_(False)
                    temporary = adaptive_path.with_suffix(".tmp")
                    torch.save(adaptive, temporary)
                    temporary.replace(adaptive_path)
                for method, initial in (
                    ("qat_matched", ptq_path),  # Retained frozen-range ablation; see protocol.
                    ("qat_adaptive", adaptive_path),
                    ("kd_rl", bc_path),
                ):
                    config = copy.deepcopy(teacher.config)
                    config.quant = quant
                    config.output_dir = str(bit_root)
                    config.name = method
                    config.seed = seed
                    config.device = "cpu"
                    config.sac.actor_lr = config.sac.critic_lr = plan.rl_lr
                    config.sac.alpha_lr = 0.0
                    config.sac.batch_size = plan.batch_size
                    config.her.buffer_episodes = 200
                    config.train.init_checkpoint = str(initial)
                    config.train.total_steps = plan.rl_steps
                    config.train.random_steps = 0
                    config.train.update_after = 50
                    config.train.updates_per_step = plan.updates_per_step
                    config.train.eval_interval = 500
                    config.train.eval_episodes = plan.eval_episodes
                    config.train.checkpoint_interval = 500
                    config.train.eval_at_start = True
                    config.eval.seed_offset = plan.development_offset
                    config.eval.episodes = plan.eval_episodes
                    config.eval.bootstrap_resamples = 2000
                    checkpoint_path = config.run_dir / "checkpoint.pt"
                    if (task, seed, bits, method) not in completed:
                        config.train.resume = (config.run_dir / "resume_state.pt").exists()
                        config.run_dir.mkdir(parents=True, exist_ok=True)
                        save_config(config, bit_root / f"{method}_resolved.json")
                        summary = run_post_training(config) if method == "kd_rl" else train(config)
                        final = load_policy(checkpoint_path)
                        evaluate(
                            final.actor,
                            final.normalizer,
                            bits,
                            method,
                            checkpoint_path,
                            rl_steps=summary["total_steps"],
                            bc_updates=plan.bc_steps if method == "kd_rl" else 0,
                            collection_steps=len(dataset["inputs"]),
                            stage_wall_seconds=summary["train_wall_seconds"],
                        )
                usage = resource.getrusage(resource.RUSAGE_SELF)
                atomic_json(
                    result_dir / "resources.json",
                    {
                        "invocation_wall_seconds": time.perf_counter() - start,
                        "peak_rss_bytes": usage.ru_maxrss
                        if sys.platform == "darwin"
                        else usage.ru_maxrss * 1024,
                        "artifact_bytes": sum(
                            p.stat().st_size for p in root.rglob("*") if p.is_file()
                        ),
                        "device": "cpu",
                        "torch_threads": 1,
                    },
                )
    return rows
