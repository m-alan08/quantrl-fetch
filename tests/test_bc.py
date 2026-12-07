import copy

import numpy as np
import pytest
import torch

from quantrl.algos.bc import (
    BCConfig,
    agreement_loss,
    collect_teacher_dataset,
    dataset_sha256,
    train_behavior_cloning,
    validate_seed_splits,
)
from quantrl.algos.post_training import run_post_training
from quantrl.algos.sac import SACAgent
from quantrl.checkpoint import load_checkpoint, load_policy
from quantrl.config import QuantConfig, load_config
from quantrl.envs.factory import make_env
from quantrl.quant.layers import activation_quantizers, actor_linear_factory
from quantrl.quant.qat import initialize_agent_from_checkpoint
from quantrl.training import train


@pytest.fixture(scope="module")
def teacher(tmp_path_factory):
    root = tmp_path_factory.mktemp("bc")
    config = load_config(
        "configs/fetch_reach.json",
        [
            f"output_dir={root}",
            "name=teacher",
            "device=cpu",
            "sac.hidden_sizes=[16]",
            "sac.batch_size=8",
            "train.total_steps=100",
            "train.random_steps=50",
            "train.update_after=50",
            "train.updates_per_step=0.1",
            "train.eval_episodes=1",
            "eval.episodes=1",
            "eval.bootstrap_resamples=10",
            "her.buffer_episodes=4",
        ],
    )
    train(config, verbose=False)
    path = config.run_dir / "checkpoint.pt"
    return path, collect_teacher_dataset(path, [300]), collect_teacher_dataset(path, [400])


def test_collection_normalization_actions_and_repeatability(teacher):
    path, data, _ = teacher
    repeated = collect_teacher_dataset(path, [300])
    assert dataset_sha256(data) == dataset_sha256(repeated)
    policy = load_policy(path)
    np.testing.assert_array_equal(
        data["inputs"], policy.normalizer(data["raw_observations"], data["raw_goals"])
    )
    with torch.no_grad():
        actions = policy.actor.deterministic_action(torch.from_numpy(data["inputs"])).numpy()
    np.testing.assert_allclose(data["actions"], actions, atol=1e-6)
    assert data["inputs"].shape == (50, 13)
    assert np.max(np.abs(data["actions"])) <= 1


def test_seed_isolation_and_config_validation():
    invalid_splits: tuple[dict[str, list[int]], ...] = (
        {"a": [1], "b": [1]},
        {"a": [1, 1]},
        {"a": []},
        {"a": [-1]},
    )
    for splits in invalid_splits:
        with pytest.raises(ValueError):
            validate_seed_splits(**splits)
    for config in (
        BCConfig(steps=0),
        BCConfig(kl_weight=-1),
        BCConfig(learning_rate=float("nan")),
        BCConfig(seed=-1),
    ):
        with pytest.raises(ValueError):
            config.validate()


def test_bc_exact_resume_teacher_immutability_and_checkpoint(teacher, tmp_path):
    path, data, validation = teacher
    teacher_before = path.read_bytes()
    quant = QuantConfig(
        method="qat_finetune", weight_bits=3, activation_bits=3, per_channel_weights=True
    )
    cfg = BCConfig(steps=10, batch_size=8, checkpoint_interval=5)
    full = train_behavior_cloning(path, data, validation, quant, cfg, tmp_path / "full")
    train_behavior_cloning(
        path,
        data,
        validation,
        quant,
        BCConfig(steps=5, batch_size=8, checkpoint_interval=5),
        tmp_path / "split",
    )
    resumed = train_behavior_cloning(
        path, data, validation, quant, cfg, tmp_path / "split", resume=True
    )
    assert resumed == full
    assert path.read_bytes() == teacher_before
    first = load_checkpoint(tmp_path / "full" / "checkpoint.pt")
    second = load_checkpoint(tmp_path / "split" / "checkpoint.pt")
    for key, value in first["agent"]["actor"].items():
        assert torch.equal(value, second["agent"]["actor"][key])
    original = load_checkpoint(path)
    for key, value in original["agent"]["critic"].items():
        assert torch.equal(value, first["agent"]["critic"][key])
    assert first["agent"]["actor_optimizer"]["state"] == {}
    assert all(
        bool(q.initialized)
        for q in activation_quantizers(load_policy(tmp_path / "full" / "checkpoint.pt").actor)
    )
    with pytest.raises(FileExistsError):
        train_behavior_cloning(path, data, validation, quant, cfg, tmp_path / "full")
    changed = copy.deepcopy(data)
    changed["inputs"][0, 0] += 0.1
    with pytest.raises(ValueError, match="provenance"):
        train_behavior_cloning(
            path, changed, validation, quant, cfg, tmp_path / "split", resume=True
        )


def test_quantized_gradient_and_teacher_freezing(teacher):
    path, data, _ = teacher
    teacher_actor = load_policy(path).actor.requires_grad_(False)
    cfg = load_policy(path).config
    agent = SACAgent(
        13,
        4,
        cfg.sac,
        actor_linear_factory=actor_linear_factory(QuantConfig(weight_bits=3, activation_bits=3)),
    )
    x = torch.from_numpy(data["inputs"])
    with torch.no_grad():
        mean, log_std = teacher_actor(x)
    mse, kl = agreement_loss(agent.actor, x, mean, log_std)
    (mse + 0.001 * kl).backward()
    assert all(p.grad is None for p in teacher_actor.parameters())
    gradients = []
    for parameter in agent.actor.parameters():
        assert parameter.grad is not None
        gradients.append(parameter.grad)
    assert torch.stack([g.abs().sum() for g in gradients]).sum() > 0
    assert all(torch.isfinite(g).all() for g in gradients)


def test_bc_rl_handoff_and_her_resume(teacher, tmp_path):
    path, data, validation = teacher
    quant = QuantConfig(method="qat_finetune", weight_bits=4, activation_bits=4)
    train_behavior_cloning(
        path, data, validation, quant, BCConfig(steps=2, batch_size=8), tmp_path / "bc"
    )
    bc_path = tmp_path / "bc" / "checkpoint.pt"
    config = copy.deepcopy(load_policy(bc_path).config)
    config.output_dir = str(tmp_path)
    config.name = "post"
    config.train.init_checkpoint = str(bc_path)
    config.train.random_steps = 0
    config.train.total_steps = 50
    config.train.eval_interval = 50
    policy = load_policy(bc_path)
    agent = SACAgent(13, 4, config.sac, actor_linear_factory=actor_linear_factory(quant))
    env = make_env(config.env)
    try:
        assert (
            initialize_agent_from_checkpoint(
                agent, policy.normalizer, load_checkpoint(bc_path), config, env
            )
            == 0
        )
    finally:
        env.close()
    for key, value in policy.actor.state_dict().items():
        assert torch.equal(value, agent.actor.state_dict()[key])
    run_post_training(config, verbose=False)
    config.train.total_steps = 100
    config.train.resume = True
    resumed = run_post_training(config, verbose=False)
    config.name = "post_full"
    config.train.resume = False
    full = run_post_training(config, verbose=False)
    assert resumed["final_eval"] == full["final_eval"]
    for key, value in load_checkpoint(tmp_path / "post_seed0/checkpoint.pt")["agent"][
        "actor"
    ].items():
        assert torch.equal(
            value, load_checkpoint(config.run_dir / "checkpoint.pt")["agent"]["actor"][key]
        )


@pytest.mark.parametrize(
    "changes",
    [
        {"tasks": {"reach": [3, 3]}},
        {"seeds": [0, 0]},
        {"seeds": [-1]},
        {"collection_offset": 4_000_000},
        {"validation_offset": 7_000_000},
        {"rl_steps": 51},
        {"updates_per_step": 0},
        {"eval_episodes": 0},
    ],
)
def test_experiment_plan_rejects_invalid_or_leaking_configuration(changes):
    from quantrl.distillation_experiment import DistillationPlan

    with pytest.raises(ValueError):
        DistillationPlan(**changes).validate()


def test_gaussian_distribution_matching_is_zero_for_identical_actor(teacher):
    path, data, _ = teacher
    actor = load_policy(path).actor
    x = torch.from_numpy(data["inputs"])
    mean, log_std = actor(x)
    mse, kl = agreement_loss(actor, x, mean.detach(), log_std.detach())
    assert mse.item() == 0
    assert abs(kl.item()) < 1e-6
