#!/usr/bin/env python3
"""Render three fixed matched demonstrations from frozen actors; no policy selection."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import numpy as np

from quantrl.checkpoint import deterministic_policy_function, load_policy
from quantrl.deployment.runtime import DeployedPolicy
from quantrl.envs.factory import make_env
from quantrl.viz.video import draw_label, render_episode


def main():
    output = Path("assets/v1")
    output.mkdir(exist_ok=True, parents=True)
    rows = json.loads(Path("results/distillation_v1/heldout/results.json").read_text())
    kd = next(
        r
        for r in rows
        if r["task"] == "reach" and r["seed"] == 0 and r["bits"] == 4 and r["method"] == "kd"
    )
    teacher = "runs/fetch_reach_fp32_seed0/checkpoint.pt"
    w4 = json.loads(
        Path("results/deployment/workers/heldout/push_fp32__coreml_w4__0.json").read_text()
    )
    failure = min(o["seed"] for o in w4["outcomes"] if not o["success"])
    pairs = [
        (
            "reach_distillation",
            10000000,
            [
                ("FP32 teacher", teacher, False),
                ("Teacher-initialized KD W4A4", kd["checkpoint"], False),
            ],
            "First distillation held-out seed, selected before rendering.",
        ),
        (
            "push_integer_export",
            12000000,
            [
                (
                    "QAT4 reference",
                    "runs/v2/fetch_push_fp32_qat_scratch_w4a4_seed0/checkpoint.pt",
                    False,
                ),
                (
                    "ONNX packed W4 / FP32 compute",
                    "runs/deployment_ort4/push_qat4/ort_packed4",
                    True,
                ),
            ],
            "First deployment held-out seed, selected before rendering.",
        ),
        (
            "push_compression_failure",
            failure,
            [
                ("FP32 teacher", "runs/fetch_push_fp32_seed0/checkpoint.pt", False),
                ("Core ML W4 new PTQ", "runs/deployment_m5/push_fp32/coreml_w4", True),
            ],
            (
                "Lowest saved held-out seed with Core ML W4 failure; deliberately labeled "
                "failure illustration, not a random sample."
            ),
        ),
    ]
    manifest = []
    for name, seed, actors, rule in pairs:
        rendered = []
        sources = []
        for title, path, deployed in actors:
            if deployed:
                actor = DeployedPolicy(path)
                policy: Any
                source = json.loads((Path(path) / "deployment.json").read_text())["checkpoint"]
                loaded = load_policy(source)
                policy = actor
                normalizer = actor.normalizer
            else:
                loaded = load_policy(path)
                policy = deterministic_policy_function(loaded.actor)
                normalizer = loaded.normalizer
            env = make_env(
                loaded.config.env, render_mode="rgb_array", render_width=384, render_height=384
            )
            try:
                frames, success = render_episode(env, policy, normalizer, seed)
            finally:
                env.close()
            rendered.append(
                [
                    draw_label(
                        f,
                        [
                            (title, (20, 35, 55)),
                            (
                                f"Seed {seed}; final: {'success' if success else 'failure'}",
                                (20, 35, 55),
                            ),
                        ],
                    )
                    for f in frames
                ]
            )
            sources.append({"label": title, "path": path, "success_illustration_only": success})
        file = output / f"{name}.mp4"
        imageio.mimsave(
            file,
            [
                np.concatenate([frames[min(i, len(frames) - 1)] for frames in rendered], axis=1)
                for i in range(max(map(len, rendered)))
            ],
            fps=25,
            codec="libx264",
            quality=7,
            macro_block_size=16,
        )
        manifest.append(
            {
                "file": str(file),
                "seed": seed,
                "selection_rule": rule,
                "actors": sources,
                "purpose": (
                    "Fixed visual illustration; excluded from reported evaluation counts "
                    "and performance estimates."
                ),
            }
        )
    (output / "media_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
