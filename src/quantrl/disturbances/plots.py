from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

SEVERITY_LABELS = {
    "action_scale": "fraction of action removed",
    "action_noise": "noise std (action units)",
    "observation_noise": "noise std (raw obs units, m)",
    "goal_shift": "min. goal displacement (m)",
    "action_delay": "delay (steps)",
}


def _types(frame: pd.DataFrame) -> list[str]:
    return [t for t in SEVERITY_LABELS if t in set(frame["disturbance_type"])]


def plot_success(summary: pd.DataFrame, path: Path, stage: str) -> None:
    envs = list(dict.fromkeys(summary["env_id"]))
    types = _types(summary)
    figure, axes = plt.subplots(
        len(envs),
        max(len(types), 1),
        figsize=(3.2 * max(len(types), 1), 2.8 * len(envs)),
        squeeze=False,
        sharey=True,
    )
    for row, env_id in enumerate(envs):
        frame = summary[summary["env_id"] == env_id]
        baseline = frame[frame["disturbance_type"] == "none"]["success_rate"]
        for column, disturbance in enumerate(types):
            axis = axes[row, column]
            part = frame[frame["disturbance_type"] == disturbance]
            for onset, group in part.groupby("onset", dropna=False):
                group = group.sort_values("severity")
                rate = group["success_rate"].to_numpy(float)
                axis.errorbar(
                    group["severity"],
                    rate,
                    yerr=[rate - group["success_ci_low"], group["success_ci_high"] - rate],
                    marker="o",
                    capsize=3,
                    label=f"onset {onset}",
                )
            if len(baseline):
                axis.axhline(float(baseline.iloc[0]), color="gray", ls="--", lw=1)
            axis.set_ylim(-0.05, 1.05)
            axis.set_title(f"{env_id}\n{disturbance}", fontsize=9)
            axis.set_xlabel(SEVERITY_LABELS[disturbance], fontsize=8)
            if column == 0:
                axis.set_ylabel("final-step success")
            axis.legend(fontsize=7)
    figure.suptitle(
        f"Success by disturbance ({stage}; dashed = undisturbed; 95% bootstrap CI)", fontsize=10
    )
    figure.tight_layout()
    figure.savefig(path, dpi=130)
    plt.close(figure)


def plot_distance_trajectories(
    steps: pd.DataFrame, episodes: pd.DataFrame, path: Path, stage: str
) -> None:
    info = episodes.drop_duplicates(["env_id", "condition"]).set_index(["env_id", "condition"])
    envs = list(dict.fromkeys(steps["env_id"]))
    types = _types(episodes)
    figure, axes = plt.subplots(
        len(envs),
        max(len(types), 1),
        figsize=(3.4 * max(len(types), 1), 2.8 * len(envs)),
        squeeze=False,
        sharey="row",
    )
    for row, env_id in enumerate(envs):
        frame = steps[steps["env_id"] == env_id]
        baseline = info.loc[env_id]
        baseline_names = baseline[baseline["disturbance_type"] == "none"].index
        for column, disturbance in enumerate(types):
            axis = axes[row, column]
            names = list(baseline_names) + list(
                baseline[baseline["disturbance_type"] == disturbance].index
            )
            for name in names:
                curve = frame[frame["condition"] == name].groupby("t")["distance"]
                mean = curve.mean()
                style = {"color": "gray", "ls": "--"} if name in baseline_names else {}
                label = "undisturbed" if name in baseline_names else name.split("_sev")[1]
                axis.plot(mean.index, mean.to_numpy() * 100, lw=1.2, label=label, **style)
                onset = baseline.loc[name, "onset"]
                if onset is not None and not (isinstance(onset, float) and np.isnan(onset)):
                    axis.axvline(float(onset), color="k", lw=0.5, alpha=0.3)
            axis.axhline(5.0, color="red", lw=0.8, alpha=0.6)
            axis.set_title(f"{env_id}\n{disturbance}", fontsize=9)
            axis.set_xlabel("state index t")
            if column == 0:
                axis.set_ylabel("mean distance to active goal (cm)")
            axis.legend(fontsize=6)
    figure.suptitle(
        f"Distance to the active goal ({stage}; red = 5 cm success radius; mean over episodes)",
        fontsize=10,
    )
    figure.tight_layout()
    figure.savefig(path, dpi=130)
    plt.close(figure)
