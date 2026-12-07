from __future__ import annotations

import argparse
from pathlib import Path

from quantrl.disturbances.detector_eval import load_detector_experiment, run_detector_evaluation


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate the progress-deficit detector offline on saved trajectories."
    )
    parser.add_argument("--config", default="configs/detectors/progress_deficit_grid.json")
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Default: <source>/detectors/<name>",
    )
    arguments = parser.parse_args()
    experiment = load_detector_experiment(arguments.config)
    output_dir = (
        Path(arguments.output_dir).expanduser()
        if arguments.output_dir
        else Path(experiment.source).expanduser() / "detectors" / experiment.name
    )
    for key, path in run_detector_evaluation(
        experiment, output_dir, Path(arguments.config)
    ).items():
        print(f"{key}: {path}")


if __name__ == "__main__":
    main()
