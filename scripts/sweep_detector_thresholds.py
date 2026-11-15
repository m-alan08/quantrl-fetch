from __future__ import annotations

import argparse
from pathlib import Path

from quantrl.disturbances.threshold_sweep import load_sweep_config, run_sweep


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Threshold-free matched-FPR comparison of the FetchPush detectors."
    )
    parser.add_argument("--config", default="configs/detectors/threshold_sweep_push.json")
    parser.add_argument("--output-dir", default=None, help="Default: <source>/detectors/<name>")
    arguments = parser.parse_args()
    config = load_sweep_config(arguments.config)
    output_dir = (
        Path(arguments.output_dir).expanduser()
        if arguments.output_dir
        else Path(config.source).expanduser() / "detectors" / config.name
    )
    for key, path in run_sweep(config, output_dir, Path(arguments.config)).items():
        print(f"{key}: {path}")


if __name__ == "__main__":
    main()
