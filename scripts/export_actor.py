#!/usr/bin/env python3
import argparse
from pathlib import Path

from quantrl.deployment.export import BACKENDS, export_actor


def main():
    parser = argparse.ArgumentParser(description="Export a deterministic actor without retraining.")
    parser.add_argument("checkpoint")
    parser.add_argument("--backend", choices=BACKENDS, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    export_actor(args.checkpoint, args.output, args.backend)


if __name__ == "__main__":
    main()
