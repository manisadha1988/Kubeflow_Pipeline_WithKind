"""Command-line entry point: `health-habits <command>` or `python -m health_habits <command>`."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from health_habits.config import load_config
from health_habits.workflow import generate_dataset, train


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="health-habits", description=__doc__)
    parser.add_argument("--config", type=Path, default=None, help="Path to a config YAML (default: configs/config.yaml)")
    parser.add_argument("-v", "--verbose", action="store_true", help="Enable debug logging")

    subparsers = parser.add_subparsers(dest="command", required=True)

    generate = subparsers.add_parser("generate-data", help="Create the synthetic raw dataset")
    generate.add_argument("--force", action="store_true", help="Overwrite an existing raw CSV")

    subparsers.add_parser("train", help="Clean, engineer features, split, train and evaluate")

    subparsers.add_parser("all", help="generate-data (if missing) followed by train")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)-8s %(name)s: %(message)s",
    )
    config = load_config(args.config)

    try:
        if args.command == "generate-data":
            generate_dataset(config, force=args.force)
        elif args.command == "train":
            train(config)
        elif args.command == "all":
            generate_dataset(config)
            train(config)
    except (FileNotFoundError, ValueError) as error:
        logging.getLogger("health_habits").error("%s", error)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
