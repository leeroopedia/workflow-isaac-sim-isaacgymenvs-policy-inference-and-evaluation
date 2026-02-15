#!/usr/bin/env python3
"""
Inspect a trained checkpoint file.

Displays metadata about a .pth checkpoint including its keys, file size,
and experiment name. Useful for verifying checkpoints before running
inference.

Usage:
    python scripts/inspect_checkpoint.py runs/Ant/nn/Ant.pth
    python scripts/inspect_checkpoint.py --search-dir runs/
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.models.checkpoint import CheckpointLocator
from src.utils.logging_setup import setup_logging

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument(
        "checkpoint",
        type=str,
        nargs="?",
        default=None,
        help="Path to a specific .pth checkpoint to inspect",
    )
    parser.add_argument(
        "--search-dir",
        type=str,
        default=None,
        help="Search for all checkpoints under this directory",
    )

    return parser.parse_args()


def main() -> None:
    setup_logging("INFO")
    args = parse_args()

    if args.checkpoint:
        # Inspect a specific checkpoint
        locator = CheckpointLocator()
        try:
            info = locator.inspect(args.checkpoint)
            print(f"\nCheckpoint: {info.path}")
            print(f"  Experiment: {info.experiment_name}")
            print(f"  Size: {info.file_size_mb:.2f} MB")
            print(f"  Keys: {', '.join(info.keys)}")
            print()
        except FileNotFoundError as e:
            logger.error(str(e))
            sys.exit(1)
        except RuntimeError as e:
            logger.error(str(e))
            sys.exit(1)

    elif args.search_dir:
        # Search for all checkpoints
        locator = CheckpointLocator(args.search_dir)
        checkpoints = locator.find_all()

        if not checkpoints:
            print(f"\nNo .pth checkpoints found under {args.search_dir}")
            sys.exit(0)

        print(f"\nFound {len(checkpoints)} checkpoints under {args.search_dir}:\n")
        print(f"{'Experiment':<30} {'Size (MB)':<12} {'Path'}")
        print("-" * 80)
        for cp in checkpoints:
            print(f"{cp.experiment_name:<30} {cp.file_size_mb:<12.2f} {cp.path}")
        print()

    else:
        print("Provide either a checkpoint path or --search-dir. Use --help for details.")
        sys.exit(1)


if __name__ == "__main__":
    main()
