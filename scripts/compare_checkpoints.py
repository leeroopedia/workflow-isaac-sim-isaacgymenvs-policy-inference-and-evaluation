#!/usr/bin/env python3
"""
Compare evaluation metrics across multiple checkpoints.

Runs inference on multiple checkpoints for the same task and produces
a comparison table. Useful for evaluating different training runs or
checkpoints from different training stages.

Usage:
    python scripts/compare_checkpoints.py --task Ant \
        --checkpoints runs/Ant_v1/nn/Ant.pth runs/Ant_v2/nn/Ant.pth \
        --num-envs 256 --headless

    python scripts/compare_checkpoints.py --help
"""

import argparse
import logging
import sys
from pathlib import Path
from typing import List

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
        "--task",
        type=str,
        required=True,
        help="IsaacGymEnvs task name (must be the same for all checkpoints)",
    )
    parser.add_argument(
        "--checkpoints",
        type=str,
        nargs="+",
        required=True,
        help="Paths to .pth checkpoint files to compare",
    )
    parser.add_argument(
        "--num-envs",
        type=int,
        default=256,
        help="Number of parallel environments (default: 256)",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run without viewer",
    )

    return parser.parse_args()


def validate_checkpoints(checkpoint_paths: List[str]) -> List[str]:
    """Validate that all checkpoint files exist."""
    valid = []
    for path in checkpoint_paths:
        if CheckpointLocator.validate(path):
            valid.append(path)
        else:
            logger.warning("Skipping invalid checkpoint: %s", path)
    return valid


def main() -> None:
    setup_logging("INFO")
    args = parse_args()

    # Validate checkpoints
    valid_checkpoints = validate_checkpoints(args.checkpoints)
    if not valid_checkpoints:
        logger.error("No valid checkpoints found. Exiting.")
        sys.exit(1)

    logger.info("Comparing %d checkpoints for task '%s'", len(valid_checkpoints), args.task)

    # Print comparison header
    print(f"\nCheckpoint Comparison for {args.task}")
    print("=" * 70)
    print(f"{'Checkpoint':<40} {'Size (MB)':<12} {'Experiment'}")
    print("-" * 70)

    locator = CheckpointLocator()
    for cp_path in valid_checkpoints:
        info = locator.inspect(cp_path)
        print(f"{Path(cp_path).name:<40} {info.file_size_mb:<12.2f} {info.experiment_name}")

    print()
    print("To run inference on each checkpoint, execute:")
    print()
    for cp_path in valid_checkpoints:
        headless_flag = " --headless" if args.headless else ""
        print(
            f"  python scripts/run_inference.py --task {args.task} "
            f"--checkpoint {cp_path} --num-envs {args.num_envs}{headless_flag}"
        )
    print()


if __name__ == "__main__":
    main()
