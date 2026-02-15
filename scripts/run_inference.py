#!/usr/bin/env python3
"""
Run policy inference on an IsaacGymEnvs environment.

This is the main entry point for evaluating a trained RL policy checkpoint.
It loads the checkpoint, creates the environment in test mode, and runs
the policy for evaluation or visualization.

Usage:
    # Basic inference with viewer
    python scripts/run_inference.py --task Cartpole --checkpoint runs/Cartpole/nn/Cartpole.pth

    # Headless batch evaluation with many environments
    python scripts/run_inference.py --task Ant --checkpoint runs/Ant/nn/Ant.pth \
        --headless --num-envs 1024

    # Use a config file
    python scripts/run_inference.py --config config/default.yaml \
        --checkpoint runs/Humanoid/nn/Humanoid.pth

    # Show all options
    python scripts/run_inference.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils.config import load_config, merge_cli_overrides
from src.utils.logging_setup import setup_logging
from src.inference.runner import InferenceRunner

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # Config file
    parser.add_argument(
        "--config",
        type=str,
        default="config/default.yaml",
        help="Path to YAML configuration file (default: config/default.yaml)",
    )

    # Required parameters (override config)
    parser.add_argument(
        "--task",
        type=str,
        default=None,
        help="IsaacGymEnvs task name (e.g., Cartpole, Ant, Humanoid, ShadowHand)",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Path to trained .pth checkpoint file",
    )

    # Environment settings
    parser.add_argument(
        "--num-envs",
        type=int,
        default=None,
        help="Number of parallel environments (default: 64)",
    )
    parser.add_argument(
        "--sim-device",
        type=str,
        default=None,
        help="Simulation device (default: cuda:0)",
    )
    parser.add_argument(
        "--rl-device",
        type=str,
        default=None,
        help="RL/inference device (default: cuda:0)",
    )

    # Inference settings
    parser.add_argument(
        "--headless",
        action="store_true",
        default=None,
        help="Run without viewer (for batch evaluation)",
    )
    parser.add_argument(
        "--deterministic",
        action="store_true",
        default=None,
        help="Use deterministic policy (no sampling noise)",
    )
    parser.add_argument(
        "--sigma",
        type=str,
        default=None,
        help="Override exploration noise sigma",
    )

    # Output settings
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Directory for saving evaluation results",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default=None,
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity level",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # Load config file
    config_path = Path(args.config)
    if config_path.exists():
        config = load_config(str(config_path))
    else:
        logger.warning("Config file %s not found, using defaults", config_path)
        config = {}

    # Merge CLI overrides
    cli_overrides = {
        "task": args.task,
        "checkpoint": args.checkpoint,
        "num_envs": args.num_envs,
        "sim_device": args.sim_device,
        "rl_device": args.rl_device,
        "headless": args.headless,
        "deterministic": args.deterministic,
        "sigma": args.sigma,
        "output_dir": args.output_dir,
        "log_level": args.log_level,
    }
    config = merge_cli_overrides(config, cli_overrides)

    # Setup logging
    setup_logging(config.get("log_level", "INFO"))
    logger.info("IsaacGymEnvs Policy Inference and Evaluation")
    logger.info("-" * 50)

    # Run inference
    runner = InferenceRunner(config)
    runner.run()

    logger.info("Done.")


if __name__ == "__main__":
    main()
