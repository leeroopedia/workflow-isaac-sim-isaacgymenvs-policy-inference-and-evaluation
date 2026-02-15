"""
Metrics reporter for evaluation results.

Formats and outputs evaluation metrics to the console and optionally
to CSV files for further analysis.
"""

import csv
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


class MetricsReporter:
    """Formats and saves evaluation metrics.

    Supports two output modes:
    - **Console**: Prints a formatted summary table to the logger.
    - **CSV**: Saves per-episode and aggregate metrics to CSV files.

    Args:
        output_dir: Directory for saving CSV outputs. Created if it
            does not exist.

    Example:
        >>> reporter = MetricsReporter(output_dir="results/ant_eval")
        >>> reporter.print_summary(collector.summary())
        >>> reporter.save_csv(
        ...     per_episode=[{"reward": 1234.5, "steps": 1000}],
        ...     summary=collector.summary(),
        ... )
    """

    def __init__(self, output_dir: Optional[str] = None) -> None:
        self.output_dir = Path(output_dir) if output_dir else None
        if self.output_dir:
            self.output_dir.mkdir(parents=True, exist_ok=True)

    def print_summary(self, summary: Dict[str, Any]) -> None:
        """Print a formatted summary of evaluation metrics.

        Args:
            summary: Dictionary of metric names to values, as returned
                by ``MetricsCollector.summary()``.
        """
        logger.info("=" * 60)
        logger.info("  EVALUATION RESULTS")
        logger.info("=" * 60)

        for key, value in summary.items():
            if isinstance(value, float):
                logger.info("  %-30s %10.4f", key, value)
            else:
                logger.info("  %-30s %10s", key, str(value))

        logger.info("=" * 60)

    def save_csv(
        self,
        per_episode: List[Dict[str, Any]],
        summary: Dict[str, Any],
        prefix: str = "eval",
    ) -> Optional[str]:
        """Save metrics to CSV files.

        Creates two files:
        - ``<prefix>_episodes.csv``: Per-episode metrics
        - ``<prefix>_summary.csv``: Aggregate statistics

        Args:
            per_episode: List of dicts, one per episode, with metric values.
            summary: Aggregate summary dict.
            prefix: Filename prefix for the CSV files.

        Returns:
            Path to the output directory, or None if output_dir is not set.
        """
        if not self.output_dir:
            logger.warning("No output directory configured; skipping CSV save.")
            return None

        # Save per-episode metrics
        if per_episode:
            episodes_path = self.output_dir / f"{prefix}_episodes.csv"
            fieldnames = list(per_episode[0].keys())
            with open(episodes_path, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(per_episode)
            logger.info("Per-episode metrics saved to %s", episodes_path)

        # Save summary metrics
        summary_path = self.output_dir / f"{prefix}_summary.csv"
        with open(summary_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["metric", "value"])
            for key, value in summary.items():
                writer.writerow([key, value])
        logger.info("Summary metrics saved to %s", summary_path)

        return str(self.output_dir)
