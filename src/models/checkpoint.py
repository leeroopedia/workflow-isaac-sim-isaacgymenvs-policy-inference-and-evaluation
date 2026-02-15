"""
Checkpoint locator and validator.

Trained policy checkpoints in IsaacGymEnvs follow a specific directory
convention. This module provides utilities to locate, validate, and
inspect checkpoint files.
"""

import logging
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import torch

logger = logging.getLogger(__name__)


@dataclass
class CheckpointInfo:
    """Metadata about a discovered checkpoint file.

    Attributes:
        path: Absolute path to the .pth file.
        experiment_name: Name of the training experiment.
        file_size_mb: Size of the checkpoint in megabytes.
        keys: Top-level keys in the checkpoint state dict.
    """

    path: str
    experiment_name: str
    file_size_mb: float
    keys: List[str]


class CheckpointLocator:
    """Locate and validate IsaacGymEnvs training checkpoints.

    IsaacGymEnvs stores checkpoints in the following structure::

        runs/
        └── <experiment_name>/
            └── nn/
                ├── <experiment_name>.pth          # Best checkpoint
                ├── last_<experiment_name>ep<N>rew[<R>].pth  # Periodic saves
                └── ...

    For Population-Based Training (PBT), best checkpoints are in::

        pbt_workspace/best0/<experiment_name>.pth

    Args:
        search_root: Root directory to search for checkpoints.
            Defaults to the current working directory.

    Example:
        >>> locator = CheckpointLocator("runs/")
        >>> checkpoints = locator.find_all()
        >>> for cp in checkpoints:
        ...     print(f"{cp.experiment_name}: {cp.path} ({cp.file_size_mb:.1f} MB)")
    """

    def __init__(self, search_root: str = ".") -> None:
        self.search_root = Path(search_root)

    def find_all(self) -> List[CheckpointInfo]:
        """Find all .pth checkpoint files under the search root.

        Returns:
            List of CheckpointInfo objects sorted by modification time
            (most recent first).
        """
        checkpoints = []

        for pth_file in self.search_root.rglob("*.pth"):
            try:
                info = self.inspect(str(pth_file))
                checkpoints.append(info)
            except Exception as e:
                logger.warning("Could not inspect %s: %s", pth_file, e)

        checkpoints.sort(key=lambda c: os.path.getmtime(c.path), reverse=True)
        logger.info("Found %d checkpoints under %s", len(checkpoints), self.search_root)
        return checkpoints

    def inspect(self, checkpoint_path: str) -> CheckpointInfo:
        """Inspect a checkpoint file and extract metadata.

        Args:
            checkpoint_path: Path to a .pth checkpoint file.

        Returns:
            CheckpointInfo with metadata about the checkpoint.

        Raises:
            FileNotFoundError: If the checkpoint file does not exist.
            RuntimeError: If the file cannot be loaded as a PyTorch checkpoint.
        """
        path = Path(checkpoint_path)
        if not path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {path}")

        # Extract experiment name from directory structure
        # Expected: runs/<experiment>/nn/<file>.pth
        experiment_name = self._extract_experiment_name(path)

        # Get file size
        file_size_mb = path.stat().st_size / (1024 * 1024)

        # Load checkpoint to inspect keys (map to CPU to avoid GPU memory)
        try:
            checkpoint = torch.load(str(path), map_location="cpu", weights_only=False)
            keys = list(checkpoint.keys()) if isinstance(checkpoint, dict) else ["<tensor>"]
        except Exception as e:
            raise RuntimeError(f"Failed to load checkpoint {path}: {e}")

        return CheckpointInfo(
            path=str(path.resolve()),
            experiment_name=experiment_name,
            file_size_mb=file_size_mb,
            keys=keys,
        )

    @staticmethod
    def validate(checkpoint_path: str) -> bool:
        """Check that a checkpoint file exists and is a valid .pth file.

        Args:
            checkpoint_path: Path to the checkpoint file.

        Returns:
            True if the checkpoint is valid, False otherwise.
        """
        path = Path(checkpoint_path)
        if not path.exists():
            logger.error("Checkpoint does not exist: %s", path)
            return False

        if path.suffix != ".pth":
            logger.warning("Checkpoint does not have .pth extension: %s", path)

        try:
            torch.load(str(path), map_location="cpu", weights_only=False)
            return True
        except Exception as e:
            logger.error("Checkpoint is not a valid PyTorch file: %s (%s)", path, e)
            return False

    @staticmethod
    def _extract_experiment_name(path: Path) -> str:
        """Extract the experiment name from a checkpoint file path.

        Tries the standard IsaacGymEnvs convention of
        ``runs/<experiment_name>/nn/<file>.pth``.

        Args:
            path: Path to the checkpoint file.

        Returns:
            Experiment name string, or "unknown" if it cannot be determined.
        """
        parts = path.parts
        # Look for the "nn" directory and take the parent as experiment name
        for i, part in enumerate(parts):
            if part == "nn" and i > 0:
                return parts[i - 1]

        # Fallback: use the stem of the file
        return path.stem
