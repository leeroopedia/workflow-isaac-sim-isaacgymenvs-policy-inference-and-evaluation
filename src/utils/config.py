"""
Configuration loading and merging utilities.

Loads YAML configuration files and merges them with command-line
overrides. This provides a simpler alternative to Hydra for the
standalone inference scripts, while the InferenceRunner uses
Hydra internally for IsaacGymEnvs compatibility.
"""

import logging
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

logger = logging.getLogger(__name__)


def load_config(config_path: str) -> Dict[str, Any]:
    """Load a YAML configuration file.

    Args:
        config_path: Path to the YAML configuration file.

    Returns:
        Dictionary of configuration parameters.

    Raises:
        FileNotFoundError: If the config file does not exist.
        yaml.YAMLError: If the file contains invalid YAML.
    """
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")

    with open(path, "r") as f:
        config = yaml.safe_load(f)

    if config is None:
        config = {}

    logger.info("Loaded configuration from %s", path)
    return config


def merge_cli_overrides(
    config: Dict[str, Any],
    overrides: Dict[str, Any],
) -> Dict[str, Any]:
    """Merge CLI argument overrides into a configuration dict.

    CLI overrides take precedence over config file values. Only non-None
    override values are applied.

    Args:
        config: Base configuration dictionary.
        overrides: Dictionary of override key-value pairs from CLI args.

    Returns:
        Merged configuration dictionary.
    """
    merged = dict(config)

    for key, value in overrides.items():
        if value is not None:
            if key in merged:
                logger.debug("Overriding config[%s]: %s -> %s", key, merged[key], value)
            merged[key] = value

    return merged
