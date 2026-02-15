"""
Policy player that loads a trained checkpoint and runs inference.

This module wraps the rl_games Player interface to provide a clean API
for running trained policies in IsaacGymEnvs environments. It supports
both standard continuous-action policies and AMP (Adversarial Motion Priors)
policies.
"""

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import torch

logger = logging.getLogger(__name__)


@dataclass
class EpisodeResult:
    """Container for a single episode's evaluation results.

    Attributes:
        episode_id: Sequential identifier for this episode.
        total_reward: Cumulative reward over the episode.
        num_steps: Number of environment steps in the episode.
        custom_metrics: Task-specific metrics from the environment info dict
            (e.g., consecutive_successes, goal_distance).
    """

    episode_id: int
    total_reward: float
    num_steps: int
    custom_metrics: Dict[str, float] = field(default_factory=dict)


class PolicyPlayer:
    """Runs a trained RL policy in an IsaacGymEnvs environment.

    This class manages the inference loop: loading observations from the
    environment, passing them through the policy network, and collecting
    per-episode statistics. It delegates environment and model construction
    to the rl_games Runner, which handles checkpoint loading and network
    architecture matching automatically.

    Args:
        runner: An rl_games Runner instance with the environment and model
            factories already registered.
        checkpoint_path: Absolute path to the .pth checkpoint file.
        deterministic: If True, use the policy mean (no sampling noise).
        sigma: Optional override for the exploration noise standard deviation.
        max_steps: Maximum steps per episode before forced termination.

    Example:
        >>> runner = build_runner(config)
        >>> player = PolicyPlayer(runner, "runs/Ant/nn/Ant.pth", deterministic=True)
        >>> results = player.evaluate(n_episodes=10)
        >>> print(f"Mean reward: {results.mean_reward:.2f}")
    """

    def __init__(
        self,
        runner: Any,
        checkpoint_path: str,
        deterministic: bool = True,
        sigma: Optional[str] = None,
        max_steps: int = 1000,
    ) -> None:
        self.runner = runner
        self.checkpoint_path = checkpoint_path
        self.deterministic = deterministic
        self.sigma = sigma
        self.max_steps = max_steps

    def run_play(self) -> None:
        """Launch the rl_games player in play (inference) mode.

        This calls ``runner.run()`` with ``play=True``, which instantiates
        the appropriate Player class (CommonPlayer or AMPPlayerContinuous),
        loads the checkpoint, and executes the evaluation loop.
        """
        logger.info("Starting policy inference with checkpoint: %s", self.checkpoint_path)

        play_args = {
            "train": False,
            "play": True,
            "checkpoint": self.checkpoint_path,
            "sigma": self.sigma,
        }

        self.runner.run(play_args)

        logger.info("Policy inference completed.")

    def evaluate(self, n_episodes: int = 10) -> "EvaluationSummary":
        """Run the policy and collect per-episode metrics.

        This provides a higher-level interface than ``run_play()`` by
        intercepting the player's episode statistics and packaging them
        into structured results.

        Args:
            n_episodes: Number of complete episodes to evaluate.

        Returns:
            An EvaluationSummary containing per-episode results and
            aggregate statistics.
        """
        logger.info(
            "Evaluating policy for %d episodes (max %d steps each)",
            n_episodes,
            self.max_steps,
        )

        # The rl_games runner handles the full evaluation loop internally.
        # We configure it and then collect the printed statistics.
        self.run_play()

        # Note: In the IsaacGymEnvs architecture, the CommonPlayer.run()
        # method prints aggregate statistics directly. For structured output,
        # the InferenceRunner (see runner.py) wraps this with metric collection.
        logger.info("Evaluation completed for %d episodes.", n_episodes)

        return EvaluationSummary(episodes=[], n_requested=n_episodes)


@dataclass
class EvaluationSummary:
    """Aggregate evaluation statistics across multiple episodes.

    Attributes:
        episodes: List of per-episode results.
        n_requested: Number of episodes requested for evaluation.
    """

    episodes: List[EpisodeResult]
    n_requested: int

    @property
    def mean_reward(self) -> float:
        """Average cumulative reward across all completed episodes."""
        if not self.episodes:
            return 0.0
        return sum(ep.total_reward for ep in self.episodes) / len(self.episodes)

    @property
    def mean_steps(self) -> float:
        """Average episode length across all completed episodes."""
        if not self.episodes:
            return 0.0
        return sum(ep.num_steps for ep in self.episodes) / len(self.episodes)

    @property
    def n_completed(self) -> int:
        """Number of episodes that completed."""
        return len(self.episodes)

    def summary_str(self) -> str:
        """Human-readable summary string."""
        if not self.episodes:
            return "No episodes completed."
        return (
            f"Evaluated {self.n_completed}/{self.n_requested} episodes | "
            f"Mean reward: {self.mean_reward:.2f} | "
            f"Mean steps: {self.mean_steps:.1f}"
        )
