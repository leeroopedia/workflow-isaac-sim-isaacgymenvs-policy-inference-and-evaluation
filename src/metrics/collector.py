"""
Metrics collector for evaluation episodes.

Collects per-episode statistics from the IsaacGymEnvs environment info
dict and aggregates them for reporting. Works with both standard
environments (which report rewards/steps) and task-specific environments
that provide additional metrics (e.g., consecutive successes, goal
distances).
"""

import logging
from collections import defaultdict, deque
from typing import Any, Dict, List, Optional

import torch

logger = logging.getLogger(__name__)


class MetricsCollector:
    """Collects and aggregates evaluation metrics from environment info dicts.

    The IsaacGymEnvs environments provide metrics through two mechanisms:

    1. **Episode info**: Sent via ``info['episode']`` when episodes complete,
       containing per-episode statistics like rewards and lengths.
    2. **Direct info**: Scalar values in the info dict that are logged
       every step (e.g., ``info['consecutiveSuccesses']``).

    This collector mirrors the ``RLGPUAlgoObserver.process_infos()`` pattern
    from IsaacGymEnvs but stores results for structured output rather than
    writing to TensorBoard.

    Args:
        max_episodes: Maximum number of episodes to track in the rolling
            buffer. Set to 0 for unlimited.

    Example:
        >>> collector = MetricsCollector(max_episodes=100)
        >>> for step in range(1000):
        ...     obs, reward, done, info = env.step(action)
        ...     done_indices = done.nonzero(as_tuple=False)
        ...     collector.process_infos(info, done_indices)
        >>> print(collector.summary())
    """

    def __init__(self, max_episodes: int = 0) -> None:
        self.max_episodes = max_episodes

        # Per-episode metrics (populated when episodes end)
        self.episode_rewards: List[float] = []
        self.episode_lengths: List[int] = []
        self.episode_custom_metrics: Dict[str, List[float]] = defaultdict(list)

        # Cumulative per-environment buffers
        self._cumulative_buffers: Dict[str, Any] = {}
        self._cumulative_avgs: Dict[str, deque] = {}

        # Direct scalar metrics (latest values)
        self.direct_metrics: Dict[str, float] = {}

    def process_infos(
        self,
        infos: Dict[str, Any],
        done_indices: torch.Tensor,
    ) -> None:
        """Process environment info dict and extract metrics.

        This follows the same pattern as ``RLGPUAlgoObserver.process_infos``
        in IsaacGymEnvs.

        Args:
            infos: Info dict returned by ``env.step()``.
            done_indices: Tensor of environment indices that completed
                this step.
        """
        if not isinstance(infos, dict):
            return

        # Process episode-level metrics
        if "episode" in infos:
            ep_info = infos["episode"]
            for key, value in ep_info.items():
                if isinstance(value, torch.Tensor):
                    value = value.mean().item()
                self.episode_custom_metrics[key].append(value)

        # Process cumulative metrics
        if "episode_cumulative" in infos:
            for key, value in infos["episode_cumulative"].items():
                if key not in self._cumulative_buffers:
                    self._cumulative_buffers[key] = torch.zeros_like(value)
                self._cumulative_buffers[key] += value

                for done_idx in done_indices:
                    idx = done_idx.item()
                    if key not in self._cumulative_avgs:
                        maxlen = self.max_episodes if self.max_episodes > 0 else None
                        self._cumulative_avgs[key] = deque(maxlen=maxlen)
                    self._cumulative_avgs[key].append(
                        self._cumulative_buffers[key][idx].item()
                    )
                    self._cumulative_buffers[key][idx] = 0

        # Process direct scalar metrics
        for k, v in infos.items():
            if k in ("episode", "episode_cumulative"):
                continue
            if isinstance(v, (int, float)):
                self.direct_metrics[k] = v
            elif isinstance(v, torch.Tensor) and v.dim() == 0:
                self.direct_metrics[k] = v.item()

    def record_episode(self, reward: float, length: int) -> None:
        """Manually record an episode result.

        Args:
            reward: Total cumulative reward for the episode.
            length: Number of steps in the episode.
        """
        self.episode_rewards.append(reward)
        self.episode_lengths.append(length)

    @property
    def n_episodes(self) -> int:
        """Number of completed episodes recorded."""
        return len(self.episode_rewards)

    @property
    def mean_reward(self) -> float:
        """Mean reward across all recorded episodes."""
        if not self.episode_rewards:
            return 0.0
        return sum(self.episode_rewards) / len(self.episode_rewards)

    @property
    def mean_length(self) -> float:
        """Mean episode length across all recorded episodes."""
        if not self.episode_lengths:
            return 0.0
        return sum(self.episode_lengths) / len(self.episode_lengths)

    def summary(self) -> Dict[str, Any]:
        """Generate a summary dict of all collected metrics.

        Returns:
            Dictionary with aggregate statistics including mean/min/max
            rewards and lengths, plus any custom metrics.
        """
        result: Dict[str, Any] = {
            "n_episodes": self.n_episodes,
        }

        if self.episode_rewards:
            result["mean_reward"] = self.mean_reward
            result["min_reward"] = min(self.episode_rewards)
            result["max_reward"] = max(self.episode_rewards)
            result["std_reward"] = self._std(self.episode_rewards)

        if self.episode_lengths:
            result["mean_length"] = self.mean_length
            result["min_length"] = min(self.episode_lengths)
            result["max_length"] = max(self.episode_lengths)

        # Include custom metrics
        for key, values in self.episode_custom_metrics.items():
            if values:
                result[f"mean_{key}"] = sum(values) / len(values)

        # Include cumulative averages
        for key, dq in self._cumulative_avgs.items():
            if dq:
                vals = list(dq)
                result[f"cumulative_mean_{key}"] = sum(vals) / len(vals)

        # Include latest direct metrics
        for key, value in self.direct_metrics.items():
            result[f"direct_{key}"] = value

        return result

    @staticmethod
    def _std(values: List[float]) -> float:
        """Compute standard deviation of a list of values."""
        if len(values) < 2:
            return 0.0
        mean = sum(values) / len(values)
        variance = sum((v - mean) ** 2 for v in values) / (len(values) - 1)
        return variance**0.5
