"""
Inference runner that orchestrates the full evaluation pipeline.

This module is the main entry point for programmatic inference. It handles:
1. Configuration loading and validation
2. IsaacGymEnvs environment creation
3. rl_games Runner setup with player factories
4. Checkpoint loading and inference execution
5. Results collection and reporting
"""

import logging
import os
from pathlib import Path
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)


class InferenceRunner:
    """Orchestrates the end-to-end inference and evaluation pipeline.

    This class encapsulates the full workflow described in the IsaacGymEnvs
    Policy Inference and Evaluation pipeline:

    1. **Locate checkpoint** - Validate the .pth file path
    2. **Configure inference** - Build Hydra config with test=True
    3. **Initialize environment and player** - Create Runner with play mode
    4. **Run policy rollout** - Execute the policy in the environment
    5. **Collect results** - Aggregate evaluation metrics

    Args:
        config: Dictionary of configuration parameters (from YAML or CLI).

    Example:
        >>> config = load_config("config/default.yaml")
        >>> config["checkpoint"] = "runs/Ant/nn/Ant.pth"
        >>> runner = InferenceRunner(config)
        >>> runner.run()
    """

    def __init__(self, config: Dict[str, Any]) -> None:
        self.config = config
        self._validate_config()

    def _validate_config(self) -> None:
        """Validate that required configuration parameters are present."""
        checkpoint = self.config.get("checkpoint", "")
        if not checkpoint:
            raise ValueError(
                "No checkpoint path provided. Set 'checkpoint' in the config "
                "or pass --checkpoint on the command line."
            )

        checkpoint_path = Path(checkpoint)
        if not checkpoint_path.exists():
            raise FileNotFoundError(
                f"Checkpoint file not found: {checkpoint_path}\n"
                f"Checkpoints are typically stored in runs/<experiment>/nn/<name>.pth"
            )

        if not checkpoint_path.suffix == ".pth":
            logger.warning(
                "Checkpoint file does not have .pth extension: %s",
                checkpoint_path,
            )

        task = self.config.get("task", "")
        if not task:
            raise ValueError(
                "No task specified. Set 'task' in the config or pass --task "
                "on the command line (e.g., --task Cartpole)."
            )

        logger.info("Configuration validated successfully.")
        logger.info("  Task: %s", task)
        logger.info("  Checkpoint: %s", checkpoint)
        logger.info("  Num envs: %d", self.config.get("num_envs", 64))
        logger.info("  Headless: %s", self.config.get("headless", False))

    def run(self) -> None:
        """Execute the full inference pipeline.

        This method follows the IsaacGymEnvs pattern of using the same
        ``train.py`` entry point with ``test=True``, which causes the
        rl_games Runner to create a Player instead of a training Agent.

        The pipeline steps are:
        1. Import isaacgym (must happen before torch)
        2. Build the rl_games Runner with environment and player factories
        3. Load the training config and checkpoint
        4. Run the player's evaluation loop
        5. Report results
        """
        # Step 1: Import isaacgym (order matters - must be before torch in some setups)
        try:
            import isaacgym  # noqa: F401
        except ImportError:
            raise ImportError(
                "isaacgym is not installed. Please install Isaac Gym Preview Release:\n"
                "  1. Download from https://developer.nvidia.com/isaac-gym\n"
                "  2. pip install -e isaacgym/python\n"
                "See README.md for detailed setup instructions."
            )

        import isaacgymenvs
        from isaacgymenvs.utils.rlgames_utils import (
            RLGPUAlgoObserver,
            RLGPUEnv,
            ComplexObsRLGPUEnv,
            MultiObserver,
        )
        from rl_games.common import env_configurations, vecenv
        from rl_games.torch_runner import Runner
        from rl_games.algos_torch import model_builder
        from isaacgymenvs.learning import amp_continuous, amp_players, amp_models, amp_network_builder
        from isaacgymenvs.tasks import isaacgym_task_map
        from isaacgymenvs.utils.utils import set_np_formatting, set_seed
        from isaacgymenvs.utils.reformat import omegaconf_to_dict
        from omegaconf import OmegaConf, DictConfig
        from hydra import compose, initialize_config_dir
        from hydra.core.global_hydra import GlobalHydra

        logger.info("Step 1: Locating checkpoint at %s", self.config["checkpoint"])
        checkpoint_path = os.path.abspath(self.config["checkpoint"])

        logger.info("Step 2: Configuring inference run (test=True)")
        set_np_formatting()

        # Build Hydra configuration matching the IsaacGymEnvs pattern
        task_name = self.config["task"]
        num_envs = self.config.get("num_envs", 64)
        seed = set_seed(
            self.config.get("seed", 42),
            torch_deterministic=self.config.get("torch_deterministic", False),
        )

        # Create the environment via isaacgymenvs.make or direct task construction
        sim_device = self.config.get("sim_device", "cuda:0")
        rl_device = self.config.get("rl_device", "cuda:0")
        graphics_device_id = self.config.get("graphics_device_id", 0)
        headless = self.config.get("headless", False)

        # Clear any previous Hydra state
        if GlobalHydra.instance().is_initialized():
            GlobalHydra.instance().clear()

        # Initialize Hydra with IsaacGymEnvs config directory
        cfg_dir = os.path.join(os.path.dirname(isaacgymenvs.__file__), "cfg")
        with initialize_config_dir(config_dir=cfg_dir, version_base="1.1"):
            cfg = compose(
                config_name="config",
                overrides=[
                    f"task={task_name}",
                    f"num_envs={num_envs}",
                    f"sim_device={sim_device}",
                    f"rl_device={rl_device}",
                    f"graphics_device_id={graphics_device_id}",
                    f"headless={headless}",
                    f"test=True",
                    f"checkpoint={checkpoint_path}",
                ],
            )

        cfg_dict = omegaconf_to_dict(cfg)

        # Register environment factory
        def create_isaacgym_env(**kwargs):
            return isaacgymenvs.make(
                seed,
                cfg.task_name,
                cfg.task.env.numEnvs,
                cfg.sim_device,
                cfg.rl_device,
                cfg.graphics_device_id,
                cfg.headless,
                cfg.multi_gpu,
                cfg.capture_video,
                cfg.force_render,
                cfg,
                **kwargs,
            )

        env_configurations.register("rlgpu", {
            "vecenv_type": "RLGPU",
            "env_creator": lambda **kwargs: create_isaacgym_env(**kwargs),
        })

        # Register vec-env wrapper
        ige_env_cls = isaacgym_task_map[cfg.task_name]
        dict_cls = (
            ige_env_cls.dict_obs_cls
            if hasattr(ige_env_cls, "dict_obs_cls") and ige_env_cls.dict_obs_cls
            else False
        )

        if dict_cls:
            obs_spec = {}
            actor_net_cfg = cfg.train.params.network
            obs_spec["obs"] = {
                "names": list(actor_net_cfg.inputs.keys()),
                "concat": actor_net_cfg.name != "complex_net",
                "space_name": "observation_space",
            }
            if "central_value_config" in cfg.train.params.config:
                critic_net_cfg = cfg.train.params.config.central_value_config.network
                obs_spec["states"] = {
                    "names": list(critic_net_cfg.inputs.keys()),
                    "concat": critic_net_cfg.name != "complex_net",
                    "space_name": "state_space",
                }
            vecenv.register(
                "RLGPU",
                lambda config_name, num_actors, **kw: ComplexObsRLGPUEnv(
                    config_name, num_actors, obs_spec, **kw
                ),
            )
        else:
            vecenv.register(
                "RLGPU",
                lambda config_name, num_actors, **kw: RLGPUEnv(
                    config_name, num_actors, **kw
                ),
            )

        logger.info("Step 3: Initializing environment and player")

        # Build rl_games Runner
        rlg_config_dict = omegaconf_to_dict(cfg.train)
        train_cfg = rlg_config_dict["params"]["config"]
        train_cfg["device"] = cfg.rl_device
        train_cfg["population_based_training"] = False
        train_cfg["pbt_idx"] = None
        train_cfg["full_experiment_name"] = cfg.get("full_experiment_name", "")

        observers = [RLGPUAlgoObserver()]
        runner = Runner(MultiObserver(observers))

        # Register AMP extensions
        runner.algo_factory.register_builder(
            "amp_continuous",
            lambda **kwargs: amp_continuous.AMPAgent(**kwargs),
        )
        runner.player_factory.register_builder(
            "amp_continuous",
            lambda **kwargs: amp_players.AMPPlayerContinuous(**kwargs),
        )
        model_builder.register_model(
            "continuous_amp",
            lambda network, **kwargs: amp_models.ModelAMPContinuous(network),
        )
        model_builder.register_network(
            "amp",
            lambda **kwargs: amp_network_builder.AMPBuilder(),
        )

        runner.load(rlg_config_dict)
        runner.reset()

        logger.info("Step 4: Running policy rollout and visualization")
        sigma_val = self.config.get("sigma", "")
        runner.run({
            "train": False,
            "play": True,
            "checkpoint": checkpoint_path,
            "sigma": sigma_val if sigma_val else None,
        })

        logger.info("Step 5: Results collection complete")
        logger.info(
            "Inference finished. Check console output above for episode "
            "rewards and step counts."
        )
