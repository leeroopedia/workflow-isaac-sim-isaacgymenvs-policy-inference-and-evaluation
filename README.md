# IsaacGymEnvs Policy Inference and Evaluation

> Load trained RL policy checkpoints and run inference in GPU-accelerated Isaac Gym environments for evaluation, visualization, and metric collection.

## Overview

### What is this?

This workflow provides a structured pipeline for taking a trained reinforcement learning policy (a `.pth` checkpoint file) and running it in an Isaac Gym simulation environment. Instead of training, the policy executes its learned behavior so you can measure its performance, watch it in action, or record videos.

### Why use this?

After training an RL policy with IsaacGymEnvs, you need to verify that it actually works. This workflow handles the configuration plumbing required to load a checkpoint, recreate the matching environment, and run the policy in evaluation mode. Without it, you would need to manually configure the rl_games Runner, match all training hyperparameters, and handle the test/play mode flags yourself.

### When to use this?

Use this workflow when you have completed an RL training run and want to:

- Evaluate a checkpoint's performance (mean reward, success rate)
- Visually inspect learned behaviors in the Isaac Gym viewer
- Compare multiple checkpoints from different training stages or seeds
- Run headless batch evaluation across many parallel environments
- Record demonstration videos of trained policies

**Example use cases:**
- Evaluate an Ant locomotion policy after PPO training
- Visually inspect a ShadowHand manipulation policy's dexterity
- Benchmark multiple Humanoid checkpoints from a hyperparameter sweep
- Validate Factory assembly task success rates before sim-to-real transfer

---

## Quick Start

### Prerequisites

- **NVIDIA GPU** with CUDA support
- **Python 3.8+**
- **Isaac Gym Preview Release** (download from [NVIDIA Developer](https://developer.nvidia.com/isaac-gym))
- **IsaacGymEnvs** installed (`pip install -e .` from the IsaacGymEnvs repository)
- A trained `.pth` checkpoint file

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-isaac-sim-isaacgymenvs-policy-inference-and-evaluation.git
cd workflow-isaac-sim-isaacgymenvs-policy-inference-and-evaluation
pip install -r requirements.txt
```

### Basic Usage

```bash
# Run inference with the viewer (default: 64 environments)
python scripts/run_inference.py \
    --task Cartpole \
    --checkpoint runs/Cartpole/nn/Cartpole.pth

# Headless batch evaluation (no viewer, many environments)
python scripts/run_inference.py \
    --task Ant \
    --checkpoint runs/Ant/nn/Ant.pth \
    --headless \
    --num-envs 1024

# Use a preset config file
python scripts/run_inference.py \
    --config config/headless_eval.yaml \
    --checkpoint runs/Ant/nn/Ant.pth
```

---

## Project Structure

```
workflow-isaac-sim-isaacgymenvs-policy-inference-and-evaluation/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   ├── default.yaml              # Default inference configuration
│   └── headless_eval.yaml        # Preset for headless batch evaluation
├── src/
│   ├── __init__.py
│   ├── inference/
│   │   ├── __init__.py
│   │   ├── player.py             # Policy player wrapping rl_games Player
│   │   └── runner.py             # End-to-end inference pipeline orchestrator
│   ├── models/
│   │   ├── __init__.py
│   │   └── checkpoint.py         # Checkpoint locator and validator
│   ├── metrics/
│   │   ├── __init__.py
│   │   ├── collector.py          # Per-episode metrics collection
│   │   └── reporter.py           # Metrics formatting and CSV export
│   └── utils/
│       ├── __init__.py
│       ├── config.py             # YAML config loading and CLI merging
│       └── logging_setup.py      # Structured logging configuration
└── scripts/
    ├── run_inference.py           # Main entry point for inference
    ├── inspect_checkpoint.py      # Inspect checkpoint metadata
    └── compare_checkpoints.py     # Compare multiple checkpoints
```

**Why this structure?** This is an inference/evaluation workflow, so the code is organized around three concerns: (1) **inference** — running the policy in the environment, (2) **models** — locating and validating checkpoints, and (3) **metrics** — collecting and reporting evaluation results. The `scripts/` directory provides CLI entry points that compose these modules.

---

## Configuration

Configuration is loaded from YAML files in `config/` and can be overridden via CLI arguments. CLI arguments take precedence over config file values.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `task` | IsaacGymEnvs task name (e.g., `Cartpole`, `Ant`, `Humanoid`) | `Cartpole` |
| `checkpoint` | Path to trained `.pth` checkpoint file | (required) |
| `num_envs` | Number of parallel simulation environments | `64` |
| `headless` | Run without the Isaac Gym viewer | `false` |
| `deterministic` | Use deterministic actions (no sampling noise) | `true` |
| `sim_device` | Device for physics simulation | `cuda:0` |
| `rl_device` | Device for policy inference | `cuda:0` |
| `seed` | Random seed (`-1` for random) | `42` |
| `capture_video` | Record evaluation videos | `false` |
| `output_dir` | Directory for saving metrics CSV files | `results` |

---

## Detailed Usage

### Step-by-Step Guide

The inference pipeline follows five steps, mirroring the IsaacGymEnvs evaluation flow:

#### 1. Locate Trained Checkpoint

Checkpoints are stored by IsaacGymEnvs training runs in:
```
runs/<experiment_name>/nn/<checkpoint_name>.pth
```

Use the inspection script to find and validate checkpoints:
```bash
# Inspect a specific checkpoint
python scripts/inspect_checkpoint.py runs/Ant/nn/Ant.pth

# Search for all checkpoints under a directory
python scripts/inspect_checkpoint.py --search-dir runs/
```

#### 2. Configure Inference Run

Set `test=True` and provide the checkpoint path. The inference runner uses the same Hydra configuration system as IsaacGymEnvs `train.py`:

```bash
# Minimal: just task and checkpoint
python scripts/run_inference.py --task Ant --checkpoint runs/Ant/nn/Ant.pth

# With custom settings
python scripts/run_inference.py \
    --task ShadowHand \
    --checkpoint runs/ShadowHand/nn/ShadowHand.pth \
    --num-envs 32 \
    --sim-device cuda:0
```

#### 3. Environment and Player Initialization

The rl_games `Runner` creates a `Player` (instead of a training `Agent`) when `play=True`. The Player:
- Creates the environment identically to training mode
- Loads the policy network weights from the checkpoint
- Sets the network to `eval()` mode (no gradients, deterministic BatchNorm)

For AMP (Adversarial Motion Priors) tasks, an `AMPPlayerContinuous` is used instead, which also loads the discriminator normalization statistics.

#### 4. Policy Rollout and Visualization

The Player runs the policy in a loop:
1. **Observe**: Read the current observation from the environment
2. **Act**: Forward pass through the policy network to produce actions
3. **Step**: Apply actions to the environment
4. **Render**: Display in the viewer (if not headless)
5. **Record**: Accumulate episode rewards and step counts

#### 5. Results Collection

After evaluation completes, aggregate metrics are printed:
- Average reward per episode
- Average steps per episode
- Task-specific metrics (e.g., `consecutiveSuccesses` for manipulation tasks)

### Advanced Options

```bash
# Override exploration noise
python scripts/run_inference.py --task Ant --checkpoint model.pth --sigma 0.1

# Compare multiple checkpoints
python scripts/compare_checkpoints.py \
    --task Ant \
    --checkpoints runs/Ant_v1/nn/Ant.pth runs/Ant_v2/nn/Ant.pth \
    --num-envs 256 --headless

# Direct use via IsaacGymEnvs train.py (equivalent)
python isaacgymenvs/train.py test=True task=Ant checkpoint=runs/Ant/nn/Ant.pth num_envs=64
```

### Supported Tasks

Any task registered in `isaacgymenvs/tasks/__init__.py` is supported, including:

| Task | Observation Dim | Action Dim | Notes |
|------|----------------|------------|-------|
| Cartpole | 4 | 1 | Simplest benchmark |
| Ant | 60 | 8 | Standard locomotion |
| Humanoid | 108 | 21 | Complex locomotion |
| ShadowHand | 211 | 20 | Dexterous manipulation |
| Anymal | 48 | 12 | Quadruped locomotion |
| FrankaCabinet | 23 | 9 | Robotic manipulation |
| AllegroHand | 88 | 16 | Multi-finger manipulation |

---

## Development

### Running Syntax Checks

```bash
python -m py_compile scripts/run_inference.py
python -m py_compile src/inference/runner.py
python -m py_compile src/models/checkpoint.py
```

### Code Organization

- **`src/inference/`**: Core inference logic. `runner.py` orchestrates the pipeline; `player.py` wraps the rl_games Player.
- **`src/models/`**: Checkpoint management. `checkpoint.py` handles locating, validating, and inspecting `.pth` files.
- **`src/metrics/`**: Evaluation metrics. `collector.py` aggregates per-episode stats; `reporter.py` formats output.
- **`src/utils/`**: Configuration loading and logging setup.

---

## References

- [IsaacGymEnvs Repository](https://github.com/isaac-sim/IsaacGymEnvs) — Source implementation
- [rl_games](https://github.com/Denys88/rl_games) — RL training framework used by IsaacGymEnvs
- [Isaac Gym](https://developer.nvidia.com/isaac-gym) — GPU-accelerated physics simulation
- [Isaac Gym Technical Paper](https://arxiv.org/abs/2108.10470) — Makoviychuk et al., 2021

---

## License

This project is provided under the BSD 3-Clause License, consistent with the IsaacGymEnvs source repository.
