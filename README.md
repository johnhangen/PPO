# PPO

A Proximal Policy Optimization (PPO) implementation in PyTorch for OpenAI Gymnasium environments. Supports both discrete and continuous action spaces with MLP and CNN network architectures.

## Features

- **Vectorized environments** for parallel data collection
- **GAE** (Generalized Advantage Estimation)
- **CNN support** for image-based observations (e.g., CarRacing-v3)
- **W&B integration** for logging and hyperparameter sweeps
- **Configurable** via YAML config files

## Quick Start

```bash
uv sync
python main.py --config src/config/base_config.yaml
```

## Running a Trained Model

```bash
python run_model.py --best --episodes 5
```

## Configuration

Training is configured through YAML files in `src/config/`. Key parameters:

| Parameter | Description |
|---|---|
| `Environment.name` | Gymnasium environment ID |
| `Environment.num_envs` | Number of parallel envs (>1 enables vectorized training) |
| `PPO.learning_rate` | Learning rate |
| `PPO.steps_per_update` | Rollout length per update |
| `Model.network_type` | `mlp` or `cnn` |

## Project Structure

```
src/
  PPO/           # PPO algorithm, actor-critic, distributions
  environment/   # Env wrappers, vectorized env, observations
  config/        # YAML configs and config loader
```
