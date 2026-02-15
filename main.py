#!/usr/bin/env python3
from src.environment.environment import OpenAiEnvironment
from src.environment.vectorized_environment import VectorizedEnvironment
from src.environment.observation import Observation
from src.config.config import Config
from src.PPO.PPO import PPO
from src.PPO.PPO_vectorized import PPOVectorized

import os
import time
import wandb
import pathlib
import logging
import argparse
import numpy as np
import torch
from tqdm import tqdm

# Optimize PyTorch settings
if not torch.cuda.is_available():
    # CPU optimizations
    torch.set_num_threads(8)
    torch.set_num_interop_threads(4)
else:
    # GPU optimizations
    torch.backends.cudnn.benchmark = True  # Optimize for consistent input sizes


def apply_sweep_config(config: Config) -> Config:
    """Override config values with wandb sweep parameters if present."""
    sweep_config = wandb.config

    # PPO hyperparameters
    if hasattr(sweep_config, 'learning_rate'):
        config.PPO.learning_rate = sweep_config.learning_rate
    if hasattr(sweep_config, 'entropy_coefficient'):
        config.PPO.entropy_coefficient = sweep_config.entropy_coefficient
    if hasattr(sweep_config, 'gae_lambda'):
        config.PPO.gae_lambda = sweep_config.gae_lambda
    if hasattr(sweep_config, 'PPO_steps'):
        config.PPO.PPO_steps = sweep_config.PPO_steps
    if hasattr(sweep_config, 'epsilon'):
        config.PPO.epsilon = sweep_config.epsilon
    if hasattr(sweep_config, 'batch_size'):
        config.PPO.batch_size = sweep_config.batch_size
    if hasattr(sweep_config, 'steps_per_update'):
        config.PPO.steps_per_update = sweep_config.steps_per_update

    # Model hyperparameters
    if hasattr(sweep_config, 'hidden_dimensions'):
        config.Model.hidden_dimensions = sweep_config.hidden_dimensions

    return config


def main():
    # Parse command-line arguments
    parser = argparse.ArgumentParser(description="PPO Training")
    parser.add_argument(
        "--config",
        type=str,
        default=str(pathlib.Path(os.getcwd()) / "src" / "config" / "base_config.yaml"),
        help="Path to configuration file"
    )
    args = parser.parse_args()

    # Load configuration
    config = Config.load_config(config_path=args.config)
    
    # Setup logging
    logging.basicConfig(
        level=config.Logging.level,
        format=config.Logging.format,
        filemode=config.Logging.filemode,
        filename=config.Logging.log_file_path if config.Logging.log_to_file else None
    )

    logger = logging.getLogger(__name__)
    logger.info("Configuration and logging setup complete.")

    logger.info("\n")
    logger.info("-"*50)
    logger.info(f"Configuration loaded: {config}")
    logger.info("-"*50)
    logger.info("\n")

    with wandb.init(project=config.project_name, config=config, mode=config.wandb.mode) as run:
        logger.info("WandB initialized.")

        # Apply sweep config overrides if running as part of a sweep
        is_sweep = wandb.run.sweep_id is not None
        if is_sweep:
            config = apply_sweep_config(config)
            # Use fewer updates for sweep runs (faster iteration)
            config.Training.max_episodes = 200
            logger.info(f"Running as sweep - using {config.Training.max_episodes} updates")
            logger.info(f"Sweep hyperparameters: LR={config.PPO.learning_rate}, "
                       f"entropy={config.PPO.entropy_coefficient}, "
                       f"hidden={config.Model.hidden_dimensions}")

        # Select training mode based on num_envs
        use_vectorized = config.Environment.num_envs > 1

        if use_vectorized:
            logger.info(f"Using vectorized training with {config.Environment.num_envs} parallel environments")
            env = VectorizedEnvironment(config)
            PPO_agent = PPOVectorized(config, env, run)
        else:
            logger.info("Using single environment training (episode-based)")
            env = OpenAiEnvironment(config)
            PPO_agent = PPO(config, env, run)

        logger.info("Environment initialized.")
        logger.info("PPO Agent initialized.")

        PPO_agent.initialize_optimizer()
        logger.info("Optimizer initialized.")

        logger.info("Starting training loop.")

        if use_vectorized:
            # Step-based training loop for vectorized environments
            total_steps = 0
            update_count = 0
            max_steps = config.Training.max_episodes * config.PPO.steps_per_update
            eval_frequency = config.Training.eval_frequency
            start_time = time.time()

            with tqdm(total=max_steps, desc="Training") as pbar:
                while total_steps < max_steps:
                    update_count += 1
                    update_start = time.time()
                    logger.info(f"Starting update {update_count}")

                    mean_train_reward = PPO_agent.collect_rollout()
                    metrics = PPO_agent.update_policy()

                    # Evaluate periodically
                    if update_count % eval_frequency == 0:
                        test_reward = PPO_agent.evaluate()
                        is_best = PPO_agent.save_checkpoint(test_reward)
                    else:
                        test_reward = None
                        is_best = False

                    steps_this_update = PPO_agent.get_total_steps()
                    total_steps += steps_this_update
                    pbar.update(steps_this_update)

                    # Calculate FPS
                    update_time = time.time() - update_start
                    fps = steps_this_update / update_time
                    total_time = time.time() - start_time

                    # Log completed episodes info
                    num_completed = len(PPO_agent.completed_episodes)

                    log_dict = {
                        "update": update_count,
                        "total_steps": total_steps,
                        "train/mean_reward": mean_train_reward,
                        "train/episodes_completed": num_completed,
                        "train/mean_episode_length": metrics["mean_episode_length"],
                        "losses/policy_loss": metrics["policy_loss"],
                        "losses/value_loss": metrics["value_loss"],
                        "losses/entropy": metrics["entropy"],
                        "metrics/approx_kl": metrics["approx_kl"],
                        "metrics/clip_fraction": metrics["clip_fraction"],
                        "metrics/explained_variance": metrics["explained_variance"],
                        "metrics/grad_norm": metrics["grad_norm"],
                        "metrics/learning_rate": metrics["learning_rate"],
                        "metrics/fps": fps,
                        "metrics/total_time_minutes": total_time / 60,
                        "eval/best_reward": PPO_agent.best_eval_reward,
                    }
                    if test_reward is not None:
                        log_dict["eval/reward"] = test_reward

                    wandb.log(log_dict)

                    status = f"Update {update_count} | Steps: {total_steps} | Train: {mean_train_reward:.2f} | FPS: {fps:.0f}"
                    if test_reward is not None:
                        status += f" | Eval: {test_reward:.2f}"
                        if is_best:
                            status += " (NEW BEST)"
                    logger.info(status)

        else:
            # Episode-based training loop for single environment
            for episode in tqdm(range(1, config.Training.max_episodes + 1)):
                logger.info(f"Starting episode {episode}")

                train_reward = PPO_agent.forward_pass()
                policy_loss, value_loss = PPO_agent.update_policy()
                test_reward = PPO_agent.evaluate()

                wandb.log({
                    "Episode": episode,
                    "Train Reward": train_reward,
                    "Test Reward": test_reward,
                    "Policy Loss": policy_loss,
                    "Value Loss": value_loss,
                    "mean_train_reward": np.mean(train_reward),
                    "mean_test_reward": np.mean(test_reward),
                    "mean_policy_loss": np.mean(policy_loss),
                    "mean_value_loss": np.mean(value_loss),
                })

                logger.info(f"Episode {episode} completed")

        # Only save model if not a sweep run (avoid saving hundreds of models)
        if not is_sweep:
            PPO_agent.save_model()
        else:
            logger.info("Sweep run - skipping model save")

    env.close()
    logger.info("Training complete. Environment closed.")

if __name__ == "__main__":
    main()