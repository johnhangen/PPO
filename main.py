#!/usr/bin/env python3
from src.environment.environment import OpenAiEnvironment
from src.environment.observation import Observation
from src.config.config import Config
from src.PPO.PPO import PPO

import os
import wandb
import pathlib
import logging
import numpy as np
from tqdm import tqdm

def main():
    # Load configuration
    config = Config.load_config(
                            config_path=pathlib.Path(os.getcwd()) / "src" / "config" / "base_config.yaml",
                        )
    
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

    with wandb.init(project=config.wandb.project_name, config=config, mode=config.wandb.mode) as run:
        logger.info("WandB initialized.")

        # Initialize environment
        env = OpenAiEnvironment(config)
        logger.info("Environment initialized.")

        # Initialize PPO agent
        PPO_agent = PPO(config, env, run)
        logger.info("PPO Agent initialized.")

        # Initialize optimizer
        PPO_agent.initialize_optimizer()
        logger.info("Optimizer initialized.")


        logger.info("Starting training loop.")
        # Training loop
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

        PPO_agent.save_model()
    env.close()
    logger.info("Training complete. Environment closed.")

if __name__ == "__main__":
    main()