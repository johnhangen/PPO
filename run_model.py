#!/usr/bin/env python3
"""Run a trained PPO model for visualization."""

from src.environment.wrappers import make_env_with_wrappers
from src.config.config import Config
from src.PPO.actor_critic import ActorCritic
from src.PPO.network_registry import get_network_class

import os
import pathlib
import logging
import argparse
import torch
import numpy as np


def main():
    parser = argparse.ArgumentParser(description="Run trained PPO model")
    parser.add_argument(
        "--config",
        type=str,
        default=str(pathlib.Path(os.getcwd()) / "src" / "config" / "test_config.yaml"),
        help="Path to configuration file"
    )
    parser.add_argument(
        "--best",
        action="store_true",
        help="Load the best model instead of the final model"
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=None,
        help="Number of episodes to run (overrides config)"
    )
    parser.add_argument(
        "--deterministic",
        action="store_true",
        default=True,
        help="Use deterministic actions (mean for continuous)"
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

    # Setup device
    if config.Model.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(config.Model.device)
    print(f"Using device: {device}")

    # Create environment with wrappers
    env = make_env_with_wrappers(
        env_name=config.Environment.name,
        render_mode="human",
        grayscale=config.Environment.grayscale,
        action_repeat=config.Environment.action_repeat,
        frame_stack=config.Environment.frame_stack,
        seed=config.Environment.seed
    )

    # Detect environment properties
    obs_space = env.observation_space
    action_space = env.action_space
    is_image_obs = len(obs_space.shape) == 3
    is_continuous = hasattr(action_space, 'low')

    if is_image_obs:
        h, w, c = obs_space.shape
        obs_shape = (c, h, w)  # CHW format
    else:
        obs_shape = obs_space.shape[0]

    if is_continuous:
        action_dim = action_space.shape[0]
        action_low = action_space.low
        action_high = action_space.high
        actor_out = action_dim * 2
    else:
        action_dim = action_space.n
        actor_out = action_dim

    # Create agent
    network_class = get_network_class(config.Model.network_type)

    actor = network_class(
        in_features=obs_shape,
        hidden_dimensions=config.Model.hidden_dimensions,
        out_features=actor_out,
        dropout=config.Model.dropout
    )
    critic = network_class(
        in_features=obs_shape,
        hidden_dimensions=config.Model.hidden_dimensions,
        out_features=1,
        dropout=config.Model.dropout
    )
    agent = ActorCritic(actor, critic)
    agent.to(device)

    # Load model
    model_suffix = "_best" if args.best else ""
    model_path = config.save_model_path + model_suffix
    agent.load_model(model_path)
    agent.eval()

    print(f"Model loaded from {model_path}")
    print(f"Environment: {config.Environment.name}")
    print(f"Image obs: {is_image_obs}, Continuous actions: {is_continuous}")
    print(f"Frame stack: {config.Environment.frame_stack}, Action repeat: {config.Environment.action_repeat}")
    print("-" * 50)

    # Run episodes
    num_episodes = args.episodes if args.episodes else config.Training.max_episodes
    episode_rewards = []

    for episode in range(1, num_episodes + 1):
        obs, _ = env.reset(seed=config.Environment.seed + episode)
        done = False
        episode_reward = 0
        steps = 0

        while not done:
            # Preprocess observation
            if is_image_obs:
                obs_processed = obs.astype(np.float32) / 255.0
                obs_processed = np.transpose(obs_processed, (2, 0, 1))
            else:
                obs_processed = np.array(obs, dtype=np.float32)

            obs_tensor = torch.FloatTensor(obs_processed).unsqueeze(0).to(device)

            # Get action
            with torch.no_grad():
                action_pred, _ = agent(obs_tensor)

                if is_continuous:
                    if args.deterministic:
                        # Use mean action with tanh squashing
                        mean = action_pred[:, :action_dim]
                        squashed = torch.tanh(mean)
                        action_low_t = torch.tensor(action_low, device=device)
                        action_high_t = torch.tensor(action_high, device=device)
                        action = action_low_t + (squashed + 1.0) / 2.0 * (action_high_t - action_low_t)
                        action = action.cpu().numpy()[0]
                    else:
                        # Sample from distribution
                        from src.PPO.distributions import get_distribution
                        dist = get_distribution(
                            action_pred,
                            "continuous",
                            action_dim=action_dim,
                            action_low=action_low,
                            action_high=action_high
                        )
                        action = dist.sample().cpu().numpy()[0]
                else:
                    # Discrete: use argmax
                    action_pred = torch.clamp(action_pred, min=-20, max=20)
                    action = torch.argmax(action_pred, dim=-1).item()

            # Step environment
            obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            episode_reward += reward
            steps += 1

        episode_rewards.append(episode_reward)
        print(f"Episode {episode}: Reward = {episode_reward:.2f}, Steps = {steps}")

    print("-" * 50)
    print(f"Mean Reward: {np.mean(episode_rewards):.2f}")
    print(f"Std Reward: {np.std(episode_rewards):.2f}")
    print(f"Min Reward: {np.min(episode_rewards):.2f}")
    print(f"Max Reward: {np.max(episode_rewards):.2f}")

    env.close()
    logger.info("Visualization complete. Environment closed.")


if __name__ == "__main__":
    main()
