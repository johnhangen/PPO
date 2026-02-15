#!/usr/bin/env python3
"""Vectorized PPO implementation with step-based collection."""

from src.PPO.actor_critic import ActorCritic
from src.PPO.network import Network
from src.PPO.network_registry import get_network_class
from src.PPO.distributions import get_distribution
from src.config.config import Config
from src.environment.vectorized_environment import VectorizedEnvironment

import torch
import numpy as np
import logging
import torch.nn.functional as f
from torch import distributions
from torch.utils.data import DataLoader, TensorDataset

logger = logging.getLogger(__name__)


class RunningMeanStd:
    """Tracks running mean and standard deviation for observation normalization."""

    def __init__(self, shape: tuple, epsilon: float = 1e-4, clip_range: float = 10.0):
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = epsilon
        self.clip_range = clip_range

    def update(self, x: np.ndarray) -> None:
        """Update running statistics with new batch of observations."""
        batch_mean = np.mean(x, axis=0)
        batch_var = np.var(x, axis=0)
        batch_count = x.shape[0]
        self._update_from_moments(batch_mean, batch_var, batch_count)

    def _update_from_moments(self, batch_mean, batch_var, batch_count):
        """Update statistics using Welford's online algorithm."""
        delta = batch_mean - self.mean
        total_count = self.count + batch_count

        new_mean = self.mean + delta * batch_count / total_count
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + np.square(delta) * self.count * batch_count / total_count
        new_var = m2 / total_count

        self.mean = new_mean
        self.var = np.maximum(new_var, 1e-2)
        self.count = total_count

    def normalize(self, x: np.ndarray) -> np.ndarray:
        """Normalize observation using running statistics."""
        normalized = (x - self.mean) / np.sqrt(self.var + 1e-8)
        return np.clip(normalized, -self.clip_range, self.clip_range)


class PPOVectorized:
    """Proximal Policy Optimization with vectorized environments and step-based collection."""

    def __init__(self, config: Config, env: VectorizedEnvironment, run) -> None:
        self.config = config
        self.env = env
        self.run = run
        self.num_envs = config.Environment.num_envs
        self.steps_per_update = config.PPO.steps_per_update
        self.steps_per_env = self.steps_per_update // self.num_envs

        # Setup device
        self.device = self._get_device(config.Model.device)
        logger.info(f"Using device: {self.device}")

        self.obs_shape = env.observation_space  # tuple for images, int for vectors
        self.action_dim = env.action_space
        self.action_type = config.Model.action_type

        # Detect image observations and continuous actions
        self.is_image_obs = env.is_image_observation
        self.is_continuous = env.is_continuous_action
        self.action_low, self.action_high = env.action_bounds

        # For backward compatibility with flat observation dimension
        if self.is_image_obs:
            self.obs_dim = self.obs_shape  # tuple (C, H, W)
        else:
            self.obs_dim = self.obs_shape  # int

        self.agent: ActorCritic = None
        self._create_agent()
        self.optimizer: torch.optim.Optimizer | None = None

        # Pre-allocated storage arrays for rollout data
        if self.is_image_obs:
            # Image observations: (steps, num_envs, C, H, W)
            self.obs = np.zeros((self.steps_per_env, self.num_envs, *self.obs_shape), dtype=np.float32)
        else:
            # Vector observations: (steps, num_envs, obs_dim)
            self.obs = np.zeros((self.steps_per_env, self.num_envs, self.obs_dim), dtype=np.float32)

        # Actions: discrete (int64) or continuous (float32)
        if self.is_continuous:
            self.actions = np.zeros((self.steps_per_env, self.num_envs, self.action_dim), dtype=np.float32)
            # Store raw (pre-tanh) actions for accurate log_prob recalculation
            self.raw_actions = np.zeros((self.steps_per_env, self.num_envs, self.action_dim), dtype=np.float32)
        else:
            self.actions = np.zeros((self.steps_per_env, self.num_envs), dtype=np.int64)
            self.raw_actions = None

        self.log_probs = np.zeros((self.steps_per_env, self.num_envs), dtype=np.float32)
        self.rewards = np.zeros((self.steps_per_env, self.num_envs), dtype=np.float32)
        self.dones = np.zeros((self.steps_per_env, self.num_envs), dtype=np.float32)
        self.values = np.zeros((self.steps_per_env, self.num_envs), dtype=np.float32)

        # GAE results
        self.advantages = np.zeros((self.steps_per_env, self.num_envs), dtype=np.float32)
        self.returns = np.zeros((self.steps_per_env, self.num_envs), dtype=np.float32)

        # Episode tracking for logging
        self.episode_rewards = [0.0] * self.num_envs
        self.episode_lengths = [0] * self.num_envs
        self.completed_episodes = []

        # Observation normalization (skip for images)
        self.obs_normalizer: RunningMeanStd | None = None
        if self.config.PPO.normalize_observations and not self.is_image_obs:
            self.obs_normalizer = RunningMeanStd(shape=(self.obs_dim,))

        # Current observation state (persists between rollouts)
        self.current_obs = None

        # Learning rate annealing
        self.initial_lr = config.PPO.learning_rate
        self.current_update = 0
        self.total_updates = config.Training.max_episodes

        # Checkpointing
        self.best_eval_reward = float('-inf')

    def _get_device(self, device_config: str) -> torch.device:
        """Get the torch device based on config.

        Args:
            device_config: "auto", "cuda", or "cpu"

        Returns:
            torch.device
        """
        if device_config == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(device_config)

    def _create_agent(self) -> None:
        """Create Actor-Critic agent based on configuration and environment."""
        network_class = get_network_class(self.config.Model.network_type)

        # Determine actor output size
        # For continuous actions, output mean and log_std for each action dimension
        if self.is_continuous:
            actor_out_features = self.action_dim * 2  # mean + log_std
        else:
            actor_out_features = self.action_dim

        actor = network_class(
            in_features=self.obs_shape,
            hidden_dimensions=self.config.Model.hidden_dimensions,
            out_features=actor_out_features,
            dropout=self.config.Model.dropout
        )

        critic = network_class(
            in_features=self.obs_shape,
            hidden_dimensions=self.config.Model.hidden_dimensions,
            out_features=1,
            dropout=self.config.Model.dropout
        )

        self.agent = ActorCritic(actor, critic)
        self.agent.to(self.device)

    def initialize_optimizer(self) -> None:
        """Initialize optimizer for the PPO agent."""
        self.optimizer = torch.optim.Adam(
            self.agent.parameters(),
            lr=self.config.PPO.learning_rate
        )

    def _anneal_learning_rate(self) -> float:
        """Linearly anneal learning rate from initial to 0 over training.

        Returns:
            Current learning rate after annealing
        """
        if not self.config.PPO.anneal_lr:
            return self.initial_lr

        # Linear annealing: lr = initial_lr * (1 - progress)
        progress = self.current_update / self.total_updates
        current_lr = self.initial_lr * (1.0 - progress)

        # Update optimizer learning rate
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = current_lr

        return current_lr

    def collect_rollout(self) -> float:
        """Collect steps_per_update steps across all parallel environments.

        Returns:
            Mean episode reward from completed episodes during this rollout
        """
        self.agent.train()

        # Initialize environments if first rollout
        if self.current_obs is None:
            self.current_obs = self.env.reset()

        # Track raw observations for normalizer update (only for vector obs)
        raw_observations = [] if self.obs_normalizer is not None else None

        self.completed_episodes = []

        for step in range(self.steps_per_env):
            if raw_observations is not None:
                raw_observations.append(self.current_obs.copy())

            # Normalize observations if enabled (vector obs only)
            if self.obs_normalizer is not None:
                normalized_obs = self.obs_normalizer.normalize(self.current_obs)
                obs_tensor = torch.FloatTensor(normalized_obs).to(self.device)
            else:
                obs_tensor = torch.FloatTensor(self.current_obs).to(self.device)

            # Get actions for all environments at once
            with torch.no_grad():
                action_pred, value_pred = self.agent(obs_tensor)

                # Use distribution factory for action sampling
                dist = get_distribution(
                    action_pred,
                    self.action_type,
                    action_dim=self.action_dim,
                    action_low=self.action_low,
                    action_high=self.action_high
                )
                actions = dist.sample()
                log_probs = dist.log_prob(actions)

                # Store raw actions for continuous case
                if self.is_continuous:
                    raw_actions = dist.get_raw_actions()

            # Step all environments
            actions_np = actions.cpu().numpy()
            next_obs, rewards, terminateds, truncateds, infos = self.env.step(actions_np)
            dones = terminateds | truncateds

            # Clip rewards if enabled
            if self.config.PPO.clip_rewards:
                rewards = np.clip(rewards, -self.config.PPO.reward_clip_range, self.config.PPO.reward_clip_range)

            # Store transitions
            self.obs[step] = self.current_obs
            self.actions[step] = actions_np
            if self.is_continuous and raw_actions is not None:
                self.raw_actions[step] = raw_actions.cpu().numpy()
            self.log_probs[step] = log_probs.cpu().numpy()
            self.rewards[step] = rewards
            self.dones[step] = dones.astype(np.float32)
            self.values[step] = value_pred.squeeze(-1).cpu().numpy()

            # Track episode statistics
            for env_idx in range(self.num_envs):
                self.episode_rewards[env_idx] += rewards[env_idx]
                self.episode_lengths[env_idx] += 1

                if dones[env_idx]:
                    self.completed_episodes.append({
                        'reward': self.episode_rewards[env_idx],
                        'length': self.episode_lengths[env_idx]
                    })
                    self.episode_rewards[env_idx] = 0.0
                    self.episode_lengths[env_idx] = 0

            # Auto-reset handled by vectorized env
            self.current_obs = next_obs

        # Update observation normalizer (vector obs only)
        if self.obs_normalizer is not None:
            all_obs = np.concatenate(raw_observations, axis=0)
            self.obs_normalizer.update(all_obs)

        # Get bootstrap value for GAE calculation
        if self.obs_normalizer is not None:
            normalized_obs = self.obs_normalizer.normalize(self.current_obs)
            obs_tensor = torch.FloatTensor(normalized_obs).to(self.device)
        else:
            obs_tensor = torch.FloatTensor(self.current_obs).to(self.device)

        with torch.no_grad():
            _, last_value = self.agent(obs_tensor)
            last_value = last_value.squeeze(-1).cpu().numpy()

        # Compute GAE
        self._compute_gae(last_value)

        # Return mean episode reward from completed episodes
        if self.completed_episodes:
            mean_reward = np.mean([ep['reward'] for ep in self.completed_episodes])
        else:
            mean_reward = 0.0

        return mean_reward

    def _compute_gae(self, last_value: np.ndarray) -> None:
        """Compute Generalized Advantage Estimation across all environments.

        Handles episode boundaries correctly - advantages don't propagate across
        episode ends.

        Args:
            last_value: Bootstrap value estimate for last observation, shape (num_envs,)
        """
        gamma = self.config.PPO.gamma
        gae_lambda = self.config.PPO.gae_lambda

        last_gae = np.zeros(self.num_envs, dtype=np.float32)

        for t in reversed(range(self.steps_per_env)):
            if t == self.steps_per_env - 1:
                next_value = last_value
            else:
                next_value = self.values[t + 1]

            next_non_terminal = 1.0 - self.dones[t]
            delta = self.rewards[t] + gamma * next_value * next_non_terminal - self.values[t]
            last_gae = delta + gamma * gae_lambda * next_non_terminal * last_gae
            self.advantages[t] = last_gae

        self.returns = self.advantages + self.values

    def calculate_surrogate_loss(
        self,
        log_probs_old: torch.Tensor,
        log_probs_new: torch.Tensor,
        advantages: torch.Tensor
    ) -> torch.Tensor:
        """Calculate PPO clipped surrogate loss."""
        advantages = advantages.detach()
        policy_ratio = (log_probs_new - log_probs_old).exp()
        surrogate_loss_1 = policy_ratio * advantages
        surrogate_loss_2 = torch.clamp(
            policy_ratio,
            min=1.0 - self.config.PPO.epsilon,
            max=1.0 + self.config.PPO.epsilon
        ) * advantages
        return torch.min(surrogate_loss_1, surrogate_loss_2)

    def calculate_losses(
        self,
        surrogate_loss: torch.Tensor,
        entropy: torch.Tensor,
        value_pred: torch.Tensor,
        returns: torch.Tensor
    ) -> tuple:
        """Calculate policy and value losses."""
        entropy_bonus = self.config.PPO.entropy_coefficient * entropy
        policy_loss = -(surrogate_loss.mean() + entropy_bonus.mean())
        value_loss = f.smooth_l1_loss(returns, value_pred).mean()
        return policy_loss, value_loss

    def update_policy(self) -> dict:
        """Update policy using PPO algorithm on collected rollout data.

        Returns:
            Dict with training metrics
        """
        # Anneal learning rate
        current_lr = self._anneal_learning_rate()
        self.current_update += 1

        total_policy_loss = 0
        total_value_loss = 0
        total_entropy = 0
        total_kl = 0
        total_clip_fraction = 0
        total_grad_norm = 0
        num_batches = 0

        # Flatten arrays: (steps, num_envs, ...) -> (steps * num_envs, ...)
        total_samples = self.steps_per_env * self.num_envs

        # Normalize observations for training (vector obs only)
        if self.is_image_obs:
            # Flatten to (N, C, H, W) and ensure contiguous
            obs_flat = np.ascontiguousarray(self.obs.reshape(-1, *self.obs_shape))
            # Check for NaN/Inf in observations
            if np.any(np.isnan(obs_flat)) or np.any(np.isinf(obs_flat)):
                logger.warning("NaN/Inf in observations, replacing with zeros")
                obs_flat = np.nan_to_num(obs_flat, nan=0.0, posinf=1.0, neginf=0.0)
            b_obs = torch.from_numpy(obs_flat).float().to(self.device)
        elif self.obs_normalizer is not None:
            flat_obs = self.obs.reshape(-1, self.obs_dim)
            normalized_obs = self.obs_normalizer.normalize(flat_obs)
            b_obs = torch.FloatTensor(normalized_obs).to(self.device)
        else:
            b_obs = torch.FloatTensor(self.obs.reshape(-1, self.obs_dim)).to(self.device)

        # Actions tensor type depends on action space
        if self.is_continuous:
            b_actions = torch.FloatTensor(self.actions.reshape(-1, self.action_dim)).to(self.device)
            b_raw_actions = torch.FloatTensor(self.raw_actions.reshape(-1, self.action_dim)).to(self.device)
        else:
            b_actions = torch.LongTensor(self.actions.reshape(-1)).to(self.device)
            b_raw_actions = None

        b_log_probs = torch.FloatTensor(self.log_probs.reshape(-1)).to(self.device)
        b_advantages = torch.FloatTensor(self.advantages.reshape(-1)).to(self.device)
        b_returns = torch.FloatTensor(self.returns.reshape(-1)).to(self.device)

        # Create dataset and dataloader
        if self.is_continuous:
            dataset = TensorDataset(b_obs, b_actions, b_raw_actions, b_log_probs, b_advantages, b_returns)
        else:
            dataset = TensorDataset(b_obs, b_actions, b_log_probs, b_advantages, b_returns)

        dataloader = DataLoader(
            dataset,
            batch_size=self.config.PPO.batch_size,
            shuffle=self.config.PPO.shuffle
        )

        # PPO update epochs
        for _ in range(self.config.PPO.PPO_steps):
            for batch in dataloader:
                if self.is_continuous:
                    states, actions, raw_actions, log_probs_old, advantages, returns = batch
                else:
                    states, actions, log_probs_old, advantages, returns = batch
                    raw_actions = None

                # Normalize advantages per batch
                if self.config.PPO.normalize_advantages:
                    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

                # Forward pass
                action_pred, value_pred = self.agent(states)
                value_pred = value_pred.squeeze(-1)

                # Use distribution factory
                dist = get_distribution(
                    action_pred,
                    self.action_type,
                    action_dim=self.action_dim,
                    action_low=self.action_low,
                    action_high=self.action_high
                )
                entropy = dist.entropy()

                # New log probabilities for old actions
                if self.is_continuous:
                    log_probs_new = dist.log_prob(actions, raw_actions)
                else:
                    log_probs_new = dist.log_prob(actions)

                # Calculate KL divergence (approximate)
                with torch.no_grad():
                    log_ratio = log_probs_new - log_probs_old
                    approx_kl = ((torch.exp(log_ratio) - 1) - log_ratio).mean()

                    # Calculate clip fraction
                    ratio = torch.exp(log_ratio)
                    clip_fraction = ((ratio - 1.0).abs() > self.config.PPO.epsilon).float().mean()

                # Calculate losses
                surrogate_loss = self.calculate_surrogate_loss(
                    log_probs_old, log_probs_new, advantages
                )
                policy_loss, value_loss = self.calculate_losses(
                    surrogate_loss, entropy, value_pred, returns
                )

                # Backpropagation
                self.optimizer.zero_grad()
                loss = policy_loss + self.config.PPO.value_loss_coefficient * value_loss

                # Check for NaN loss
                if torch.isnan(loss):
                    logger.warning("NaN loss detected, skipping batch")
                    continue

                loss.backward()

                # Check for NaN gradients
                total_norm = torch.nn.utils.clip_grad_norm_(
                    self.agent.parameters(),
                    max_norm=self.config.PPO.max_grad_norm
                )
                if torch.isnan(total_norm):
                    logger.warning("NaN gradients detected, skipping batch")
                    self.optimizer.zero_grad()
                    continue

                self.optimizer.step()

                total_policy_loss += policy_loss.item()
                total_value_loss += value_loss.item()
                total_entropy += entropy.mean().item()
                total_kl += approx_kl.item()
                total_clip_fraction += clip_fraction.item()
                total_grad_norm += total_norm.item()
                num_batches += 1

        # Calculate explained variance
        y_pred = self.values.flatten()
        y_true = self.returns.flatten()
        var_y = np.var(y_true)
        explained_var = 1 - np.var(y_true - y_pred) / (var_y + 1e-8) if var_y > 0 else 0

        # Mean episode length from completed episodes
        mean_ep_length = np.mean([ep['length'] for ep in self.completed_episodes]) if self.completed_episodes else 0

        return {
            "policy_loss": total_policy_loss / max(num_batches, 1),
            "value_loss": total_value_loss / max(num_batches, 1),
            "entropy": total_entropy / max(num_batches, 1),
            "approx_kl": total_kl / max(num_batches, 1),
            "clip_fraction": total_clip_fraction / max(num_batches, 1),
            "grad_norm": total_grad_norm / max(num_batches, 1),
            "explained_variance": explained_var,
            "mean_episode_length": mean_ep_length,
            "learning_rate": current_lr,
        }

    def evaluate(self, num_episodes: int = 10, deterministic: bool = True) -> float:
        """Evaluate the PPO agent on a single environment.

        Args:
            num_episodes: Number of evaluation episodes to run
            deterministic: If True, use mean action (no sampling) for continuous actions

        Returns:
            Mean episode reward across evaluation episodes
        """
        self.agent.eval()
        episode_rewards = []

        # Create a single evaluation environment with same wrappers
        from src.environment.wrappers import make_env_with_wrappers
        eval_env = make_env_with_wrappers(
            env_name=self.config.Environment.name,
            render_mode=None,
            grayscale=self.config.Environment.grayscale,
            action_repeat=self.config.Environment.action_repeat,
            frame_stack=self.config.Environment.frame_stack,
            seed=self.config.Environment.seed + 1000
        )

        for ep in range(num_episodes):
            # Use different seed for each evaluation episode
            obs, _ = eval_env.reset(seed=self.config.Environment.seed + 1000 + ep)
            done = False
            episode_reward = 0

            while not done:
                # Preprocess observation
                if self.is_image_obs:
                    # Normalize and convert HWC to CHW
                    obs = obs.astype(np.float32) / 255.0
                    obs = np.transpose(obs, (2, 0, 1))
                    obs_tensor = torch.FloatTensor(obs).unsqueeze(0).to(self.device)
                elif self.obs_normalizer is not None:
                    raw_obs = np.array(obs)
                    normalized_obs = self.obs_normalizer.normalize(raw_obs)
                    obs_tensor = torch.FloatTensor(normalized_obs).unsqueeze(0).to(self.device)
                else:
                    raw_obs = np.array(obs)
                    obs_tensor = torch.FloatTensor(raw_obs).unsqueeze(0).to(self.device)

                with torch.no_grad():
                    action_pred, _ = self.agent(obs_tensor)

                    if self.is_continuous and deterministic:
                        # Use mean action (first half of output) with tanh squashing
                        mean = action_pred[:, :self.action_dim]
                        squashed = torch.tanh(mean)
                        # Scale to action bounds
                        action_low = torch.tensor(self.action_low, device=self.device)
                        action_high = torch.tensor(self.action_high, device=self.device)
                        action = action_low + (squashed + 1.0) / 2.0 * (action_high - action_low)
                        action = action.cpu().numpy()[0]
                    else:
                        # Use distribution factory for stochastic action
                        dist = get_distribution(
                            action_pred,
                            self.action_type,
                            action_dim=self.action_dim,
                            action_low=self.action_low,
                            action_high=self.action_high
                        )
                        action = dist.sample()

                        if self.is_continuous:
                            action = action.cpu().numpy()[0]
                        else:
                            action = action.item()

                obs, reward, terminated, truncated, _ = eval_env.step(action)
                done = terminated or truncated
                episode_reward += reward

            episode_rewards.append(episode_reward)

        eval_env.close()
        return np.mean(episode_rewards)

    def save_model(self, suffix: str = "") -> None:
        """Save the PPO agent model to the specified path.

        Args:
            suffix: Optional suffix to add to the model path (e.g., "_best")
        """
        save_path = self.config.save_model_path + suffix
        self.agent.save_model(save_path)

        # Save observation normalizer statistics if enabled
        if self.obs_normalizer is not None:
            normalizer_path = save_path + "_normalizer.npz"
            np.savez(
                normalizer_path,
                mean=self.obs_normalizer.mean,
                var=self.obs_normalizer.var,
                count=self.obs_normalizer.count
            )
            logger.info(f"Saved observation normalizer to {normalizer_path}")

    def save_checkpoint(self, eval_reward: float) -> bool:
        """Save model if it's the best so far.

        Args:
            eval_reward: Current evaluation reward

        Returns:
            True if this was a new best model, False otherwise
        """
        if eval_reward > self.best_eval_reward:
            self.best_eval_reward = eval_reward
            if self.config.Training.save_best_model:
                self.save_model(suffix="_best")
                logger.info(f"New best model saved with reward: {eval_reward:.2f}")
            return True
        return False

    def load_model(self) -> None:
        """Load the PPO agent model from the specified path."""
        self.agent.load_model(self.config.save_model_path)

        # Load observation normalizer statistics if enabled and file exists
        if self.obs_normalizer is not None:
            normalizer_path = self.config.save_model_path + "_normalizer.npz"
            try:
                data = np.load(normalizer_path)
                self.obs_normalizer.mean = data["mean"]
                self.obs_normalizer.var = data["var"]
                self.obs_normalizer.count = float(data["count"])
                logger.info(f"Loaded observation normalizer from {normalizer_path}")
            except FileNotFoundError:
                logger.warning(f"Normalizer file not found at {normalizer_path}. Using fresh normalizer.")

    def get_total_steps(self) -> int:
        """Return the total number of steps collected per update."""
        return self.steps_per_update
