#!/usr/bin/env python3
from src.PPO.actor_critic import ActorCritic
from src.PPO.network import Network
from src.PPO.network_registry import get_network_class
from src.config.config import Config
from src.environment.environment_base import EnvironmentBase
from src.environment.environment import OpenAiEnvironment
from src.environment.observation import Observation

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
        # Ensure variance never goes below a small positive value
        self.var = np.maximum(new_var, 1e-2)
        self.count = total_count

    def normalize(self, x: np.ndarray) -> np.ndarray:
        """Normalize observation using running statistics."""
        normalized = (x - self.mean) / np.sqrt(self.var + 1e-8)
        # Clip to prevent extreme values
        return np.clip(normalized, -self.clip_range, self.clip_range)

class PPO:
    """ Proximal Policy Optimization (PPO) implementation """

    def __init__(self, config: Config, env: EnvironmentBase, run) -> None:
        self.config: Config = config
        self.env: EnvironmentBase = env
        self.optimizer: torch.optim.Optimizer | None = None
        self.run = run

        self.agent: ActorCritic = None
        self._create_agent()

        self.state: list = []
        self.actions: list = []
        self.actions_log_probability: list = []
        self.values: list = []
        self.rewards: list = []
        self.returns: list = []
        self.dones: list = []

        self.advantages: torch.Tensor = None

        # Observation normalization
        self.obs_normalizer: RunningMeanStd | None = None
        if self.config.PPO.normalize_observations:
            self.obs_normalizer = RunningMeanStd(shape=(self.env.observation_space,))
    
    def _create_agent(self) -> None:
        """ Create Actor-Critic agent based on the configuration and environment """
        network_class = get_network_class(self.config.Model.network_type)

        actor: Network = network_class(
            in_features=self.env.observation_space,
            hidden_dimensions=self.config.Model.hidden_dimensions,
            out_features=self.env.action_space,
            dropout=self.config.Model.dropout
        )

        critic: Network = network_class(
            in_features=self.env.observation_space,
            hidden_dimensions=self.config.Model.hidden_dimensions,
            out_features=1,
            dropout=self.config.Model.dropout
        )

        self.agent: ActorCritic = ActorCritic(actor, critic)

    def initialize_optimizer(self) -> None:
        """ Initialize optimizer for the PPO agent """
        self.optimizer: torch.optim.Optimizer = torch.optim.Adam(self.agent.parameters(), lr=self.config.PPO.learning_rate)

    def calculate_gae(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Calculate Generalized Advantage Estimation (GAE) and returns.

        GAE formula: A_t = sum_{l=0}^{T-t} (gamma * lambda)^l * delta_{t+l}
        where delta_t = r_t + gamma * V(s_{t+1}) * (1-done) - V(s_t)

        Returns:
            Tuple of (advantages, returns) as tensors
        """
        gamma = self.config.PPO.gamma
        gae_lambda = self.config.PPO.gae_lambda

        rewards = np.array(self.rewards)
        values = np.array(self.values)
        dones = np.array(self.dones)

        # Append 0 for terminal state value
        values_with_next = np.append(values, 0.0)

        advantages = np.zeros_like(rewards, dtype=np.float32)
        gae = 0.0

        # Calculate GAE in reverse order
        for t in reversed(range(len(rewards))):
            next_non_terminal = 1.0 - dones[t]
            delta = rewards[t] + gamma * values_with_next[t + 1] * next_non_terminal - values[t]
            gae = delta + gamma * gae_lambda * next_non_terminal * gae
            advantages[t] = gae

        # Returns = advantages + values (for value function target)
        returns = advantages + values

        return torch.tensor(advantages, dtype=torch.float32), torch.tensor(returns, dtype=torch.float32)

    def calculate_surrogate_loss(self, actions_log_probability_old: torch.Tensor, actions_log_probability_new: torch.Tensor, advantages: torch.Tensor) -> torch.Tensor:
        advantages = advantages.detach()
        policy_ratio = (actions_log_probability_new - actions_log_probability_old).exp()
        surrogate_loss_1 = policy_ratio * advantages
        surrogate_loss_2 = torch.clamp(
                policy_ratio, min=1.0-self.config.PPO.epsilon, max=1.0+self.config.PPO.epsilon
                ) * advantages
        surrogate_loss = torch.min(surrogate_loss_1, surrogate_loss_2)
        return surrogate_loss

    def calculate_losses(self, surrogate_loss: torch.Tensor, entropy: torch.Tensor, value_pred: torch.Tensor, returns: torch.Tensor) -> tuple:
        """ Calculate policy and value losses """
        entropy_bonus: torch.Tensor = self.config.PPO.entropy_coefficient * entropy
        policy_loss: torch.Tensor = -(surrogate_loss.mean() + entropy_bonus.mean())
        value_loss: torch.Tensor = f.smooth_l1_loss(returns, value_pred).mean()
        return policy_loss, value_loss

    def forward_pass(self) -> None:
        """
        Perform a forward pass through the environment using the PPO agent
        """
        state: Observation = self.env.reset()
        self.agent.train()

        done: bool = False
        episode_reward: float = 0.0
        self.state: list = []
        self.actions: list = []
        self.actions_log_probability: list = []
        self.values: list = []
        self.rewards: list = []
        self.dones: list = []

        # Collect raw observations for normalization update
        raw_observations: list = []

        logger.info("Starting new episode in PPO forward pass.")
        while not done:
            raw_obs = np.array(state.observation)
            raw_observations.append(raw_obs)

            # Normalize observation if enabled
            if self.obs_normalizer is not None:
                normalized_obs = self.obs_normalizer.normalize(raw_obs)
                state_tensor = torch.FloatTensor(normalized_obs).unsqueeze(0)
            else:
                state_tensor = torch.FloatTensor(raw_obs).unsqueeze(0)

            self.state.append(state_tensor)

            # agent predicts action and value
            action_pred, value_pred = self.agent(state_tensor)
            # Clamp logits to prevent numerical instability in softmax
            action_pred = torch.clamp(action_pred, min=-20, max=20)
            action_prob = f.softmax(action_pred, dim=-1)

            dist = distributions.Categorical(action_prob)
            action = dist.sample()
            log_prob_action = dist.log_prob(action)

            # step in the environment
            state: Observation = self.env.step(action.item())
            done = state.terminated or state.truncated

            # record data
            self.run.log({"reward": state.reward,
                          "value_pred": value_pred.item(),
                          "log_prob_action": log_prob_action.item(),
                          "action": action.item(),
                          "state": state.observation})
            self.actions.append(action)
            self.actions_log_probability.append(log_prob_action)
            self.values.append(value_pred.item())
            self.rewards.append(state.reward)
            self.dones.append(float(done))
            episode_reward += state.reward

        # Update observation normalizer with collected observations
        if self.obs_normalizer is not None:
            self.obs_normalizer.update(np.array(raw_observations))

        self.states = torch.cat(self.state)
        self.actions = torch.cat(self.actions)
        self.actions_log_probability = torch.cat(self.actions_log_probability)

        # Calculate GAE advantages and returns
        self.advantages, self.returns = self.calculate_gae()

        self.run.log({"episode_reward": episode_reward})
        logger.info("Episode finished. Calculating returns and advantages.")
        logger.info(f"Total episode reward: {episode_reward}")

        return episode_reward

    def update_policy(self) -> tuple:
        """ Update policy using PPO algorithm """
        total_policy_loss = 0
        total_value_loss = 0

        actions_log_probability_old = self.actions_log_probability.detach()
        actions = self.actions.detach()

        # create dataloader for batching
        training_results_dataset = TensorDataset(
                self.states,
                actions,
                actions_log_probability_old,
                self.advantages,
                self.returns
                )
        batch_dataset = DataLoader(
                training_results_dataset,
                batch_size=self.config.PPO.batch_size,
                shuffle=self.config.PPO.shuffle
            )

        num_batches = 0

        # PPO update steps
        for _ in range(self.config.PPO.PPO_steps):
            for batch_idx, (states, actions, actions_log_probability_old, advantages, returns) in enumerate(batch_dataset):

                # Normalize advantages per batch if enabled
                if self.config.PPO.normalize_advantages:
                    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

                # get new log prob of actions for all input states
                action_pred, value_pred = self.agent(states)
                value_pred = value_pred.squeeze(-1)
                # Clamp logits to prevent numerical instability in softmax
                action_pred = torch.clamp(action_pred, min=-20, max=20)
                action_prob = f.softmax(action_pred, dim=-1)
                probability_distribution_new = distributions.Categorical(action_prob)
                entropy = probability_distribution_new.entropy()

                # estimate new log probabilities using old actions
                actions_log_probability_new = probability_distribution_new.log_prob(actions)
                surrogate_loss = self.calculate_surrogate_loss(
                        actions_log_probability_old,
                        actions_log_probability_new,
                        advantages
                )

                policy_loss, value_loss = self.calculate_losses(
                        surrogate_loss,
                        entropy,
                        value_pred,
                        returns)
                self.optimizer.zero_grad()
                loss = policy_loss + self.config.PPO.value_loss_coefficient * value_loss
                loss.backward()

                # Gradient clipping
                torch.nn.utils.clip_grad_norm_(self.agent.parameters(), max_norm=self.config.PPO.max_grad_norm)

                self.optimizer.step()
                total_policy_loss += policy_loss.item()
                total_value_loss += value_loss.item()
                num_batches += 1

        return total_policy_loss / num_batches, total_value_loss / num_batches
    

    def evaluate(self):
        """ Evaluate the PPO agent """
        self.agent.eval()
        done = False
        episode_reward = 0
        observation: Observation = self.env.reset()
        state = observation.observation
        while not done:
            raw_obs = np.array(state)

            # Normalize observation if enabled
            if self.obs_normalizer is not None:
                normalized_obs = self.obs_normalizer.normalize(raw_obs)
                state_tensor = torch.FloatTensor(normalized_obs).unsqueeze(0)
            else:
                state_tensor = torch.FloatTensor(raw_obs).unsqueeze(0)

            with torch.no_grad():
                action_pred, _ = self.agent(state_tensor)
                action_pred = torch.clamp(action_pred, min=-20, max=20)
                action_prob = f.softmax(action_pred, dim=-1)
            action = torch.argmax(action_prob, dim=-1)
            observation = self.env.step(action.item())
            done = observation.terminated or observation.truncated
            state = observation.observation
            episode_reward += observation.reward
        return episode_reward / self.config.Environment.num_envs
    

    def save_model(self) -> None:
        """ Save the PPO agent model to the specified path """
        self.agent.save_model(self.config.save_model_path)

        # Save observation normalizer statistics if enabled
        if self.obs_normalizer is not None:
            normalizer_path = self.config.save_model_path + "_normalizer.npz"
            np.savez(
                normalizer_path,
                mean=self.obs_normalizer.mean,
                var=self.obs_normalizer.var,
                count=self.obs_normalizer.count
            )
            logger.info(f"Saved observation normalizer to {normalizer_path}")

    def load_model(self) -> None:
        """ Load the PPO agent model from the specified path """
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