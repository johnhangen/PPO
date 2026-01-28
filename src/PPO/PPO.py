#!/usr/bin/env python3
from src.PPO.actor_critic import ActorCritic
from src.PPO.network import Network
from src.config.config import Config
from src.environment.environment_base import EnvironmentBase
from src.environment.environment import OpenAiEnvironment
from src.environment.observation import Observation

import torch
import logging
import torch.nn.functional as f
from torch import distributions
from torch.utils.data import DataLoader, TensorDataset

logger = logging.getLogger(__name__)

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

        self.advantages: torch.Tensor = None
    
    def _create_agent(self) -> None:
        """ Create Actor-Critic agent based on the configuration and environment """
        actor: Network = Network(
            in_features=self.env.observation_space,
            hidden_dimensions=self.config.Model.hidden_dimensions,
            out_features=self.env.action_space,
            dropout=self.config.Model.dropout
        )
        
        critic: Network = Network(
            in_features=self.env.observation_space,
            hidden_dimensions=self.config.Model.hidden_dimensions,
            out_features=1,
            dropout=self.config.Model.dropout
        )

        self.agent: ActorCritic = ActorCritic(actor, critic)

    def initialize_optimizer(self) -> None:
        """ Initialize optimizer for the PPO agent """
        self.optimizer: torch.optim.Optimizer = torch.optim.Adam(self.agent.parameters(), lr=self.config.PPO.learning_rate)

    def calculate_returns(self) -> None:
        """ Calculate discounted returns """
        returns = []
        cumulative_reward = 0
        for r in reversed(self.rewards):
            cumulative_reward = r + cumulative_reward * self.config.PPO.gamma
            returns.insert(0, cumulative_reward)
        returns = torch.tensor(returns)

        # normalize the return
        self.returns = (returns - returns.mean()) / returns.std()
    
    def calculate_advantages(self) -> torch.Tensor:
        """ Calculate advantages """
        advantages = self.returns - self.values
        return advantages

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
        self.returns: list = []

        logger.info("Starting new episode in PPO forward pass.")
        while not done:
            state: torch.FloatTensor = torch.FloatTensor(state.observation).unsqueeze(0)
            self.state.append(state)
            
            # agent predicts action and value
            action_pred, value_pred = self.agent(state)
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
            episode_reward += state.reward

        self.states = torch.cat(self.state)
        self.actions = torch.cat(self.actions)
        self.actions_log_probability = torch.cat(self.actions_log_probability)
        self.values = torch.tensor(self.values)
        self.calculate_returns()
        self.advantages =self.calculate_advantages()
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
        
        # PPO update steps
        for _ in range(self.config.PPO.PPO_steps):
            for batch_idx, (states, actions, actions_log_probability_old, advantages, returns) in enumerate(batch_dataset):

                # get new log prob of actions for all input states
                action_pred, value_pred = self.agent(states)
                value_pred = value_pred.squeeze(-1)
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
                self.optimizer.step()
                total_policy_loss += policy_loss.item()
                total_value_loss += value_loss.item()

        return total_policy_loss / self.config.PPO.PPO_steps, total_value_loss / self.config.PPO.PPO_steps
    

    def evaluate(self):
        """ Evaluate the PPO agent """
        self.agent.eval()
        done = False
        episode_reward = 0
        observation: Observation = self.env.reset()
        state = observation.observation
        while not done:
            state = torch.FloatTensor(state).unsqueeze(0)
            with torch.no_grad():
                action_pred, _ = self.agent(state)
                action_prob = f.softmax(action_pred, dim=-1)
            action = torch.argmax(action_prob, dim=-1)
            observation = self.env.step(action.item())
            done = observation.terminated or observation.truncated
            state = observation.observation
            episode_reward += observation.reward
        return episode_reward
    

    def save_model(self) -> None:
        """ Save the PPO agent model to the specified path """
        self.agent.save_model(self.config.Model.save_model_path)

    def load_model(self) -> None:
        """ Load the PPO agent model from the specified path """
        self.agent.load_model(self.config.Model.save_model_path)