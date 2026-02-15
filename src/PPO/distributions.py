#!/usr/bin/env python3
"""Action distribution classes for PPO agent."""

import torch
import torch.nn.functional as f
from torch import distributions
from abc import ABC, abstractmethod
from typing import Optional, Tuple
import numpy as np


class ActionDistribution(ABC):
    """Abstract base class for action distributions."""

    @abstractmethod
    def sample(self) -> torch.Tensor:
        """Sample actions from the distribution."""
        pass

    @abstractmethod
    def log_prob(self, actions: torch.Tensor) -> torch.Tensor:
        """Compute log probability of given actions."""
        pass

    @abstractmethod
    def entropy(self) -> torch.Tensor:
        """Compute entropy of the distribution."""
        pass


class DiscreteDistribution(ActionDistribution):
    """Categorical distribution for discrete action spaces."""

    def __init__(self, logits: torch.Tensor):
        """Initialize discrete distribution.

        Args:
            logits: Raw network outputs (logits), shape (batch, num_actions)
        """
        # Clamp logits for numerical stability
        logits = torch.clamp(logits, min=-20, max=20)
        probs = f.softmax(logits, dim=-1)
        self.dist = distributions.Categorical(probs)

    def sample(self) -> torch.Tensor:
        """Sample discrete actions."""
        return self.dist.sample()

    def log_prob(self, actions: torch.Tensor) -> torch.Tensor:
        """Compute log probability of discrete actions."""
        return self.dist.log_prob(actions)

    def entropy(self) -> torch.Tensor:
        """Compute entropy of the categorical distribution."""
        return self.dist.entropy()


class ContinuousDistribution(ActionDistribution):
    """Gaussian distribution with Tanh squashing for bounded continuous actions.

    The network outputs mean and log_std for each action dimension.
    Actions are sampled from N(mean, std) and then squashed through tanh
    to bound them to [-1, 1], which is then scaled to the actual action bounds.
    """

    def __init__(
        self,
        logits: torch.Tensor,
        action_dim: int,
        action_low: Optional[np.ndarray] = None,
        action_high: Optional[np.ndarray] = None,
        log_std_min: float = -20.0,
        log_std_max: float = 2.0
    ):
        """Initialize continuous distribution.

        Args:
            logits: Raw network outputs, shape (batch, action_dim * 2)
                    First half is mean, second half is log_std
            action_dim: Number of action dimensions
            action_low: Lower bounds for each action dimension
            action_high: Upper bounds for each action dimension
            log_std_min: Minimum log standard deviation
            log_std_max: Maximum log standard deviation
        """
        self.action_dim = action_dim
        self.log_std_min = log_std_min
        self.log_std_max = log_std_max

        # Set default bounds if not provided
        if action_low is None:
            action_low = np.full(action_dim, -1.0)
        if action_high is None:
            action_high = np.full(action_dim, 1.0)

        self.action_low = torch.tensor(action_low, dtype=torch.float32, device=logits.device)
        self.action_high = torch.tensor(action_high, dtype=torch.float32, device=logits.device)

        # Split logits into mean and log_std
        self.mean = logits[:, :action_dim]
        log_std = logits[:, action_dim:]

        # Clamp mean to prevent NaN (tanh will squash anyway)
        self.mean = torch.clamp(self.mean, min=-10.0, max=10.0)

        # Handle NaN values - replace with zeros
        self.mean = torch.nan_to_num(self.mean, nan=0.0)
        log_std = torch.nan_to_num(log_std, nan=0.0)

        self.log_std = torch.clamp(log_std, min=log_std_min, max=log_std_max)
        self.std = torch.exp(self.log_std)

        self.dist = distributions.Normal(self.mean, self.std)

        # Store for log_prob correction
        self._sampled_raw = None

    def sample(self) -> torch.Tensor:
        """Sample continuous actions with tanh squashing.

        Returns:
            Tensor of shape (batch, action_dim) with actions in [action_low, action_high]
        """
        # Sample from Gaussian
        raw_action = self.dist.rsample()  # Use rsample for reparameterization
        self._sampled_raw = raw_action

        # Squash through tanh to [-1, 1]
        squashed = torch.tanh(raw_action)

        # Scale to action bounds
        scaled = self._scale_action(squashed)

        return scaled

    def _scale_action(self, squashed: torch.Tensor) -> torch.Tensor:
        """Scale squashed action from [-1, 1] to [action_low, action_high]."""
        # Linear interpolation: low + (squashed + 1) / 2 * (high - low)
        return self.action_low + (squashed + 1.0) / 2.0 * (self.action_high - self.action_low)

    def _unscale_action(self, scaled: torch.Tensor) -> torch.Tensor:
        """Unscale action from [action_low, action_high] to [-1, 1]."""
        return 2.0 * (scaled - self.action_low) / (self.action_high - self.action_low) - 1.0

    def log_prob(self, actions: torch.Tensor, raw_actions: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Compute log probability of actions with tanh squashing correction.

        Args:
            actions: Scaled actions in [action_low, action_high], shape (batch, action_dim)
            raw_actions: Optional pre-tanh actions for exact log prob calculation

        Returns:
            Log probabilities, shape (batch,)
        """
        if raw_actions is not None:
            # Use stored raw actions for exact computation
            squashed = torch.tanh(raw_actions)
            log_prob = self.dist.log_prob(raw_actions)
        else:
            # Invert the scaling and tanh to get raw actions
            squashed = self._unscale_action(actions)
            # Clamp to avoid numerical issues at tanh boundaries
            squashed = torch.clamp(squashed, min=-0.999, max=0.999)
            raw = torch.atanh(squashed)
            log_prob = self.dist.log_prob(raw)

        # Sum over action dimensions
        log_prob = log_prob.sum(dim=-1)

        # Apply tanh squashing correction: log(1 - tanh^2(x))
        log_prob -= torch.log(1 - squashed.pow(2) + 1e-6).sum(dim=-1)

        return log_prob

    def entropy(self) -> torch.Tensor:
        """Compute entropy of the Gaussian distribution (before squashing).

        Note: This is an approximation since exact entropy with tanh squashing
        is intractable. We use the Gaussian entropy as a proxy.
        """
        return self.dist.entropy().sum(dim=-1)

    def get_raw_actions(self) -> Optional[torch.Tensor]:
        """Return the raw (pre-tanh) actions from the last sample."""
        return self._sampled_raw


def get_distribution(
    logits: torch.Tensor,
    action_type: str,
    action_dim: Optional[int] = None,
    action_low: Optional[np.ndarray] = None,
    action_high: Optional[np.ndarray] = None
) -> ActionDistribution:
    """Factory function to create appropriate action distribution.

    Args:
        logits: Raw network outputs
        action_type: "discrete" or "continuous"
        action_dim: Number of action dimensions (required for continuous)
        action_low: Lower bounds for continuous actions
        action_high: Upper bounds for continuous actions

    Returns:
        ActionDistribution instance

    Raises:
        ValueError: If action_type is unknown
    """
    if action_type == "discrete":
        return DiscreteDistribution(logits)
    elif action_type == "continuous":
        if action_dim is None:
            raise ValueError("action_dim required for continuous distribution")
        return ContinuousDistribution(logits, action_dim, action_low, action_high)
    else:
        raise ValueError(f"Unknown action type: {action_type}. Use 'discrete' or 'continuous'.")
