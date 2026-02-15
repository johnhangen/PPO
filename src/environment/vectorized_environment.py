#!/usr/bin/env python3
"""Vectorized environment wrapper using gymnasium.vector.SyncVectorEnv."""

from src.environment.environment_base import EnvironmentBase
from src.environment.wrappers import make_env_with_wrappers
from src.config.config import Config

import gymnasium as gym
from gymnasium import spaces
from gymnasium.vector import SyncVectorEnv
import numpy as np
import logging


logger = logging.getLogger(__name__)


def make_env(config: Config, env_idx: int):
    """Factory function to create a single environment instance with wrappers.

    Args:
        config: Configuration object
        env_idx: Index of this environment (used for seed offset)

    Returns:
        Callable that creates the environment
    """
    def _init():
        env = make_env_with_wrappers(
            env_name=config.Environment.name,
            render_mode=config.Environment.render_mode,
            grayscale=config.Environment.grayscale,
            action_repeat=config.Environment.action_repeat,
            frame_stack=config.Environment.frame_stack,
            seed=config.Environment.seed + env_idx
        )
        return env
    return _init


class VectorizedEnvironment(EnvironmentBase):
    """Wrapper around gymnasium.vector.SyncVectorEnv for parallel environment execution.

    This class provides a vectorized interface where:
    - reset() returns (num_envs, obs_dim) array
    - step() takes (num_envs,) actions and returns batched results
    - Environments auto-reset when they terminate
    """

    def __init__(self, config: Config) -> None:
        self.config = config
        self.num_envs = config.Environment.num_envs

        self.envs = SyncVectorEnv([
            make_env(config, i) for i in range(self.num_envs)
        ])

        # Detect observation and action space types
        self._is_image_obs = self._detect_image_observation()
        self._is_continuous_action = self._detect_continuous_action()

        logger.info(f"Initialized VectorizedEnvironment with {self.num_envs} parallel envs: {config.Environment.name}")
        logger.info(f"Image observations: {self._is_image_obs}, Continuous actions: {self._is_continuous_action}")

    def _detect_image_observation(self) -> bool:
        """Detect if observation space is image-based (3D with channel dimension)."""
        obs_space = self.envs.single_observation_space
        if isinstance(obs_space, spaces.Box) and len(obs_space.shape) == 3:
            return True
        return False

    def _detect_continuous_action(self) -> bool:
        """Detect if action space is continuous (Box) vs discrete."""
        return isinstance(self.envs.single_action_space, spaces.Box)

    def _preprocess_observation(self, obs: np.ndarray) -> np.ndarray:
        """Preprocess observation (normalize images, convert HWC to CHW).

        Args:
            obs: Observations of shape (num_envs, H, W, C) for images
                 or (num_envs, obs_dim) for vectors

        Returns:
            Preprocessed observations
        """
        if self._is_image_obs:
            # Normalize pixel values from [0, 255] to [0, 1]
            obs = obs.astype(np.float32) / 255.0
            # Convert from (N, H, W, C) to (N, C, H, W)
            obs = np.transpose(obs, (0, 3, 1, 2))
        return obs

    def reset(self) -> np.ndarray:
        """Reset all environments to initial states.

        Returns:
            observations: np.ndarray of shape (num_envs, obs_dim) or (num_envs, C, H, W)
        """
        logger.info("Resetting all vectorized environments.")
        observations, infos = self.envs.reset()
        observations = self._preprocess_observation(observations)
        return observations

    def step(self, actions: np.ndarray) -> tuple:
        """Take a step in all environments using the given actions.

        Args:
            actions: np.ndarray of shape (num_envs,) for discrete
                     or (num_envs, action_dim) for continuous

        Returns:
            observations: np.ndarray of shape (num_envs, obs_dim) or (num_envs, C, H, W)
            rewards: np.ndarray of shape (num_envs,)
            terminateds: np.ndarray of shape (num_envs,) - True if episode terminated
            truncateds: np.ndarray of shape (num_envs,) - True if episode truncated
            infos: dict with additional info

        Note: Vectorized envs auto-reset when done. The returned observations
        are the initial states of the new episodes for terminated envs.
        """
        observations, rewards, terminateds, truncateds, infos = self.envs.step(actions)
        observations = self._preprocess_observation(observations)
        return observations, rewards, terminateds, truncateds, infos

    def close(self) -> None:
        """Clean up resources used by all environments."""
        logger.info("Closing all vectorized environments.")
        self.envs.close()

    @property
    def action_space(self) -> int:
        """Return the action space dimension of a single environment."""
        single_action_space = self.envs.single_action_space
        logger.info(f"Action Space: {single_action_space}")
        if hasattr(single_action_space, "n"):
            return single_action_space.n
        else:
            return single_action_space.shape[0]

    @property
    def observation_space(self):
        """Return the observation space shape of a single environment.

        Returns:
            tuple for image observations (C, H, W) after preprocessing
            int for vector observations (flat dimension)
        """
        single_obs_space = self.envs.single_observation_space
        logger.info(f"Observation Space: {single_obs_space}")
        if self._is_image_obs:
            # Return (C, H, W) after preprocessing
            h, w, c = single_obs_space.shape
            return (c, h, w)
        else:
            return single_obs_space.shape[0]

    @property
    def action_bounds(self) -> tuple:
        """Return action bounds for continuous action spaces.

        Returns:
            Tuple of (low, high) numpy arrays, or (None, None) for discrete spaces
        """
        if self._is_continuous_action:
            single_action_space = self.envs.single_action_space
            return (single_action_space.low, single_action_space.high)
        return (None, None)

    @property
    def is_image_observation(self) -> bool:
        """Return whether observations are images."""
        return self._is_image_obs

    @property
    def is_continuous_action(self) -> bool:
        """Return whether action space is continuous."""
        return self._is_continuous_action
