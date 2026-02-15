from src.environment.environment_base import EnvironmentBase
from src.environment.observation import Observation
from src.environment.wrappers import make_env_with_wrappers
from src.config.config import Config

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import logging


logger = logging.getLogger(__name__)

class OpenAiEnvironment(EnvironmentBase):

    def __init__(self, config: Config) -> None:
        self.config = config

        self.env = None
        self._on_create()

        # Detect observation and action space types
        self._is_image_obs = self._detect_image_observation()
        self._is_continuous_action = self._detect_continuous_action()

        logger.info(f"Initialized OpenAI Gym Environment: {self.config.Environment.name}")
        logger.info(f"Image observations: {self._is_image_obs}, Continuous actions: {self._is_continuous_action}")

    def _on_create(self) -> None:
        self.env = make_env_with_wrappers(
            env_name=self.config.Environment.name,
            render_mode=self.config.Environment.render_mode,
            grayscale=self.config.Environment.grayscale,
            action_repeat=self.config.Environment.action_repeat,
            frame_stack=self.config.Environment.frame_stack,
            seed=self.config.Environment.seed
        )

    def _detect_image_observation(self) -> bool:
        """Detect if observation space is image-based (3D with channel dimension)."""
        obs_space = self.env.observation_space
        if isinstance(obs_space, spaces.Box) and len(obs_space.shape) == 3:
            # 3D observation with shape (H, W, C) or (C, H, W)
            return True
        return False

    def _detect_continuous_action(self) -> bool:
        """Detect if action space is continuous (Box) vs discrete."""
        return isinstance(self.env.action_space, spaces.Box)
        
    def reset(self) -> Observation:
        """Reset the environment to an initial state."""
        logger.info("Resetting environment.")
        observation, info = self.env.reset()
        observation = self._preprocess_observation(observation)
        return Observation(observation, 0.0, False, False, info)

    def step(self, action) -> Observation:
        """Take a step in the environment using the given action."""
        observation, reward, terminated, truncated, info = self.env.step(action)
        observation = self._preprocess_observation(observation)
        return Observation(observation, reward, terminated, truncated, info)

    def _preprocess_observation(self, obs: np.ndarray) -> np.ndarray:
        """Preprocess observation (normalize images, convert HWC to CHW)."""
        if self._is_image_obs:
            # Normalize pixel values from [0, 255] to [0, 1]
            obs = obs.astype(np.float32) / 255.0
            # Convert from HWC (height, width, channels) to CHW (channels, height, width)
            obs = np.transpose(obs, (2, 0, 1))
        return obs

    def close(self) -> None:
        """Clean up resources used by the environment."""
        logger.info("Closing environment.")
        self.env.close()

    @property
    def action_space(self) -> int:
        """Return the action space dimension of the environment."""
        logger.info(f"Action Space: {self.env.action_space}")
        if hasattr(self.env.action_space, "n"):
            return self.env.action_space.n
        else:
            return self.env.action_space.shape[0]

    @property
    def observation_space(self):
        """Return the observation space shape.

        Returns:
            tuple for image observations (C, H, W)
            int for vector observations (flat dimension)
        """
        logger.info(f"Observation Space: {self.env.observation_space}")
        if self._is_image_obs:
            # Return (C, H, W) after preprocessing
            h, w, c = self.env.observation_space.shape
            return (c, h, w)
        else:
            return self.env.observation_space.shape[0]

    @property
    def action_bounds(self) -> tuple:
        """Return action bounds for continuous action spaces.

        Returns:
            Tuple of (low, high) numpy arrays, or (None, None) for discrete spaces
        """
        if self._is_continuous_action:
            return (self.env.action_space.low, self.env.action_space.high)
        return (None, None)

    @property
    def is_image_observation(self) -> bool:
        """Return whether observations are images."""
        return self._is_image_obs

    @property
    def is_continuous_action(self) -> bool:
        """Return whether action space is continuous."""
        return self._is_continuous_action