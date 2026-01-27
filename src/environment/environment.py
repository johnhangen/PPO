from src.environment.environment_base import EnvironmentBase
from src.environment.observation import Observation
from src.config.config import Config

import gymnasium as gym
import logging


logger = logging.getLogger(__name__)

class OpenAiEnvironment(EnvironmentBase):

    def __init__(self, config: Config) -> None:
        self.config = config

        self.env = None
        self._on_create()
        logger.info(f"Initialized OpenAI Gym Environment: {self.config.Environment.name}")

    def _on_create(self) -> None:
        self.env = gym.make(
            self.config.Environment.name, 
            render_mode=self.config.Environment.render_mode
            )
        
        self.env.reset(
            seed=self.config.Environment.seed
            )
        
    def reset(self) -> Observation:
        """Reset the environment to an initial state."""
        logger.info("Resetting environment.")
        observation, info = self.env.reset()
        return Observation(observation, 0.0, False, False, info)
    
    def step(self, action) -> Observation:
        """Take a step in the environment using the given action."""
        observation, reward, terminated, truncated, info = self.env.step(action)
        return Observation(observation, reward, terminated, truncated, info)

    def close(self) -> None:
        """Clean up resources used by the environment."""
        logger.info("Closing environment.")
        self.env.close()

    @property
    def action_space(self) -> int:
        """Return the action space of the environment."""
        logger.info(f"Action Space: {self.env.action_space}")
        return self.env.action_space.n if hasattr(self.env.action_space, "n") else self.env.action_space.shape[0]
    
    @property
    def observation_space(self) -> int:
        """Return the observation space of the environment."""
        logger.info(f"Observation Space: {self.env.observation_space}")
        return self.env.observation_space.shape[0]