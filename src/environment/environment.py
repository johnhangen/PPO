from src.environment.environment_base import EnvironmentBase
from src.environment.observation import Observation
from src.config.config import Config

import gymnasium as gym
import logging


logger = logging.getLogger(__name__)

class OpenAiEnvironment(EnvironmentBase):

    def __init__(self, config: Config):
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
        
    def reset(self) -> tuple:
        """Reset the environment to an initial state."""
        observation, info = self.env.reset()
        return observation, info
    
    def step(self, action) -> Observation:
        """Take a step in the environment using the given action."""
        observation, reward, terminated, truncated, info = self.env.step(action)
        return Observation(observation, reward, terminated, truncated, info)

    def close(self) -> None:
        """Clean up resources used by the environment."""
        self.env.close()