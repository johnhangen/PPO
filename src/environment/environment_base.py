from abc import ABC, abstractmethod


class EnvironmentBase(ABC):

    @abstractmethod
    def reset(self):
        """Reset the environment to an initial state."""
        pass

    @abstractmethod
    def step(self, action):
        """Take an action in the environment and return the result.

        Args:
            action: The action to take.

        Returns:
            A tuple of (observation, reward, done, info).
        """
        pass

    @abstractmethod
    def close(self):
        """Clean up resources used by the environment."""
        pass

    @property
    @abstractmethod
    def action_space(self):
        """Return the action space of the environment."""
        pass

    @property
    @abstractmethod
    def observation_space(self):
        """Return the observation space of the environment."""
        pass