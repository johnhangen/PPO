#!/usr/bin/env python3
"""Environment wrappers for frame stacking, action repeat, and grayscale conversion."""

import gymnasium as gym
from gymnasium import spaces
import numpy as np
from collections import deque


class GrayscaleWrapper(gym.ObservationWrapper):
    """Convert RGB observations to grayscale."""

    def __init__(self, env: gym.Env):
        super().__init__(env)
        old_space = env.observation_space
        self.observation_space = spaces.Box(
            low=0,
            high=255,
            shape=(old_space.shape[0], old_space.shape[1], 1),
            dtype=np.uint8
        )

    def observation(self, obs: np.ndarray) -> np.ndarray:
        # RGB to grayscale using luminosity method
        gray = np.dot(obs[..., :3], [0.299, 0.587, 0.114])
        return gray[:, :, np.newaxis].astype(np.uint8)


class ActionRepeatWrapper(gym.Wrapper):
    """Repeat each action for multiple frames and sum rewards."""

    def __init__(self, env: gym.Env, repeat: int = 4):
        super().__init__(env)
        self.repeat = repeat

    def step(self, action):
        total_reward = 0.0
        for _ in range(self.repeat):
            obs, reward, terminated, truncated, info = self.env.step(action)
            total_reward += reward
            if terminated or truncated:
                break
        return obs, total_reward, terminated, truncated, info


class FrameStackWrapper(gym.ObservationWrapper):
    """Stack multiple frames along the channel dimension."""

    def __init__(self, env: gym.Env, num_stack: int = 4):
        super().__init__(env)
        self.num_stack = num_stack
        self.frames = deque(maxlen=num_stack)

        old_space = env.observation_space
        # Stack along channel dimension (last dim for HWC)
        new_shape = (old_space.shape[0], old_space.shape[1], old_space.shape[2] * num_stack)
        self.observation_space = spaces.Box(
            low=0,
            high=255,
            shape=new_shape,
            dtype=np.uint8
        )

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        # Fill buffer with initial frame
        for _ in range(self.num_stack):
            self.frames.append(obs)
        return self._get_observation(), info

    def observation(self, obs: np.ndarray) -> np.ndarray:
        self.frames.append(obs)
        return self._get_observation()

    def _get_observation(self) -> np.ndarray:
        # Stack frames along channel dimension (axis=2 for HWC)
        return np.concatenate(list(self.frames), axis=2)


def make_env_with_wrappers(env_name: str, render_mode=None, grayscale: bool = False,
                           action_repeat: int = 1, frame_stack: int = 1, seed: int = 0):
    """Create environment with optional wrappers.

    Args:
        env_name: Gymnasium environment name
        render_mode: Render mode for the environment
        grayscale: Whether to convert to grayscale
        action_repeat: Number of times to repeat each action
        frame_stack: Number of frames to stack
        seed: Random seed for the environment

    Returns:
        Wrapped gymnasium environment
    """
    env = gym.make(env_name, render_mode=render_mode)

    # Apply wrappers in order: grayscale -> action_repeat -> frame_stack
    if grayscale:
        env = GrayscaleWrapper(env)

    if action_repeat > 1:
        env = ActionRepeatWrapper(env, repeat=action_repeat)

    if frame_stack > 1:
        env = FrameStackWrapper(env, num_stack=frame_stack)

    env.reset(seed=seed)
    return env
