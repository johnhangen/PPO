#!/usr/bin/env python3
from dataclasses import dataclass
import yaml

@dataclass
class EnvironmentConfig:
    name: str
    render_mode: str | None = None
    seed: int = 42
    num_envs: int = 1
    frame_stack: int = 1
    action_repeat: int = 1
    grayscale: bool = False

    def __post_init__(self):
        if self.render_mode not in ["human", "rgb_array", None]:
            raise ValueError(f"Invalid render_mode: {self.render_mode}")
        if self.num_envs < 1:
            raise ValueError(f"num_envs must be at least 1, got: {self.num_envs}")
        if self.frame_stack < 1:
            raise ValueError(f"frame_stack must be at least 1, got: {self.frame_stack}")
        if self.action_repeat < 1:
            raise ValueError(f"action_repeat must be at least 1, got: {self.action_repeat}")

@dataclass
class LoggingConfig:
    level: str
    log_to_file: bool
    filemode: str
    log_file_path: str
    format: str

    def __post_init__(self):
        valid_levels = ["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]
        if self.level not in valid_levels:
            raise ValueError(f"Invalid logging level: {self.level}")
        
@dataclass
class wandbConfig:
    mode: str

@dataclass
class ModelConfig:
    dropout: float
    hidden_dimensions: int
    network_type: str = "mlp"
    action_type: str = "discrete"
    device: str = "auto"  # "auto", "cuda", or "cpu"

@dataclass
class PPOConfig:
    learning_rate: float
    gamma: float
    PPO_steps: int
    batch_size: int
    shuffle: bool
    epsilon: float
    entropy_coefficient: float
    value_loss_coefficient: float
    gae_lambda: float = 0.95
    max_grad_norm: float = 0.5
    normalize_observations: bool = True
    normalize_advantages: bool = True
    steps_per_update: int = 2048
    anneal_lr: bool = True
    clip_rewards: bool = False
    reward_clip_range: float = 1.0

@dataclass
class trainingConfig:
    max_episodes: int
    save_best_model: bool = True
    eval_frequency: int = 10  # Evaluate every N updates

@dataclass
class Config:
    Environment: EnvironmentConfig
    Logging: LoggingConfig
    wandb: wandbConfig
    Model: ModelConfig
    PPO: PPOConfig
    Training: trainingConfig

    @property
    def project_name(self) -> str:
        """Derive wandb project name from environment name."""
        env_name = self.Environment.name.replace("-", "_")
        return f"PPO_{env_name}"

    @property
    def save_model_path(self) -> str:
        """Derive model save path from environment name."""
        env_name = self.Environment.name.lower().replace("-", "_")
        return f"models/ppo_{env_name}"

    @staticmethod
    def load_config(config_path: str) -> 'Config':
        with open(config_path) as f:
            config_dict = yaml.safe_load(f)

        Environment_config = EnvironmentConfig(**config_dict["Environment"])
        Logging_config = LoggingConfig(**config_dict["Logging"])
        wandb_config = wandbConfig(**config_dict["wandb"])
        Model_config = ModelConfig(**config_dict["Model"])
        PPO_config = PPOConfig(**config_dict["PPO"])
        Training_config = trainingConfig(**config_dict["Training"])

        return Config(
            Environment=Environment_config,
            Logging=Logging_config,
            wandb=wandb_config,
            Model=Model_config,
            PPO=PPO_config,
            Training=Training_config,
        )