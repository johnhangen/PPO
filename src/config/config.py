#!/usr/bin/env python3
from dataclasses import dataclass
import yaml

@dataclass
class EnvironmentConfig:
    name: str
    render_mode: str | None = None
    seed: int = 42

    def __post_init__(self):
        if self.render_mode not in ["human", "rgb_array", None]:
            raise ValueError(f"Invalid render_mode: {self.render_mode}")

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
    project_name: str
    mode: str
        
@dataclass
class ModelConfig:
    dropout: bool
    hidden_dimensions: int
    save_model_path: str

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

@dataclass
class trainingConfig:
    max_episodes: int

@dataclass
class Config:
    Environment: EnvironmentConfig
    Logging: LoggingConfig
    wandb: wandbConfig
    Model: ModelConfig
    PPO: PPOConfig
    Training: trainingConfig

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