from dataclasses import dataclass
import yaml

@dataclass
class EnvironmentConfig:
    name: str
    render_mode: str = "human"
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
class Config:
    Environment: EnvironmentConfig
    Logging: LoggingConfig

    @staticmethod
    def load_config(config_path: str) -> 'Config':
        with open(config_path) as f:
            config_dict = yaml.safe_load(f)

        Environment_config = EnvironmentConfig(**config_dict["Environment"])
        Logging_config = LoggingConfig(**config_dict["Logging"])

        return Config(
            Environment=Environment_config,
            Logging=Logging_config,
        )