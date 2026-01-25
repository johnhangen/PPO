from src.config.config import Config

import pathlib
import os
import logging

def main():
    # Load configuration
    config = Config.load_config(
                            config_path=pathlib.Path(os.getcwd()) / "src" / "config" / "base_config.yaml",
                        )
    
    # Setup logging
    logging.basicConfig(
        level=config.Logging.level,
        format=config.Logging.format,
        filemode=config.Logging.filemode,
        filename=config.Logging.log_file_path if config.Logging.log_to_file else None
    )

    logger = logging.getLogger(__name__)
    logger.info(f"Starting run: {config.Environment.name}")


if __name__ == "__main__":
    main()