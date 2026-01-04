"""Configuration management."""

import os
from dataclasses import dataclass


@dataclass
class AppConfig:
    """Application configuration."""
    debug: bool = False
    log_level: str = "INFO"
    max_workers: int = 4


def load_config():
    """Load configuration from environment."""
    # TODO: Add support for config files
    return {
        "debug": os.getenv("DEBUG", "false").lower() == "true",
        "log_level": os.getenv("LOG_LEVEL", "INFO"),
        "value": int(os.getenv("VALUE", "10")),
    }


def validate_config(config):
    """Validate configuration values."""
    # TODO: Implement proper validation
    required_keys = ["debug", "log_level"]
    for key in required_keys:
        if key not in config:
            raise ValueError(f"Missing required config key: {key}")
    return True

