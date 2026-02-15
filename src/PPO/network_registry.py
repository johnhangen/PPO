#!/usr/bin/env python3
"""Network registry for PPO agent networks."""

from src.PPO.network import Network
from src.PPO.cnn_network import CNNNetwork

# Registry mapping network type strings to classes
NETWORK_REGISTRY = {
    "mlp": Network,
    "cnn": CNNNetwork,
}


def get_network_class(network_type: str):
    """Get network class by type string.

    Args:
        network_type: Network type identifier (e.g., "mlp", "cnn")

    Returns:
        Network class corresponding to the type

    Raises:
        ValueError: If network_type is not in registry
    """
    if network_type not in NETWORK_REGISTRY:
        raise ValueError(
            f"Unknown network type: {network_type}. "
            f"Available types: {list(NETWORK_REGISTRY.keys())}"
        )
    return NETWORK_REGISTRY[network_type]
