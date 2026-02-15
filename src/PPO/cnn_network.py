#!/usr/bin/env python3
"""CNN network for image-based observations (e.g., CarRacing-v3)."""

import torch
import torch.nn as nn
import torch.nn.functional as f
import numpy as np
import logging

logger = logging.getLogger(__name__)


class CNNNetwork(nn.Module):
    """Nature DQN-style CNN for 96x96 RGB image observations.

    Architecture:
        Conv2d(3, 32, 8x8, stride=4) -> ReLU
        Conv2d(32, 64, 4x4, stride=2) -> ReLU
        Conv2d(64, 64, 3x3, stride=1) -> ReLU
        Flatten -> FC(hidden_dimensions) -> ReLU -> FC(out_features)
    """

    def __init__(self, in_features: tuple, hidden_dimensions: int, out_features: int, dropout: float):
        """Initialize CNN network.

        Args:
            in_features: Input shape (channels, height, width), e.g., (3, 96, 96)
            hidden_dimensions: Size of the hidden FC layer
            out_features: Output dimension (action space size or 1 for critic)
            dropout: Dropout probability (applied after FC hidden layer)
        """
        super().__init__()

        # Handle both tuple and int inputs for backward compatibility
        if isinstance(in_features, int):
            # Assume 96x96 RGB if given flat dimension
            self.in_channels = 3
            self.input_height = 96
            self.input_width = 96
        else:
            self.in_channels = in_features[0]
            self.input_height = in_features[1]
            self.input_width = in_features[2]

        # Convolutional layers (Nature DQN architecture)
        self.conv1 = nn.Conv2d(self.in_channels, 32, kernel_size=8, stride=4)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=4, stride=2)
        self.conv3 = nn.Conv2d(64, 64, kernel_size=3, stride=1)

        # Calculate flattened size after conv layers
        self.conv_output_size = self._get_conv_output_size()

        # Fully connected layers
        self.fc1 = nn.Linear(self.conv_output_size, hidden_dimensions)
        self.fc2 = nn.Linear(hidden_dimensions, out_features)
        self.dropout = nn.Dropout(p=dropout if isinstance(dropout, float) else 0.0)

        # Initialize weights
        self._init_weights()

    def _get_conv_output_size(self) -> int:
        """Calculate the output size of conv layers for the given input shape."""
        # Create a dummy input to calculate output size
        dummy_input = torch.zeros(1, self.in_channels, self.input_height, self.input_width)
        with torch.no_grad():
            x = f.relu(self.conv1(dummy_input))
            x = f.relu(self.conv2(x))
            x = f.relu(self.conv3(x))
            return x.view(1, -1).size(1)

    def _init_weights(self):
        """Initialize network weights using orthogonal initialization."""
        # Conv layers with sqrt(2) gain for ReLU
        for conv in [self.conv1, self.conv2, self.conv3]:
            nn.init.orthogonal_(conv.weight, gain=np.sqrt(2))
            nn.init.constant_(conv.bias, 0.0)

        # FC hidden layer
        nn.init.orthogonal_(self.fc1.weight, gain=np.sqrt(2))
        nn.init.constant_(self.fc1.bias, 0.0)

        # Output layer with smaller initialization
        nn.init.orthogonal_(self.fc2.weight, gain=0.01)
        nn.init.constant_(self.fc2.bias, 0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the network.

        Args:
            x: Input tensor of shape (batch, channels, height, width)

        Returns:
            Output tensor of shape (batch, out_features)
        """
        # Convolutional layers
        x = f.relu(self.conv1(x))
        x = f.relu(self.conv2(x))
        x = f.relu(self.conv3(x))

        # Flatten
        x = x.reshape(x.size(0), -1)

        # Fully connected layers
        x = f.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)

        # Clamp output to prevent numerical instability
        x = torch.clamp(x, min=-20.0, max=20.0)

        return x

    def save_model(self, path: str) -> None:
        """Save the model to the specified path."""
        torch.save(self.state_dict(), path)
        logger.info(f"Model saved to {path}")

    def load_model(self, path: str) -> None:
        """Load the model from the specified path."""
        self.load_state_dict(torch.load(path))
        logger.info(f"Model loaded from {path}")
