#!/usr/bin/env python3
from src.config.config import Config
from src.environment.observation import Observation

import torch
import logging
import torch.nn as nn
import torch.nn.functional as f



logger = logging.getLogger(__name__)

class Network(nn.Module):
    
    def __init__(self, in_features, hidden_dimensions, out_features, dropout):
        super().__init__()
        self.layer1 = nn.Linear(in_features, hidden_dimensions)
        self.layer2 = nn.Linear(hidden_dimensions, hidden_dimensions)
        self.layer3 = nn.Linear(hidden_dimensions, out_features)
        self.dropout = nn.Dropout(dropout)


    def forward(self, x):
        x = self.layer1(x)
        x = f.relu(x)
        x = self.dropout(x)
        x = self.layer2(x)
        x = f.relu(x)
        x = self.dropout(x)
        x = self.layer3(x)
        return x
    
    def save_model(self, path: str) -> None:
        """ Save the model to the specified path """
        torch.save(self.state_dict(), path)
        logger.info(f"Model saved to {path}")

    def load_model(self, path: str) -> None:
        """ Load the model from the specified path """
        self.load_state_dict(torch.load(path))
        logger.info(f"Model loaded from {path}")