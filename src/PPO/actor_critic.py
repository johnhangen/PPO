import os
import torch
import logging
import torch.nn as nn

logging = logging.getLogger(__name__)

class ActorCritic(nn.Module):

    def __init__(self, actor, critic):
        super().__init__()
        self.actor = actor
        self.critic = critic

    def forward(self, state):
        action_pred = self.actor(state)
        value_pred = self.critic(state)
        return action_pred, value_pred
    
    def save_model(self, path: str) -> None:
        """ Save the model parameters to the specified path """
        torch.save(self.actor.state_dict(), f"{path}_actor.pth")
        torch.save(self.critic.state_dict(), f"{path}_critic.pth")
        logging.info(f"Model saved at {path}_actor.pth and {path}_critic.pth")