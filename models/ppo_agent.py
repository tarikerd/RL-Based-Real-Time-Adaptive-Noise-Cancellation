# ~/ancproject/models/ppo_agent.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List


#######################################################################
# PPOAgentEnhanced - Multi-Head Reinforcement Learning Agent
# ---------------------------------------------------------------------
# This agent implements a Proximal Policy Optimization (PPO) policy 
# capable of handling multiple action heads.
#
# Use Case:
#   - Frequency-Band Control: The agent can output separate actions for 
#     Low, Mid, and High frequency bands (num_heads=3).
#   - Global Control: The agent can output a single global action (num_heads=1).
# 
# Architecture:
#   - Shared Feature Extractor (Backbone): 2 Dense Layers (ReLU)
#   - Policy Heads (Actor): Parallel Linear layers for action logits.
#   - Value Head (Critic): Single Linear layer for state value estimation V(s).
#######################################################################

class PPOAgentEnhanced(nn.Module):
    """
    Enhanced PPO Agent with support for multiple independent policy heads.
    Designed for granular control over different frequency bands in ANC systems.
    
    Args:
        obs_dim (int): Dimension of the input observation vector.
        hidden_dim (int): Hidden layer size for the shared backbone.
        num_actions (int): Number of discrete actions per head (e.g., aggressiveness levels).
        num_heads (int): Number of independent decision heads (e.g., 3 for Low/Mid/High).
    """
    def __init__(self, obs_dim: int, hidden_dim: int = 128, 
                 num_actions: int = 7, num_heads: int = 3):
        super().__init__()
        self.obs_dim = obs_dim
        self.hidden_dim = hidden_dim
        self.num_actions = num_actions
        self.num_heads = num_heads

        # Shared feature extractor (The "Body" of the agent)
        # Learns a common representation for both Actor and Critic
        self.fc1 = nn.Linear(obs_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        
        # Multiple Policy Heads (The "Actors")
        # Each head independently predicts action logits for a specific frequency band
        self.policy_heads = nn.ModuleList([
            nn.Linear(hidden_dim, num_actions) for _ in range(num_heads)
        ])
        
        # Single Value Head (The "Critic")
        # Estimates the scalar value of the current state V(s)
        self.value_head = nn.Linear(hidden_dim, 1)

    def forward(self, obs: torch.Tensor):
        """
        Forward pass through the network.
        
        Args:
            obs: [ Batch, Obs_Dim ] Input observation tensor.
            
        Returns:
            logits_list: List of [Batch, Num_Actions] tensors. One for each head.
            value: [Batch, 1] Scalar value estimate.
        """
        # Shared backbone
        x = F.relu(self.fc1(obs))
        x = F.relu(self.fc2(x))
        
        # Compute logits for each head
        logits_list = [head(x) for head in self.policy_heads]
        
        # Compute state value
        value = self.value_head(x)
        
        return logits_list, value
    
    def get_action_probs(self, obs: torch.Tensor) -> List[torch.Tensor]:
        """
        Computes probability distributions over actions for each head.
        Useful for inference/visualization to see agent confidence.
        
        Returns:
            List of [Batch, Num_Actions] tensors containing Softmax probabilities.
        """
        logits_list, _ = self.forward(obs)
        return [F.softmax(logits, dim=-1) for logits in logits_list]
