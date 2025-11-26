"""
Neural network models for multi-agent DQN with communication.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple


class AgentDQN(nn.Module):
    """
    Deep Q-Network for agent with communication capability.
    """

    def __init__(self, input_dim: int = 10, hidden_dim: int = 64, num_actions: int = 5):
        super(AgentDQN, self).__init__()

        # Shared layers
        self.fc1 = nn.Linear(input_dim, hid
                             n_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)

        # Action head
        self.action_head = nn.Linear(hidden_dim, num_actions)

        # Communication head
        self.comm_head = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = F.relu(self.fc1(x))
        h = F.relu(self.fc2(h))

        action_values = self.action_head(h)
        comm_signal = torch.sigmoid(self.comm_head(h))

        return action_values, comm_signal



class DuelingDQN(nn.Module):
    """
    Dueling DQN architecture with communication output.
    """

    def __init__(self, input_dim: int = 10, hidden_dim: int = 64, num_actions: int = 5):
        super(DuelingDQN, self).__init__()

        # Shared feature layers
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)

        # Value stream
        self.value_fc = nn.Linear(hidden_dim, hidden_dim)
        self.value_out = nn.Linear(hidden_dim, 1)

        # Advantage stream
        self.adv_fc = nn.Linear(hidden_dim, hidden_dim)
        self.adv_out = nn.Linear(hidden_dim, num_actions)

        # Communication head
        self.comm_head = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = F.relu(self.fc1(x))
        h = F.relu(self.fc2(h))

        v = F.relu(self.value_fc(h))
        v = self.value_out(v)

        a = F.relu(self.adv_fc(h))
        a = self.adv_out(a)

        q_values = v + (a - a.mean(dim=1, keepdim=True))

        comm_signal = torch.sigmoid(self.comm_head(h))

        return q_values, comm_signal
