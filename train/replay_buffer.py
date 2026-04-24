"""
Experience replay buffer for DQN training.
"""

import random
from collections import deque
import torch


class ReplayBuffer:
    def __init__(self, capacity: int = 10000):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        """
        Store a transition.
        state, next_state: (10,) float tensors (CPU)
        action: int
        reward: float
        done: bool
        """
        self.buffer.append((state, action, float(reward), next_state, float(done)))

    def sample(self, batch_size: int) -> dict:
        """Sample a random mini-batch and return tensors."""
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)

        return {
            'states':      torch.stack(states),
            'actions':     torch.tensor(actions, dtype=torch.long),
            'rewards':     torch.tensor(rewards, dtype=torch.float32),
            'next_states': torch.stack(next_states),
            'dones':       torch.tensor(dones, dtype=torch.float32),
        }

    def __len__(self):
        return len(self.buffer)
