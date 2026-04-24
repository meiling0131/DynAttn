"""
RL Agent for adaptive attention routing.

AttentionRouter: lightweight 2-layer MLP Q-network (~5K params).
DQNAgent:        epsilon-greedy exploration, target network, action selection.
"""

import copy
import random
import torch
import torch.nn as nn
import torch.optim as optim


class AttentionRouter(nn.Module):
    """
    Q-network: maps 10-dim state → Q-values for [linear, flash].
    Architecture: Linear → ReLU → LayerNorm → Linear → ReLU → LayerNorm → Linear
    """

    def __init__(self, state_dim: int = 10, hidden_dim: int = 64, num_actions: int = 2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, num_actions),
        )

    def forward(self, state: torch.FloatTensor) -> torch.FloatTensor:
        return self.net(state)


class DQNAgent:
    """
    DQN with epsilon-greedy exploration and a target network.

    Action space: {0: linear attention, 1: flash attention}
    """

    def __init__(
        self,
        state_dim: int = 10,
        hidden_dim: int = 64,
        num_actions: int = 2,
        lr: float = 1e-4,
        gamma: float = 0.99,
        epsilon_start: float = 1.0,
        epsilon_min: float = 0.05,
        epsilon_decay: float = 0.995,
        device: str = "cpu",
    ):
        self.num_actions = num_actions
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.device = device

        self.q_network = AttentionRouter(state_dim, hidden_dim, num_actions).to(device)
        self.target_network = copy.deepcopy(self.q_network).to(device)
        self.target_network.eval()

        self.optimizer = optim.Adam(self.q_network.parameters(), lr=lr)
        self.loss_fn = nn.SmoothL1Loss()  # Huber loss for stability

    # ------------------------------------------------------------------
    # Action selection
    # ------------------------------------------------------------------

    def select_action(self, state: torch.FloatTensor, greedy: bool = False) -> int:
        """
        Epsilon-greedy action selection.

        Args:
            state:  (10,) state tensor (CPU)
            greedy: if True, always pick argmax (for evaluation)
        """
        if not greedy and random.random() < self.epsilon:
            return random.randint(0, self.num_actions - 1)

        with torch.no_grad():
            state_t = state.unsqueeze(0).to(self.device)
            q_values = self.q_network(state_t)
            return q_values.argmax(dim=1).item()

    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    # ------------------------------------------------------------------
    # Training step
    # ------------------------------------------------------------------

    def update(self, batch: dict) -> float:
        """
        One gradient step on a sampled mini-batch.

        Args:
            batch: dict with keys states, actions, rewards, next_states, dones
                   each is a (B, ...) tensor on self.device

        Returns:
            loss value (float)
        """
        states = batch['states'].to(self.device)
        actions = batch['actions'].to(self.device)
        rewards = batch['rewards'].to(self.device)
        next_states = batch['next_states'].to(self.device)
        dones = batch['dones'].to(self.device)

        # Q(s, a) for taken actions
        q_values = self.q_network(states)
        q_taken = q_values.gather(1, actions.unsqueeze(1)).squeeze(1)

        # Target: r + gamma * max_a' Q_target(s', a')
        with torch.no_grad():
            next_q = self.target_network(next_states).max(dim=1).values
            target = rewards + self.gamma * next_q * (1.0 - dones)

        loss = self.loss_fn(q_taken, target)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q_network.parameters(), max_norm=1.0)
        self.optimizer.step()

        return loss.item()

    def update_target(self):
        """Hard copy Q-network weights → target network."""
        self.target_network.load_state_dict(self.q_network.state_dict())

    # ------------------------------------------------------------------
    # Checkpoint I/O
    # ------------------------------------------------------------------

    def save(self, path: str, episode: int, training_stats: dict, config: dict):
        torch.save({
            'episode': episode,
            'q_network': self.q_network.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'epsilon': self.epsilon,
            'training_stats': training_stats,
            'config': config,
        }, path)

    def load(self, path: str):
        ckpt = torch.load(path, map_location=self.device)
        self.q_network.load_state_dict(ckpt['q_network'])
        self.target_network.load_state_dict(ckpt['q_network'])
        self.optimizer.load_state_dict(ckpt['optimizer'])
        self.epsilon = ckpt.get('epsilon', self.epsilon_min)
        return ckpt
