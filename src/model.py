"""Probe architectures used by the training and evaluation scripts."""

import torch.nn as nn


class LinearProbe(nn.Module):
    """A single linear binary-classification head."""

    def __init__(self, in_dim):
        super().__init__()
        self.fc = nn.Linear(in_dim, 1)

    def forward(self, x):
        return self.fc(x).squeeze(-1)


class MLPProbe(nn.Module):
    """A two-layer binary-classification head."""

    def __init__(self, in_dim, hidden_dim=256, dropout=0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)
