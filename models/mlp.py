import torch.nn as nn

from config import NUM_MOVES


class ChessMLP(nn.Module):
    def __init__(self):
        super().__init__()
        # Три полносвязных слоя выделяют общие признаки позиции.
        self.backbone = nn.Sequential(
            nn.Flatten(),
            nn.Linear(18 * 8 * 8, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, 128),
            nn.ReLU(),
        )
        self.policy_head = nn.Linear(128, NUM_MOVES)
        self.value_head = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Tanh(),
        )

    def forward(self, x):
        features = self.backbone(x)
        policy = self.policy_head(features)
        value = self.value_head(features)
        return policy, value.squeeze(-1)
