
import torch
import torch.nn as nn

from config import (
    NUM_MOVES,
    RESNET_CHANNELS,
    RESIDUAL_BLOCKS
)


class ResidualBlock(nn.Module):

    def __init__(self, channels):

        super().__init__()

        self.conv1 = nn.Conv2d(
            channels,
            channels,
            kernel_size=3,
            padding=1,
            bias=False
        )

        self.bn1 = nn.BatchNorm2d(channels)

        self.conv2 = nn.Conv2d(
            channels,
            channels,
            kernel_size=3,
            padding=1,
            bias=False
        )

        self.bn2 = nn.BatchNorm2d(channels)

        self.relu = nn.ReLU()

    def forward(self, x):

        residual = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        out = out + residual

        return self.relu(out)


class ChessResNet(nn.Module):

    def __init__(
        self,
        channels=RESNET_CHANNELS,
        blocks=RESIDUAL_BLOCKS
    ):

        super().__init__()

        self.input_block = nn.Sequential(

            nn.Conv2d(
                18,
                channels,
                kernel_size=3,
                padding=1,
                bias=False
            ),

            nn.BatchNorm2d(channels),
            nn.ReLU()
        )

        self.residual_blocks = nn.Sequential(
            *[
                ResidualBlock(channels)
                for _ in range(blocks)
            ]
        )

        # Policy head
        self.policy_head = nn.Sequential(

            nn.Conv2d(
                channels,
                32,
                kernel_size=1,
                bias=False
            ),

            nn.BatchNorm2d(32),
            nn.ReLU(),

            nn.Flatten(),

            nn.Linear(
                32 * 8 * 8,
                NUM_MOVES
            )
        )

        # Value head
        self.value_head = nn.Sequential(

            nn.Conv2d(
                channels,
                8,
                kernel_size=1,
                bias=False
            ),

            nn.BatchNorm2d(8),
            nn.ReLU(),

            nn.Flatten(),

            nn.Linear(8 * 8 * 8, 128),
            nn.ReLU(),

            nn.Linear(128, 1),
            nn.Tanh()
        )

    def forward(self, x):

        x = self.input_block(x)

        x = self.residual_blocks(x)

        policy = self.policy_head(x)

        value = self.value_head(x)

        return policy, value.squeeze(-1)


if __name__ == "__main__":

    model = ChessResNet()

    x = torch.randn(128, 18, 8, 8)

    policy, value = model(x)

    parameters = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print(model)

    print("\nMODEL INFORMATION")
    print("Parameters:", f"{parameters:,}")
    print("Policy shape:", policy.shape)
    print("Value shape:", value.shape)

    print("\nResNet test passed!")

