
import time

import torch
import torch.nn as nn

from models.mlp import ChessMLP
from models.resnet import ChessResNet
from training.dataset import create_dataloaders


def benchmark(name, model, loader):

    model.train()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.001
    )

    policy_loss_fn = nn.CrossEntropyLoss()
    value_loss_fn = nn.MSELoss()

    warmup_batches = 5
    measured_batches = 50

    total_positions = 0
    elapsed = 0

    for i, (X, y_policy, y_value) in enumerate(loader):

        if i >= warmup_batches + measured_batches:
            break

        start = time.perf_counter()

        optimizer.zero_grad()

        policy, value = model(X)

        policy_loss = policy_loss_fn(
            policy,
            y_policy
        )

        value_loss = value_loss_fn(
            value,
            y_value
        )

        loss = policy_loss + value_loss

        loss.backward()
        optimizer.step()

        duration = time.perf_counter() - start

        if i >= warmup_batches:

            elapsed += duration
            total_positions += X.size(0)

    speed = total_positions / elapsed

    epoch_seconds = len(loader.dataset) / speed

    print(f"\n{name}")
    print(f"Positions/sec: {speed:.2f}")
    print(f"One epoch: {epoch_seconds / 60:.2f} min")
    print(f"20 epochs: {epoch_seconds * 20 / 3600:.2f} hours")


if __name__ == "__main__":

    torch.manual_seed(42)

    print("PyTorch:", torch.__version__)
    print("CPU threads:", torch.get_num_threads())

    train_loader, _, _ = create_dataloaders()

    benchmark(
        "MLP",
        ChessMLP(),
        train_loader
    )

    benchmark(
        "ResNet",
        ChessResNet(),
        train_loader
    )
