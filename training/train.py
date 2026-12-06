
import argparse
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from tqdm import tqdm

from config import (
    DEVICE,
    BATCH_SIZE,
    EPOCHS,
    LEARNING_RATE,
    PATIENCE,
    RANDOM_SEED,
    CHECKPOINT_DIR,
    RESULTS_DIR,
    RESNET_CHANNELS,
    RESIDUAL_BLOCKS,
    NUM_MOVES,
    PROCESSED_DIR
)

from models.mlp import ChessMLP
from models.resnet import ChessResNet

from training.dataset import create_dataloaders
from training.metrics import ChessMetrics


def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def create_model(name):

    if name == "mlp":
        return ChessMLP()

    if name == "resnet":
        return ChessResNet()

    raise ValueError(f"Unknown model: {name}")


def run_epoch(
    model,
    loader,
    optimizer,
    device,
    training=True
):

    model.train(training)

    metrics = ChessMetrics()

    policy_loss_fn = nn.CrossEntropyLoss()
    value_loss_fn = nn.MSELoss()

    description = "Training" if training else "Validation"

    progress = tqdm(
        loader,
        desc=description,
        leave=False
    )

    with torch.set_grad_enabled(training):

        for X, y_policy, y_value in progress:

            X = X.to(device)
            y_policy = y_policy.to(device)
            y_value = y_value.to(device)

            if training:
                optimizer.zero_grad(set_to_none=True)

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

            if training:

                loss.backward()

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=5.0
                )

                optimizer.step()

            metrics.update(
                policy,
                value,
                y_policy,
                y_value,
                loss,
                policy_loss,
                value_loss
            )

            progress.set_postfix(
                loss=f"{loss.item():.4f}"
            )

    return metrics.compute()


def train_model(model_name, epochs, batch_size):

    set_seed(RANDOM_SEED)

    device = torch.device(DEVICE)

    CHECKPOINT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    metrics_dir = RESULTS_DIR / "metrics"

    metrics_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    train_loader, val_loader, _ = (
        create_dataloaders(batch_size)
    )

    model = create_model(model_name).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=1e-4
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=2
    )

    best_val_loss = float("inf")

    patience_counter = 0

    history = []

    dataset_size = (
        len(train_loader.dataset)
        + len(val_loader.dataset)
        + len(np.load(
            PROCESSED_DIR / "y_policy_test.npy",
            mmap_mode="r"
        ))
    )

    run_name = f"{model_name}_{dataset_size}"

    checkpoint_path = (
        CHECKPOINT_DIR / f"{run_name}_best.pt"
    )

    history_path = (
        metrics_dir / f"{run_name}_history.csv"
    )

    print("=" * 60)
    print(f"TRAINING: {model_name.upper()}")
    print("=" * 60)

    print("Device:", device)
    print("CPU threads:", torch.get_num_threads())
    print("Dataset:", dataset_size)
    print("Epochs:", epochs)
    print("Batch size:", batch_size)

    parameters = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print("Parameters:", f"{parameters:,}")

    training_start = time.perf_counter()

    for epoch in range(1, epochs + 1):

        epoch_start = time.perf_counter()

        current_lr = optimizer.param_groups[0]["lr"]

        train_metrics = run_epoch(
            model,
            train_loader,
            optimizer,
            device,
            training=True
        )

        val_metrics = run_epoch(
            model,
            val_loader,
            optimizer,
            device,
            training=False
        )

        scheduler.step(val_metrics["loss"])

        epoch_time = (
            time.perf_counter() - epoch_start
        )

        row = {
            "epoch": epoch,
            "learning_rate": current_lr,
            "epoch_time": epoch_time
        }

        for key, value in train_metrics.items():
            row[f"train_{key}"] = value

        for key, value in val_metrics.items():
            row[f"val_{key}"] = value

        history.append(row)

        pd.DataFrame(history).to_csv(
            history_path,
            index=False
        )

        print(f"\nEpoch {epoch}/{epochs}")

        print(
            f"Train Loss: "
            f"{train_metrics['loss']:.4f} | "
            f"Val Loss: "
            f"{val_metrics['loss']:.4f}"
        )

        print(
            f"Train Top-1: "
            f"{train_metrics['top1'] * 100:.2f}% | "
            f"Val Top-1: "
            f"{val_metrics['top1'] * 100:.2f}%"
        )

        print(
            f"Val Top-5: "
            f"{val_metrics['top5'] * 100:.2f}%"
        )

        print(
            f"Val MAE: "
            f"{val_metrics['mae']:.4f} | "
            f"Val MSE: "
            f"{val_metrics['mse']:.4f}"
        )

        print(f"LR: {current_lr:.6f}")
        print(f"Time: {epoch_time:.2f} sec")

        if val_metrics["loss"] < best_val_loss:

            best_val_loss = val_metrics["loss"]

            patience_counter = 0

            torch.save(
                {
                    "model_name": model_name,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict":
                        optimizer.state_dict(),
                    "scheduler_state_dict":
                        scheduler.state_dict(),
                    "epoch": epoch,
                    "val_metrics": val_metrics,
                    "dataset_size": dataset_size,
                    "num_moves": NUM_MOVES,
                    "resnet_channels": RESNET_CHANNELS,
                    "residual_blocks": RESIDUAL_BLOCKS
                },
                checkpoint_path
            )

            print("Best model saved!")

        else:

            patience_counter += 1

            print(
                f"Early stopping: "
                f"{patience_counter}/{PATIENCE}"
            )

            if patience_counter >= PATIENCE:

                print("Early stopping triggered.")

                break

    total_time = (
        time.perf_counter() - training_start
    )

    print("\n" + "=" * 60)
    print("TRAINING COMPLETED")
    print("=" * 60)

    print(f"Best validation loss: {best_val_loss:.4f}")
    print(f"Total time: {total_time / 60:.2f} min")

    print("Checkpoint:", checkpoint_path)
    print("History:", history_path)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        choices=["mlp", "resnet"],
        required=True
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=EPOCHS
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=BATCH_SIZE
    )

    args = parser.parse_args()

    train_model(
        args.model,
        args.epochs,
        args.batch_size
    )
