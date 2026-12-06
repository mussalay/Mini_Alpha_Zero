import argparse
import json
import random
import shutil
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from tqdm import tqdm

from config import (DEVICE, BATCH_SIZE, EPOCHS, LEARNING_RATE, PATIENCE,
                    RANDOM_SEED, CHECKPOINT_DIR, RESULTS_DIR, RESNET_CHANNELS,
                    RESIDUAL_BLOCKS, NUM_MOVES, DATASET_SIZE)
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


def run_epoch(model, loader, optimizer, device, training=True):
    if training:
        model.train()
    else:
        model.eval()
    metrics = ChessMetrics()
    policy_loss_fn = nn.CrossEntropyLoss()
    value_loss_fn = nn.MSELoss()
    progress = tqdm(loader, desc="Training" if training else "Validation", leave=False)

    # При валидации градиенты не вычисляются.
    with torch.enable_grad() if training else torch.no_grad():
        for X, y_policy, y_value in progress:
            X = X.to(device)
            y_policy = y_policy.to(device)
            y_value = y_value.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)

            policy, value = model(X)
            policy_loss = policy_loss_fn(policy, y_policy)
            value_loss = value_loss_fn(value, y_value)
            loss = policy_loss + value_loss

            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                optimizer.step()

            metrics.update(policy, value, y_policy, y_value,
                           loss, policy_loss, value_loss)
            progress.set_postfix(loss=f"{loss.item():.4f}")
    return metrics.compute()


def train_model(model_name, epochs, batch_size):
    set_seed(RANDOM_SEED)
    device = torch.device(DEVICE)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    metrics_dir = RESULTS_DIR / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    train_loader, val_loader, test_loader = create_dataloaders(batch_size)
    dataset_size = sum(len(loader.dataset)
                       for loader in (train_loader, val_loader, test_loader))
    if dataset_size != DATASET_SIZE:
        raise ValueError(f"Expected {DATASET_SIZE:,} positions, found {dataset_size:,}")
    model = create_model(model_name).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2)
    best_val_loss = float("inf")
    patience_counter = 0
    history = []
    run_name = f"{model_name}_{dataset_size}"
    checkpoint_path = CHECKPOINT_DIR / f"{run_name}_best.pt"
    history_path = metrics_dir / f"{run_name}_history.csv"

    print(f"TRAINING: {model_name.upper()}")
    print(f"Device: {device}; CPU threads: {torch.get_num_threads()}")
    print(f"Dataset: {dataset_size}; epochs: {epochs}; batch size: {batch_size}")
    print("Parameters:", sum(p.numel() for p in model.parameters() if p.requires_grad))
    # Старый эксперимент сохраняем до обучения; GUI пока использует прежние веса.
    legacy_path = CHECKPOINT_DIR / f"{model_name}_100000_best.pt"
    archive_path = CHECKPOINT_DIR / "archive_100000" / legacy_path.name
    if dataset_size != 100_000 and legacy_path.exists() and not archive_path.exists():
        archive_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(legacy_path, archive_path)
    training_start = time.perf_counter()

    for epoch in range(epochs):
        epoch_start = time.perf_counter()
        current_lr = optimizer.param_groups[0]["lr"]
        train_metrics = run_epoch(model, train_loader, optimizer, device, training=True)
        val_metrics = run_epoch(model, val_loader, optimizer, device, training=False)
        scheduler.step(val_metrics["loss"])
        row = {"epoch": epoch + 1, "learning_rate": current_lr,
               "epoch_time": time.perf_counter() - epoch_start}
        for key, value in train_metrics.items():
            row[f"train_{key}"] = value
        for key, value in val_metrics.items():
            row[f"val_{key}"] = value
        history.append(row)
        pd.DataFrame(history).to_csv(history_path, index=False)
        print(f"Epoch {epoch + 1}/{epochs}: train loss={train_metrics['loss']:.4f}, "
              f"val loss={val_metrics['loss']:.4f}, "
              f"val top1={val_metrics['top1']:.4f}, val top5={val_metrics['top5']:.4f}, "
              f"val MAE={val_metrics['mae']:.4f}, val MSE={val_metrics['mse']:.4f}, "
              f"LR={current_lr:.6f}, time={row['epoch_time']:.2f} sec", flush=True)

        # Сохраняем веса только при улучшении validation loss.
        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            patience_counter = 0
            torch.save({
                "model_name": model_name,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "epoch": epoch + 1,
                "val_metrics": val_metrics,
                "dataset_size": dataset_size,
                "num_moves": NUM_MOVES,
                "resnet_channels": RESNET_CHANNELS,
                "residual_blocks": RESIDUAL_BLOCKS,
            }, checkpoint_path)
            print("Best model saved!", flush=True)
        else:
            patience_counter += 1
            print(f"Early stopping: {patience_counter}/{PATIENCE}", flush=True)
            if patience_counter >= PATIENCE:
                break

    summary = {"model": model_name, "dataset_size": dataset_size,
               "epochs": len(history), "seconds": time.perf_counter() - training_start,
               "best_val_loss": best_val_loss, "cpu_threads": torch.get_num_threads(),
               "checkpoint": str(checkpoint_path)}
    with (metrics_dir / f"{run_name}_summary.json").open("w") as file:
        json.dump(summary, file, indent=4)
    # Существующий GUI загружает модели через прежние имена файлов.
    if dataset_size != 100_000:
        temp_path = legacy_path.with_suffix(".tmp")
        shutil.copy2(checkpoint_path, temp_path)
        temp_path.replace(legacy_path)
    print(summary, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["mlp", "resnet"], required=True)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    args = parser.parse_args()
    train_model(args.model, args.epochs, args.batch_size)
