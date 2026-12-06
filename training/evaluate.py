
import torch
import pandas as pd

from config import CHECKPOINT_DIR, RESULTS_DIR, DEVICE, DATASET_SIZE
from training.train import create_model, run_epoch
from training.dataset import create_dataloaders


def evaluate():
    train_loader, val_loader, test_loader = create_dataloaders()
    dataset_size = sum(len(loader.dataset)
                       for loader in (train_loader, val_loader, test_loader))
    if dataset_size != DATASET_SIZE:
        raise ValueError(f"Expected {DATASET_SIZE:,} positions, found {dataset_size:,}")
    results = []

    for name in ["mlp", "resnet"]:
        checkpoint = torch.load(
            CHECKPOINT_DIR / f"{name}_{DATASET_SIZE}_best.pt",
            map_location=DEVICE
        )
        if checkpoint["dataset_size"] != dataset_size:
            raise ValueError("Checkpoint and dataset sizes differ")

        model = create_model(name).to(DEVICE)
        model.load_state_dict(checkpoint["model_state_dict"])

        metrics = run_epoch(
            model, test_loader, None, DEVICE, training=False
        )

        results.append({
            "model": name.upper(),
            "best_epoch": checkpoint["epoch"],
            "parameters": sum(p.numel() for p in model.parameters()),
            **metrics
        })

    df = pd.DataFrame(results)

    print("\nMODEL COMPARISON")
    print(df.to_string(index=False))

    df.to_csv(
        RESULTS_DIR / "metrics" / f"comparison_{DATASET_SIZE}.csv",
        index=False
    )


if __name__ == "__main__":
    evaluate()
