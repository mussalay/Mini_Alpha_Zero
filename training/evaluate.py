
import torch
import pandas as pd

from config import CHECKPOINT_DIR, RESULTS_DIR, DEVICE
from training.train import create_model, run_epoch
from training.dataset import create_dataloaders


def evaluate():
    _, _, test_loader = create_dataloaders()
    results = []

    for name in ["mlp", "resnet"]:
        checkpoint = torch.load(
            CHECKPOINT_DIR / f"{name}_100000_best.pt",
            map_location=DEVICE
        )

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
        RESULTS_DIR / "metrics" / "comparison_100000.csv",
        index=False
    )


if __name__ == "__main__":
    evaluate()
