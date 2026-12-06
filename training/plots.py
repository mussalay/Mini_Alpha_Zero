
import pandas as pd
import matplotlib.pyplot as plt

from config import RESULTS_DIR

metrics_dir = RESULTS_DIR / "metrics"
plots_dir = RESULTS_DIR / "plots"
plots_dir.mkdir(parents=True, exist_ok=True)

histories = {
    name: pd.read_csv(metrics_dir / f"{name}_100000_history.csv")
    for name in ["mlp", "resnet"]
}

metrics = {
    "loss": "Total Loss",
    "policy_loss": "Policy Loss",
    "value_loss": "Value Loss",
    "top1": "Top-1 Accuracy",
    "top5": "Top-5 Accuracy",
    "mae": "Mean Absolute Error",
    "mse": "Mean Squared Error"
}

for metric, title in metrics.items():
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    for ax, (name, df) in zip(axes, histories.items()):
        ax.plot(df["epoch"], df[f"train_{metric}"],
                marker="o", label="Train")

        ax.plot(df["epoch"], df[f"val_{metric}"],
                marker="o", label="Validation")

        ax.set_title(f"{name.upper()} — {title}")
        ax.set_xlabel("Epoch")
        ax.set_ylabel(title)
        ax.legend()
        ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(plots_dir / f"{metric}_100000.png", dpi=200)
    plt.close(fig)

# Model comparison
comparison = pd.read_csv(
    metrics_dir / "comparison_100000.csv"
)

for metric in ["top1", "top5", "mae", "mse"]:
    plt.figure(figsize=(7, 5))

    bars = plt.bar(
        comparison["model"],
        comparison[metric],
        color=["steelblue", "seagreen"]
    )

    plt.bar_label(bars, fmt="%.4f")
    plt.title(f"Test Set — {metrics[metric]}")
    plt.ylabel(metrics[metric])
    plt.tight_layout()

    plt.savefig(
        plots_dir / f"comparison_{metric}_100000.png",
        dpi=200
    )

    plt.close()

print("All plots saved:", plots_dir)
