from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt


def load_history(experiment_dir):
    history_path = experiment_dir / "training_history.csv"
    if history_path.exists():
        return pd.read_csv(history_path)
    return None


def main():
    base_dir = Path("outputs/experiments")
    analysis_dir = Path("outputs/analysis")
    analysis_dir.mkdir(parents=True, exist_ok=True)

    summary_rows = [
        {
            "experiment_name": "convnext_tiny_baseline_v1",
            "model_name": "convnext_tiny",
            "loss_name": "weighted_crossentropy",
            "augmentation": False,
            "val_accuracy": 0.9607,
            "val_macro_f1": 0.8374,
            "test_accuracy": 0.9606,
            "test_macro_f1": 0.8412,
        },
        {
            "experiment_name": "convnext_tiny_focal_v1",
            "model_name": "convnext_tiny",
            "loss_name": "focal_loss",
            "augmentation": True,
            "val_accuracy": 0.9778,
            "val_macro_f1": 0.8870,
            "test_accuracy": 0.9774,
            "test_macro_f1": 0.8825,
        },
        {
            "experiment_name": "swinv2_tiny_focal_v1",
            "model_name": "swinv2_tiny_window8_256",
            "loss_name": "focal_loss",
            "augmentation": True,
            "val_accuracy": 0.9778,
            "val_macro_f1": 0.8718,
            "test_accuracy": 0.9770,
            "test_macro_f1": 0.8774,
        },
    ]

    summary_df = pd.DataFrame(summary_rows)
    summary_df["rank"] = summary_df["test_macro_f1"].rank(ascending=False, method="dense").astype(int)
    summary_df = summary_df.sort_values("test_macro_f1", ascending=False).reset_index(drop=True)

    summary_csv_path = analysis_dir / "experiment_summary.csv"
    summary_df.to_csv(summary_csv_path, index=False)

    # 1) Test Macro-F1 comparison
    plt.figure(figsize=(9, 5))
    plt.bar(summary_df["experiment_name"], summary_df["test_macro_f1"])
    plt.title("Test Macro-F1 Comparison")
    plt.xlabel("Experiment")
    plt.ylabel("Test Macro-F1")
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    plt.savefig(analysis_dir / "test_macro_f1_comparison.png", dpi=300)
    plt.close()

    # 2) Test Accuracy comparison
    plt.figure(figsize=(9, 5))
    plt.bar(summary_df["experiment_name"], summary_df["test_accuracy"])
    plt.title("Test Accuracy Comparison")
    plt.xlabel("Experiment")
    plt.ylabel("Test Accuracy")
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    plt.savefig(analysis_dir / "test_accuracy_comparison.png", dpi=300)
    plt.close()

    # 3) Validation Macro-F1 comparison
    plt.figure(figsize=(9, 5))
    plt.bar(summary_df["experiment_name"], summary_df["val_macro_f1"])
    plt.title("Validation Macro-F1 Comparison")
    plt.xlabel("Experiment")
    plt.ylabel("Validation Macro-F1")
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    plt.savefig(analysis_dir / "val_macro_f1_comparison.png", dpi=300)
    plt.close()

    # 4) Training curves per experiment
    for exp_name in summary_df["experiment_name"]:
        exp_dir = base_dir / exp_name
        history_df = load_history(exp_dir)

        if history_df is None:
            print(f"Skipping training curve for {exp_name}: no training_history.csv found")
            continue

        # Loss curves
        plt.figure(figsize=(8, 5))
        plt.plot(history_df["epoch"], history_df["train_loss"], marker="o", label="Train Loss")
        plt.plot(history_df["epoch"], history_df["val_loss"], marker="o", label="Val Loss")
        plt.title(f"Loss Curve - {exp_name}")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(analysis_dir / f"{exp_name}_loss_curve.png", dpi=300)
        plt.close()

        # Macro-F1 curves
        plt.figure(figsize=(8, 5))
        plt.plot(history_df["epoch"], history_df["train_f1"], marker="o", label="Train Macro-F1")
        plt.plot(history_df["epoch"], history_df["val_f1"], marker="o", label="Val Macro-F1")
        plt.title(f"Macro-F1 Curve - {exp_name}")
        plt.xlabel("Epoch")
        plt.ylabel("Macro-F1")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(analysis_dir / f"{exp_name}_f1_curve.png", dpi=300)
        plt.close()

        # Accuracy curves
        plt.figure(figsize=(8, 5))
        plt.plot(history_df["epoch"], history_df["train_acc"], marker="o", label="Train Accuracy")
        plt.plot(history_df["epoch"], history_df["val_acc"], marker="o", label="Val Accuracy")
        plt.title(f"Accuracy Curve - {exp_name}")
        plt.xlabel("Epoch")
        plt.ylabel("Accuracy")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(analysis_dir / f"{exp_name}_accuracy_curve.png", dpi=300)
        plt.close()

    # 5) Write text summary
    best_row = summary_df.iloc[0]
    summary_txt = analysis_dir / "analysis_summary.txt"
    with open(summary_txt, "w", encoding="utf-8") as f:
        f.write("Experiment Comparison Summary\n")
        f.write("=============================\n\n")
        f.write(summary_df.to_string(index=False))
        f.write("\n\n")
        f.write(
            f"Best model: {best_row['experiment_name']}\n"
            f"Model name: {best_row['model_name']}\n"
            f"Test Accuracy: {best_row['test_accuracy']:.4f}\n"
            f"Test Macro-F1: {best_row['test_macro_f1']:.4f}\n"
        )

    print("Saved:", summary_csv_path)
    print("Saved:", analysis_dir / "test_macro_f1_comparison.png")
    print("Saved:", analysis_dir / "test_accuracy_comparison.png")
    print("Saved:", analysis_dir / "val_macro_f1_comparison.png")
    print("Saved:", summary_txt)
    print("\nBest model:")
    print(best_row.to_dict())


if __name__ == "__main__":
    main()