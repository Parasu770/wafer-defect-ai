from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    accuracy_score,
    f1_score
)

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.data.wafer_dataset import WaferDataset
from src.models.model_factory import build_model
from src.utils.log_experiment import log_experiment  # ✅ NEW


def evaluate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for batch in loader:
            images = batch["image"].to(device)
            labels = batch["label"].to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)

            preds = outputs.argmax(dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    loss = running_loss / len(loader.dataset)
    acc = accuracy_score(all_labels, all_preds)
    macro_f1 = f1_score(all_labels, all_preds, average="macro")

    return loss, acc, macro_f1, np.array(all_labels), np.array(all_preds)


def main():
    # ---------------------------
    # CONFIG (IMPORTANT)
    # ---------------------------
    experiment_name = "swinv2_tiny_focal_v1"
    model_name = "swinv2_tiny_window8_256"

    test_csv = "data/processed/test_metadata.csv"
    raw_pickle = "data/raw/LSWMD.pkl"
    checkpoint_path = f"outputs/experiments/{experiment_name}/best_model.pt"

    num_classes = 9
    image_size = 256
    batch_size = 16
    num_workers = 0

    class_names = [
        'Center', 'Donut', 'Edge-Loc', 'Edge-Ring',
        'Loc', 'Near-full', 'Random', 'Scratch', 'none'
    ]

    output_dir = Path("outputs/experiments") / experiment_name / "evaluation"
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    # ---------------------------
    # DATA
    # ---------------------------
    test_dataset = WaferDataset(
        split_csv=test_csv,
        raw_pickle_path=raw_pickle,
        image_size=image_size
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    # ---------------------------
    # MODEL
    # ---------------------------
    model = build_model(
        model_name=model_name,
        num_classes=num_classes,
        pretrained=False
    )

    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()

    # ---------------------------
    # EVALUATION
    # ---------------------------
    test_loss, test_acc, test_macro_f1, y_true, y_pred = evaluate(
        model, test_loader, criterion, device
    )

    print(f"\nTest Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_acc:.4f}")
    print(f"Test Macro-F1: {test_macro_f1:.4f}")

    # ---------------------------
    # REPORT
    # ---------------------------
    report = classification_report(y_true, y_pred, target_names=class_names, digits=4)

    print("\nClassification Report:\n")
    print(report)

    with open(output_dir / "test_classification_report.txt", "w", encoding="utf-8") as f:
        f.write(f"Test Loss: {test_loss:.4f}\n")
        f.write(f"Test Accuracy: {test_acc:.4f}\n")
        f.write(f"Test Macro-F1: {test_macro_f1:.4f}\n\n")
        f.write(report)

    # ---------------------------
    # CONFUSION MATRIX
    # ---------------------------
    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)

    fig, ax = plt.subplots(figsize=(10, 8))
    disp.plot(ax=ax, xticks_rotation=45, cmap="Blues", colorbar=False)
    plt.title("Test Confusion Matrix")
    plt.tight_layout()
    plt.savefig(output_dir / "test_confusion_matrix.png", dpi=300)
    plt.close()

    # Normalized confusion matrix
    cm_norm = confusion_matrix(y_true, y_pred, normalize="true")
    disp_norm = ConfusionMatrixDisplay(confusion_matrix=cm_norm, display_labels=class_names)

    fig, ax = plt.subplots(figsize=(10, 8))
    disp_norm.plot(ax=ax, xticks_rotation=45, cmap="Blues", colorbar=False)
    plt.title("Normalized Test Confusion Matrix")
    plt.tight_layout()
    plt.savefig(output_dir / "test_confusion_matrix_normalized.png", dpi=300)
    plt.close()

    # ---------------------------
    # EXPERIMENT LOGGING ✅ NEW
    # ---------------------------
    log_experiment({
        "experiment_name": experiment_name,
        "model": model_name,
        "loss": "focal",
        "augmentation": True,
        "test_accuracy": test_acc,
        "test_macro_f1": test_macro_f1
    })

    print("\nSaved:")
    print(output_dir / "test_classification_report.txt")
    print(output_dir / "test_confusion_matrix.png")
    print(output_dir / "test_confusion_matrix_normalized.png")


if __name__ == "__main__":
    main()