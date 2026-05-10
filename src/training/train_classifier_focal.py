from pathlib import Path
import time
import copy
import json
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, classification_report

import torch
from torch.utils.data import DataLoader

from src.data.wafer_dataset import WaferDataset
from src.models.model_factory import build_model
from src.training.losses import FocalLoss


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    all_preds = []
    all_labels = []

    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)

        preds = outputs.argmax(dim=1)
        all_preds.extend(preds.detach().cpu().numpy())
        all_labels.extend(labels.detach().cpu().numpy())

    epoch_loss = running_loss / len(loader.dataset)
    epoch_acc = accuracy_score(all_labels, all_preds)
    epoch_f1 = f1_score(all_labels, all_preds, average="macro")

    return epoch_loss, epoch_acc, epoch_f1


@torch.no_grad()
def validate_one_epoch(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    all_preds = []
    all_labels = []

    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)

        outputs = model(images)
        loss = criterion(outputs, labels)

        running_loss += loss.item() * images.size(0)

        preds = outputs.argmax(dim=1)
        all_preds.extend(preds.detach().cpu().numpy())
        all_labels.extend(labels.detach().cpu().numpy())

    epoch_loss = running_loss / len(loader.dataset)
    epoch_acc = accuracy_score(all_labels, all_preds)
    epoch_f1 = f1_score(all_labels, all_preds, average="macro")

    return epoch_loss, epoch_acc, epoch_f1, all_labels, all_preds


def save_experiment_config(output_dir: Path, config: dict):
    with open(output_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=4)


def append_experiment_summary(summary_row: dict):
    summary_path = Path("outputs/experiment_log.csv")
    summary_path.parent.mkdir(parents=True, exist_ok=True)

    if summary_path.exists():
        df = pd.read_csv(summary_path)
        df = pd.concat([df, pd.DataFrame([summary_row])], ignore_index=True)
    else:
        df = pd.DataFrame([summary_row])

    df.to_csv(summary_path, index=False)
    print("\nUpdated experiment log:", summary_path)


def main():
    train_csv = "data/processed/train_metadata.csv"
    val_csv = "data/processed/val_metadata.csv"
    raw_pickle = "data/raw/LSWMD.pkl"

    model_name = "convnext_tiny"
    num_classes = 9
    image_size = 224
    batch_size = 16
    num_workers = 0
    epochs = 5
    lr = 5e-5
    weight_decay = 1e-4
    focal_gamma = 2.0
    pretrained = True
    train_augmentation = True

    experiment_name = "convnext_tiny_focal_v1"

    output_dir = Path("outputs/experiments") / experiment_name
    output_dir.mkdir(parents=True, exist_ok=True)

    config = {
        "experiment_name": experiment_name,
        "model_name": model_name,
        "num_classes": num_classes,
        "image_size": image_size,
        "batch_size": batch_size,
        "num_workers": num_workers,
        "epochs": epochs,
        "lr": lr,
        "weight_decay": weight_decay,
        "loss_name": "focal_loss",
        "focal_gamma": focal_gamma,
        "pretrained": pretrained,
        "train_augmentation": train_augmentation,
        "train_csv": train_csv,
        "val_csv": val_csv,
        "raw_pickle": raw_pickle,
    }
    save_experiment_config(output_dir, config)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)
    print("Experiment:", experiment_name)

    train_dataset = WaferDataset(
        split_csv=train_csv,
        raw_pickle_path=raw_pickle,
        image_size=image_size,
        augment=train_augmentation,
    )

    val_dataset = WaferDataset(
        split_csv=val_csv,
        raw_pickle_path=raw_pickle,
        image_size=image_size,
        augment=False,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    print("Train samples:", len(train_dataset))
    print("Val samples:", len(val_dataset))

    model = build_model(
        model_name=model_name,
        num_classes=num_classes,
        pretrained=pretrained,
    ).to(device)

    criterion = FocalLoss(gamma=focal_gamma)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_f1 = -1.0
    best_epoch = -1
    best_model_wts = copy.deepcopy(model.state_dict())
    history = []

    for epoch in range(epochs):
        start_time = time.time()

        train_loss, train_acc, train_f1 = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )

        val_loss, val_acc, val_f1, val_labels, val_preds = validate_one_epoch(
            model, val_loader, criterion, device
        )

        elapsed = time.time() - start_time

        print(f"\nEpoch [{epoch + 1}/{epochs}]")
        print(
            f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | "
            f"Train Macro-F1: {train_f1:.4f}"
        )
        print(
            f"Val   Loss: {val_loss:.4f} | Val   Acc: {val_acc:.4f} | "
            f"Val   Macro-F1: {val_f1:.4f}"
        )
        print(f"Time: {elapsed:.2f} sec")

        history.append(
            {
                "epoch": epoch + 1,
                "train_loss": train_loss,
                "train_acc": train_acc,
                "train_f1": train_f1,
                "val_loss": val_loss,
                "val_acc": val_acc,
                "val_f1": val_f1,
                "time_sec": elapsed,
            }
        )

        torch.save(model.state_dict(), output_dir / "latest_model.pt")

        if val_f1 > best_f1:
            best_f1 = val_f1
            best_epoch = epoch + 1
            best_model_wts = copy.deepcopy(model.state_dict())
            torch.save(model.state_dict(), output_dir / "best_model.pt")
            print("Saved best model.")

    history_df = pd.DataFrame(history)
    history_df.to_csv(output_dir / "training_history.csv", index=False)

    model.load_state_dict(best_model_wts)

    _, best_val_acc, _, val_labels, val_preds = validate_one_epoch(
        model, val_loader, criterion, device
    )

    report_text = classification_report(val_labels, val_preds, digits=4)

    print("\nBest Epoch:", best_epoch)
    print("Best Validation Accuracy:", f"{best_val_acc:.4f}")
    print("Best Validation Macro-F1:", f"{best_f1:.4f}")
    print("\nClassification Report:")
    print(report_text)

    with open(output_dir / "classification_report.txt", "w", encoding="utf-8") as f:
        f.write(f"Experiment: {experiment_name}\n")
        f.write(f"Best Epoch: {best_epoch}\n")
        f.write(f"Best Validation Accuracy: {best_val_acc:.4f}\n")
        f.write(f"Best Validation Macro-F1: {best_f1:.4f}\n\n")
        f.write(report_text)

    append_experiment_summary(
        {
            "experiment_name": experiment_name,
            "model_name": model_name,
            "loss_name": "focal_loss",
            "augmentation": train_augmentation,
            "image_size": image_size,
            "batch_size": batch_size,
            "epochs": epochs,
            "lr": lr,
            "weight_decay": weight_decay,
            "best_epoch": best_epoch,
            "val_accuracy": round(best_val_acc, 4),
            "val_macro_f1": round(best_f1, 4),
            "output_dir": str(output_dir),
        }
    )

    print("\nSaved files:")
    print(output_dir / "config.json")
    print(output_dir / "latest_model.pt")
    print(output_dir / "best_model.pt")
    print(output_dir / "training_history.csv")
    print(output_dir / "classification_report.txt")


if __name__ == "__main__":
    main()