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
from src.utils.log_experiment import log_experiment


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


def main():
    train_csv = "data/processed/train_metadata.csv"
    val_csv = "data/processed/val_metadata.csv"
    raw_pickle = "data/raw/LSWMD.pkl"

    experiment_name = "swinv2_tiny_focal_v1"
    model_name = "swinv2_tiny_window8_256"
    num_classes = 9
    image_size = 256
    batch_size = 8
    num_workers = 0
    epochs = 5
    lr = 5e-5
    weight_decay = 1e-4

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
        "loss": "focal",
        "augmentation": True
    }

    with open(output_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=4)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)
    print("Experiment:", experiment_name)

    train_dataset = WaferDataset(
        split_csv=train_csv,
        raw_pickle_path=raw_pickle,
        image_size=image_size,
        augment=True
    )

    val_dataset = WaferDataset(
        split_csv=val_csv,
        raw_pickle_path=raw_pickle,
        image_size=image_size,
        augment=False
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    print("Train samples:", len(train_dataset))
    print("Val samples:", len(val_dataset))

    model = build_model(
        model_name=model_name,
        num_classes=num_classes,
        pretrained=True
    ).to(device)

    criterion = FocalLoss(gamma=2.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_f1 = -1.0
    best_acc = -1.0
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

        print(f"\nEpoch [{epoch+1}/{epochs}]")
        print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | Train Macro-F1: {train_f1:.4f}")
        print(f"Val   Loss: {val_loss:.4f} | Val   Acc: {val_acc:.4f} | Val   Macro-F1: {val_f1:.4f}")
        print(f"Time: {elapsed:.2f} sec")

        history.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "train_f1": train_f1,
            "val_loss": val_loss,
            "val_acc": val_acc,
            "val_f1": val_f1,
            "time_sec": elapsed
        })

        torch.save(model.state_dict(), output_dir / "latest_model.pt")

        if val_f1 > best_f1:
            best_f1 = val_f1
            best_acc = val_acc
            best_epoch = epoch + 1
            best_model_wts = copy.deepcopy(model.state_dict())
            torch.save(model.state_dict(), output_dir / "best_model.pt")
            print("Saved best model.")

    history_df = pd.DataFrame(history)
    history_df.to_csv(output_dir / "training_history.csv", index=False)

    model.load_state_dict(best_model_wts)

    _, _, _, val_labels, val_preds = validate_one_epoch(
        model, val_loader, criterion, device
    )

    print(f"\nBest Epoch: {best_epoch}")
    print(f"Best Validation Accuracy: {best_acc:.4f}")
    print(f"Best Validation Macro-F1: {best_f1:.4f}")

    report = classification_report(val_labels, val_preds, digits=4)
    print("\nClassification Report:")
    print(report)

    with open(output_dir / "classification_report.txt", "w", encoding="utf-8") as f:
        f.write(f"Best Epoch: {best_epoch}\n")
        f.write(f"Best Validation Accuracy: {best_acc:.4f}\n")
        f.write(f"Best Validation Macro-F1: {best_f1:.4f}\n\n")
        f.write(report)

    log_experiment({
        "experiment_name": experiment_name,
        "model": model_name,
        "loss": "focal",
        "augmentation": True,
        "val_accuracy": best_acc,
        "val_macro_f1": best_f1,
        "status": "trained"
    })

    print("\nSaved files:")
    print(output_dir / "config.json")
    print(output_dir / "latest_model.pt")
    print(output_dir / "best_model.pt")
    print(output_dir / "training_history.csv")
    print(output_dir / "classification_report.txt")


if __name__ == "__main__":
    main()