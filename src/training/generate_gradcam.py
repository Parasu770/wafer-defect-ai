from pathlib import Path
import warnings

# Safe suppression across NumPy versions
try:
    from numpy import VisibleDeprecationWarning
    warnings.filterwarnings("ignore", category=VisibleDeprecationWarning)
except Exception:
    warnings.filterwarnings("ignore", category=DeprecationWarning)

import pickle
import sys
import numpy as np
import pandas as pd
import cv2
import matplotlib.pyplot as plt

import torch
from torch.utils.data import DataLoader

from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image

from src.data.wafer_dataset import WaferDataset
from src.models.model_factory import build_model

# Compatibility fix for old pandas pickle structure
import pandas.core.indexes
sys.modules["pandas.indexes"] = pandas.core.indexes


CLASS_NAMES = ["Center", "Donut", "Edge-Loc", "Edge-Ring", "Loc", "Near-full", "Random", "Scratch", "none"]


def denormalize_for_display(tensor_img):
    """
    tensor_img: torch tensor of shape (3, H, W), range 0..1
    returns numpy image of shape (H, W, 3), range 0..1
    """
    img = tensor_img.detach().cpu().numpy().transpose(1, 2, 0)
    img = np.clip(img, 0, 1)
    return img


def get_target_layer(model):
    # Robust selection for ConvNeXt (timm)
    try:
        return model.stages[-1].blocks[-1].dwconv
    except:
        pass

    try:
        return model.stages[-1]
    except:
        pass

    # fallback: last conv layer
    for module in reversed(list(model.modules())):
        if isinstance(module, torch.nn.Conv2d):
            return module

    raise RuntimeError("No suitable layer found for Grad-CAM.")

@torch.no_grad()
def collect_predictions(model, loader, device, max_per_class=3):
    """
    Find correctly predicted samples from the test set for each class.
    """
    model.eval()
    selected = []
    class_counts = {i: 0 for i in range(len(CLASS_NAMES))}

    for batch in loader:
        images = batch["image"].to(device)
        labels = batch["label"].to(device)
        source_indices = batch["source_index"]

        outputs = model(images)
        preds = outputs.argmax(dim=1)

        for i in range(images.size(0)):
            true_label = int(labels[i].item())
            pred_label = int(preds[i].item())

            if true_label == pred_label and class_counts[true_label] < max_per_class:
                selected.append({
                    "image_tensor": images[i].detach().cpu(),
                    "true_label": true_label,
                    "pred_label": pred_label,
                    "source_index": int(source_indices[i])
                })
                class_counts[true_label] += 1

        if all(v >= max_per_class for v in class_counts.values()):
            break

    return selected


def save_gradcam_panel(output_path, original_img, cam_overlay, class_name, source_index):
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))

    axes[0].imshow(original_img)
    axes[0].set_title(f"Original\n{class_name}", fontsize=10)
    axes[0].axis("off")

    axes[1].imshow(cam_overlay)
    axes[1].set_title("Grad-CAM", fontsize=10)
    axes[1].axis("off")

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()


def main():
    experiment_name = "convnext_tiny_focal_v1"
    model_name = "convnext_tiny"
    checkpoint_path = f"outputs/experiments/{experiment_name}/best_model.pt"

    test_csv = "data/processed/test_metadata.csv"
    raw_pickle = "data/raw/LSWMD.pkl"

    num_classes = 9
    image_size = 224
    batch_size = 16
    num_workers = 0
    samples_per_class = 2

    output_dir = Path("outputs/experiments") / experiment_name / "gradcam"
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)
    print("Experiment:", experiment_name)

    dataset = WaferDataset(
        split_csv=test_csv,
        raw_pickle_path=raw_pickle,
        image_size=image_size,
        augment=False
    )

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    model = build_model(
        model_name=model_name,
        num_classes=num_classes,
        pretrained=False
    )
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model = model.to(device)
    model.eval()

    target_layer = get_target_layer(model)
    print("Using target layer:", target_layer)

    selected_samples = collect_predictions(
        model=model,
        loader=loader,
        device=device,
        max_per_class=samples_per_class
    )

    print(f"Collected {len(selected_samples)} correctly predicted samples.")

    records = []

    # use_gradcam
    with GradCAM(model=model, target_layers=[target_layer]) as cam:
        for idx, item in enumerate(selected_samples):
            image_tensor = item["image_tensor"].unsqueeze(0).to(device)
            true_label = item["true_label"]
            pred_label = item["pred_label"]
            source_index = item["source_index"]

            targets = [ClassifierOutputTarget(pred_label)]
            grayscale_cam = cam(input_tensor=image_tensor, targets=targets)[0]

            original_img = denormalize_for_display(item["image_tensor"])
            cam_overlay = show_cam_on_image(original_img, grayscale_cam, use_rgb=True)

            class_name = CLASS_NAMES[true_label]
            filename = f"class_{true_label}_{class_name}_idx_{source_index}_{idx}.png"
            save_path = output_dir / filename

            save_gradcam_panel(
                output_path=save_path,
                original_img=original_img,
                cam_overlay=cam_overlay,
                class_name=class_name,
                source_index=source_index
            )

            records.append({
                "file_name": filename,
                "source_index": source_index,
                "true_label_id": true_label,
                "true_label_name": class_name,
                "pred_label_id": pred_label,
                "pred_label_name": CLASS_NAMES[pred_label]
            })

            print("Saved:", save_path)

    df = pd.DataFrame(records)
    df.to_csv(output_dir / "gradcam_summary.csv", index=False)

    print("\nSaved summary:")
    print(output_dir / "gradcam_summary.csv")


if __name__ == "__main__":
    main()