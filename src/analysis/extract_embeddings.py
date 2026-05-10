from pathlib import Path
import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.data.wafer_dataset import WaferDataset
from src.models.model_factory import build_model


CLASS_NAMES = ["Center", "Donut", "Edge-Loc", "Edge-Ring", "Loc", "Near-full", "Random", "Scratch", "none"]


def get_feature_extractor(model):
    """
    Remove classification head and keep feature extractor.
    For timm ConvNeXt, forward_features() is available.
    """
    return model


@torch.no_grad()
def extract_split_embeddings(model, loader, device):
    model.eval()

    all_embeddings = []
    all_rows = []

    for batch in loader:
        images = batch["image"].to(device)

        # timm models usually support forward_features
        features = model.forward_features(images)

        # ConvNeXt output is typically (B, C, H, W) or already pooled depending on model version
        if features.ndim == 4:
            features = features.mean(dim=(2, 3))  # global average pooling

        embeddings = features.detach().cpu().numpy()
        labels = batch["label"].detach().cpu().numpy()
        source_indices = batch["source_index"].detach().cpu().numpy()
        failure_types = batch["failure_type"]

        all_embeddings.append(embeddings)

        for i in range(len(labels)):
            all_rows.append({
                "source_index": int(source_indices[i]),
                "label_id": int(labels[i]),
                "failure_type": failure_types[i]
            })

    all_embeddings = np.concatenate(all_embeddings, axis=0)
    meta_df = pd.DataFrame(all_rows)

    return all_embeddings, meta_df


def main():
    experiment_name = "convnext_tiny_focal_v1"
    model_name = "convnext_tiny"
    checkpoint_path = f"outputs/experiments/{experiment_name}/best_model.pt"

    raw_pickle = "data/raw/LSWMD.pkl"
    image_size = 224
    batch_size = 32
    num_workers = 0
    num_classes = 9

    output_dir = Path("outputs/embeddings") / experiment_name
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)
    print("Experiment:", experiment_name)

    model = build_model(
        model_name=model_name,
        num_classes=num_classes,
        pretrained=False
    )
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model = get_feature_extractor(model).to(device)
    model.eval()

    split_configs = {
        "train": "data/processed/train_metadata.csv",
        "val": "data/processed/val_metadata.csv",
        "test": "data/processed/test_metadata.csv"
    }

    for split_name, split_csv in split_configs.items():
        print(f"\nProcessing split: {split_name}")

        dataset = WaferDataset(
            split_csv=split_csv,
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

        embeddings, meta_df = extract_split_embeddings(model, loader, device)

        np.save(output_dir / f"{split_name}_embeddings.npy", embeddings)
        meta_df.to_csv(output_dir / f"{split_name}_metadata.csv", index=False)

        print(f"Saved embeddings: {output_dir / f'{split_name}_embeddings.npy'}")
        print(f"Saved metadata:   {output_dir / f'{split_name}_metadata.csv'}")
        print("Embedding shape:", embeddings.shape)

    print("\nDone.")


if __name__ == "__main__":
    main()