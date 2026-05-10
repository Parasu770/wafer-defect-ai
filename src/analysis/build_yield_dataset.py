from pathlib import Path
import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)

import pickle
import sys
import numpy as np
import pandas as pd

# Compatibility fix
import pandas.core.indexes
sys.modules["pandas.indexes"] = pandas.core.indexes


def compute_wafer_statistics(wafer_map):
    arr = np.array(wafer_map)

    # Assumed encoding:
    # 0 = background / outside wafer
    # 1 = normal die
    # 2 = defective die
    total_valid = np.sum(arr > 0)
    normal_count = np.sum(arr == 1)
    defect_count = np.sum(arr == 2)

    if total_valid == 0:
        defect_ratio = 0.0
        yield_proxy = 0.0
    else:
        defect_ratio = defect_count / total_valid
        yield_proxy = normal_count / total_valid

    return {
        "total_valid_dies": int(total_valid),
        "normal_dies": int(normal_count),
        "defect_dies": int(defect_count),
        "defect_ratio": float(defect_ratio),
        "yield_proxy": float(yield_proxy),
    }


def main():
    experiment_name = "convnext_tiny_focal_v1"

    raw_pickle = Path("data/raw/LSWMD.pkl")
    emb_dir = Path("outputs/embeddings") / experiment_name
    output_dir = Path("outputs/yield_prediction") / experiment_name
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Loading raw wafer dataframe...")
    with open(raw_pickle, "rb") as f:
        raw_df = pickle.load(f, encoding="latin1")

    split_names = ["train", "val", "test"]

    for split in split_names:
        print(f"\nProcessing split: {split}")

        meta_path = emb_dir / f"{split}_metadata.csv"
        emb_path = emb_dir / f"{split}_embeddings.npy"

        meta_df = pd.read_csv(meta_path)
        embeddings = np.load(emb_path)

        stat_rows = []
        for source_index in meta_df["source_index"].values:
            wafer_map = raw_df.iloc[int(source_index)]["waferMap"]
            stats = compute_wafer_statistics(wafer_map)
            stat_rows.append(stats)

        stats_df = pd.DataFrame(stat_rows)

        final_df = pd.concat([meta_df.reset_index(drop=True), stats_df.reset_index(drop=True)], axis=1)

        final_df.to_csv(output_dir / f"{split}_yield_metadata.csv", index=False)
        np.save(output_dir / f"{split}_embeddings.npy", embeddings)

        print("Saved:", output_dir / f"{split}_yield_metadata.csv")
        print("Saved:", output_dir / f"{split}_embeddings.npy")
        print("Rows:", len(final_df))
        print("Embedding shape:", embeddings.shape)

    print("\nDone.")
    print("Yield dataset saved to:", output_dir)


if __name__ == "__main__":
    main()