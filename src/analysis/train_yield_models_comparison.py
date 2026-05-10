from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from lightgbm import LGBMRegressor


STAT_FEATURES = [
    "total_valid_dies",
    "normal_dies",
    "defect_dies",
    "defect_ratio",
]


def regression_metrics(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = mean_squared_error(y_true, y_pred) ** 0.5
    r2 = r2_score(y_true, y_pred)
    return mae, rmse, r2


def train_and_evaluate(model_name, X_train, y_train, X_test, y_test):
    model = LGBMRegressor(
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=31,
        random_state=42
    )
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    mae, rmse, r2 = regression_metrics(y_test, y_pred)

    return {
        "model_name": model_name,
        "mae": mae,
        "rmse": rmse,
        "r2": r2,
        "y_pred": y_pred,
        "fitted_model": model,
    }


def main():
    experiment_name = "convnext_tiny_focal_v1"
    data_dir = Path("outputs/yield_prediction") / experiment_name
    output_dir = data_dir / "model_comparison"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load embeddings
    X_train_emb = np.load(data_dir / "train_embeddings.npy")
    X_val_emb = np.load(data_dir / "val_embeddings.npy")
    X_test_emb = np.load(data_dir / "test_embeddings.npy")

    # Load metadata
    train_meta = pd.read_csv(data_dir / "train_yield_metadata.csv")
    val_meta = pd.read_csv(data_dir / "val_yield_metadata.csv")
    test_meta = pd.read_csv(data_dir / "test_yield_metadata.csv")

    # Target
    y_train = train_meta["yield_proxy"].values
    y_val = val_meta["yield_proxy"].values
    y_test = test_meta["yield_proxy"].values

    # Merge train + val
    X_train_emb_full = np.concatenate([X_train_emb, X_val_emb], axis=0)
    y_train_full = np.concatenate([y_train, y_val], axis=0)

    train_val_meta = pd.concat([train_meta, val_meta], axis=0, ignore_index=True)

    # Statistics-only features
    X_train_stats = train_val_meta[STAT_FEATURES].values
    X_test_stats = test_meta[STAT_FEATURES].values

    # Embeddings-only
    X_train_emb_only = X_train_emb_full
    X_test_emb_only = X_test_emb

    # Embeddings + statistics
    X_train_combined = np.concatenate([X_train_emb_full, X_train_stats], axis=1)
    X_test_combined = np.concatenate([X_test_emb, X_test_stats], axis=1)

    print("Train embeddings shape:", X_train_emb_only.shape)
    print("Train stats shape     :", X_train_stats.shape)
    print("Train combined shape  :", X_train_combined.shape)
    print("Test embeddings shape :", X_test_emb_only.shape)
    print("Test stats shape      :", X_test_stats.shape)
    print("Test combined shape   :", X_test_combined.shape)

    results = []

    model_runs = [
        ("stats_only", X_train_stats, y_train_full, X_test_stats, y_test),
        ("embeddings_only", X_train_emb_only, y_train_full, X_test_emb_only, y_test),
        ("embeddings_plus_stats", X_train_combined, y_train_full, X_test_combined, y_test),
    ]

    for run_name, Xtr, ytr, Xte, yte in model_runs:
        print(f"\nTraining model: {run_name}")
        result = train_and_evaluate(run_name, Xtr, ytr, Xte, yte)

        print(f"MAE : {result['mae']:.6f}")
        print(f"RMSE: {result['rmse']:.6f}")
        print(f"R2  : {result['r2']:.6f}")

        # Save predictions
        pred_df = test_meta.copy()
        pred_df["predicted_yield_proxy"] = result["y_pred"]
        pred_df.to_csv(output_dir / f"{run_name}_predictions.csv", index=False)

        # Save feature importance
        importances = result["fitted_model"].feature_importances_
        top_k = min(20, len(importances))
        top_indices = np.argsort(importances)[-top_k:][::-1]

        plt.figure(figsize=(8, 5))
        plt.bar(range(top_k), importances[top_indices])
        plt.xticks(range(top_k), [f"f{i}" for i in top_indices], rotation=45)
        plt.title(f"Top Feature Importances - {run_name}")
        plt.xlabel("Feature Index")
        plt.ylabel("Importance")
        plt.tight_layout()
        plt.savefig(output_dir / f"{run_name}_feature_importance_top20.png", dpi=300)
        plt.close()

        # Save scatter plot
        plt.figure(figsize=(6, 6))
        plt.scatter(y_test, result["y_pred"], alpha=0.5)
        plt.xlabel("True Yield Proxy")
        plt.ylabel("Predicted Yield Proxy")
        plt.title(f"True vs Predicted - {run_name}")
        plt.tight_layout()
        plt.savefig(output_dir / f"{run_name}_true_vs_predicted.png", dpi=300)
        plt.close()

        results.append({
            "experiment_name": experiment_name,
            "yield_model_variant": run_name,
            "mae": result["mae"],
            "rmse": result["rmse"],
            "r2": result["r2"],
        })

    results_df = pd.DataFrame(results).sort_values("r2", ascending=False).reset_index(drop=True)
    results_df.to_csv(output_dir / "yield_model_comparison.csv", index=False)

    # Comparison plots
    plt.figure(figsize=(8, 5))
    plt.bar(results_df["yield_model_variant"], results_df["r2"])
    plt.title("Yield Prediction Comparison - R²")
    plt.xlabel("Model Variant")
    plt.ylabel("R²")
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    plt.savefig(output_dir / "comparison_r2.png", dpi=300)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.bar(results_df["yield_model_variant"], results_df["rmse"])
    plt.title("Yield Prediction Comparison - RMSE")
    plt.xlabel("Model Variant")
    plt.ylabel("RMSE")
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    plt.savefig(output_dir / "comparison_rmse.png", dpi=300)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.bar(results_df["yield_model_variant"], results_df["mae"])
    plt.title("Yield Prediction Comparison - MAE")
    plt.xlabel("Model Variant")
    plt.ylabel("MAE")
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    plt.savefig(output_dir / "comparison_mae.png", dpi=300)
    plt.close()

    # Summary text
    best_row = results_df.iloc[0]
    with open(output_dir / "yield_model_comparison_summary.txt", "w", encoding="utf-8") as f:
        f.write("Yield Model Comparison Summary\n")
        f.write("==============================\n\n")
        f.write(results_df.to_string(index=False))
        f.write("\n\n")
        f.write(
            f"Best variant: {best_row['yield_model_variant']}\n"
            f"MAE : {best_row['mae']:.6f}\n"
            f"RMSE: {best_row['rmse']:.6f}\n"
            f"R2  : {best_row['r2']:.6f}\n"
        )

    print("\nSaved:")
    print(output_dir / "yield_model_comparison.csv")
    print(output_dir / "comparison_r2.png")
    print(output_dir / "comparison_rmse.png")
    print(output_dir / "comparison_mae.png")
    print(output_dir / "yield_model_comparison_summary.txt")

    print("\nBest yield model:")
    print(best_row.to_dict())


if __name__ == "__main__":
    main()