from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from lightgbm import LGBMRegressor


def main():
    experiment_name = "convnext_tiny_focal_v1"
    data_dir = Path("outputs/yield_prediction") / experiment_name
    output_dir = data_dir / "lightgbm_regression"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load data
    X_train = np.load(data_dir / "train_embeddings.npy")
    X_val = np.load(data_dir / "val_embeddings.npy")
    X_test = np.load(data_dir / "test_embeddings.npy")

    train_meta = pd.read_csv(data_dir / "train_yield_metadata.csv")
    val_meta = pd.read_csv(data_dir / "val_yield_metadata.csv")
    test_meta = pd.read_csv(data_dir / "test_yield_metadata.csv")

    y_train = train_meta["yield_proxy"].values
    y_val = val_meta["yield_proxy"].values
    y_test = test_meta["yield_proxy"].values

    # Optional: combine train + val for final training
    X_train_full = np.concatenate([X_train, X_val], axis=0)
    y_train_full = np.concatenate([y_train, y_val], axis=0)

    print("Train shape:", X_train_full.shape)
    print("Test shape :", X_test.shape)

    model = LGBMRegressor(
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=31,
        random_state=42
    )

    model.fit(X_train_full, y_train_full)

    y_pred = model.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    rmse = mean_squared_error(y_test, y_pred) ** 0.5
    r2 = r2_score(y_test, y_pred)

    print("\nYield Prediction Results")
    print(f"MAE : {mae:.6f}")
    print(f"RMSE: {rmse:.6f}")
    print(f"R2  : {r2:.6f}")

    # Save metrics
    metrics_df = pd.DataFrame([{
        "experiment_name": experiment_name,
        "model_name": "LightGBMRegressor",
        "target_name": "yield_proxy",
        "mae": mae,
        "rmse": rmse,
        "r2": r2
    }])
    metrics_df.to_csv(output_dir / "yield_regression_metrics.csv", index=False)

    # Save predictions
    pred_df = test_meta.copy()
    pred_df["predicted_yield_proxy"] = y_pred
    pred_df.to_csv(output_dir / "test_predictions.csv", index=False)

    # Scatter plot
    plt.figure(figsize=(6, 6))
    plt.scatter(y_test, y_pred, alpha=0.5)
    plt.xlabel("True Yield Proxy")
    plt.ylabel("Predicted Yield Proxy")
    plt.title("Yield Prediction: True vs Predicted")
    plt.tight_layout()
    plt.savefig(output_dir / "true_vs_predicted.png", dpi=300)
    plt.close()

    # Residual plot
    residuals = y_test - y_pred
    plt.figure(figsize=(6, 4))
    plt.scatter(y_pred, residuals, alpha=0.5)
    plt.axhline(0, linestyle="--")
    plt.xlabel("Predicted Yield Proxy")
    plt.ylabel("Residual")
    plt.title("Residual Plot")
    plt.tight_layout()
    plt.savefig(output_dir / "residual_plot.png", dpi=300)
    plt.close()

    # Feature importance
    importances = model.feature_importances_
    top_k = min(20, len(importances))
    top_indices = np.argsort(importances)[-top_k:][::-1]

    plt.figure(figsize=(8, 5))
    plt.bar(range(top_k), importances[top_indices])
    plt.xticks(range(top_k), [f"f{i}" for i in top_indices], rotation=45)
    plt.title("Top Embedding Feature Importances")
    plt.xlabel("Feature Index")
    plt.ylabel("Importance")
    plt.tight_layout()
    plt.savefig(output_dir / "feature_importance_top20.png", dpi=300)
    plt.close()

    # Save text summary
    with open(output_dir / "yield_regression_summary.txt", "w", encoding="utf-8") as f:
        f.write("Yield Prediction Results\n")
        f.write("========================\n\n")
        f.write(f"Experiment: {experiment_name}\n")
        f.write("Model: LightGBMRegressor\n")
        f.write("Target: yield_proxy\n\n")
        f.write(f"MAE : {mae:.6f}\n")
        f.write(f"RMSE: {rmse:.6f}\n")
        f.write(f"R2  : {r2:.6f}\n")

    print("\nSaved outputs in:", output_dir)


if __name__ == "__main__":
    main()