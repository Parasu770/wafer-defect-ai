import pandas as pd
from pathlib import Path


def log_experiment(entry: dict):
    log_path = Path("outputs/experiment_log.csv")

    if log_path.exists():
        df = pd.read_csv(log_path)
    else:
        df = pd.DataFrame()

    df = pd.concat([df, pd.DataFrame([entry])], ignore_index=True)
    df.to_csv(log_path, index=False)

    print("\nExperiment logged:", log_path)