"""Day-1 sanity check: library versions, Apple GPU (MPS), and the dataset."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import torch

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

print(f"python {sys.version.split()[0]} | numpy {np.__version__} | pandas {pd.__version__} "
      f"| sklearn {sklearn.__version__} | torch {torch.__version__}")
print("MPS (Apple GPU) available:", torch.backends.mps.is_available())

if not (DATA / "labeled_anomalies.csv").exists():
    sys.exit("Data missing: run  bash scripts/download_data.sh")

labels = pd.read_csv(DATA / "labeled_anomalies.csv")
print(f"\n{len(labels)} labelled channels:")
print(labels.groupby("spacecraft")["chan_id"].count().to_string())

chan = labels.iloc[0]["chan_id"]
train = np.load(DATA / "train" / f"{chan}.npy")
test = np.load(DATA / "test" / f"{chan}.npy")
print(f"\nExample channel {chan}: train {train.shape}, test {test.shape}")
print("Anomaly ranges:", labels.iloc[0]["anomaly_sequences"])
print("\nSetup OK.")
