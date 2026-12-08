"""Loaders for the NASA SMAP/MSL telemetry dataset (Hundman et al., 2018)."""
import ast
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data"


def load_labels() -> pd.DataFrame:
    """One row per channel; `anomaly_sequences` parsed into a list of [start, end] index pairs."""
    df = pd.read_csv(DATA / "labeled_anomalies.csv")
    df["anomaly_sequences"] = df["anomaly_sequences"].apply(ast.literal_eval)
    return df


def load_channel(chan_id: str) -> tuple[np.ndarray, np.ndarray]:
    """Return (train, test) arrays of shape (timesteps, features) for one channel."""
    train = np.load(DATA / "train" / f"{chan_id}.npy")
    test = np.load(DATA / "test" / f"{chan_id}.npy")
    return train, test


def anomaly_mask(sequences: list, length: int) -> np.ndarray:
    """Boolean array of the test set's length: True inside labelled anomaly windows (inclusive)."""
    mask = np.zeros(length, dtype=bool)
    for start, end in sequences:
        mask[start:end + 1] = True
    return mask
