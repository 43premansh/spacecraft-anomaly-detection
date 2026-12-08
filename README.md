# Spacecraft Telemetry Anomaly Detection

Detecting anomalies in real NASA (SMAP satellite, MSL Curiosity rover) and ESA spacecraft telemetry, from statistical baselines to LSTM forecasting with nonparametric dynamic thresholding, evaluated with event-wise metrics.

> Status: work in progress (started Dec 2026).

## Problem
Spacecraft send back hundreds of sensor channels. Fixed-limit alarms miss drifts and context-dependent faults. This project learns each channel's normal behaviour and flags deviations as anomaly events.

## Data
- NASA SMAP / MSL telemetry and expert-labelled anomalies (Hundman et al., KDD 2018)
- ESA Anomaly Detection Benchmark (ESA-ADB) subset (planned)

## Methods
| Stage | Method | Status |
|---|---|---|
| Baseline | Rolling z-score | todo |
| Baseline | PCA (SVD) reconstruction error | todo |
| Baseline | Isolation Forest | todo |
| Neural | MLP forecaster | todo |
| Main | LSTM forecaster + nonparametric dynamic thresholding | todo |
| Advanced | 1D convolutional autoencoder | todo |

## Evaluation
Event-wise precision, recall and F1. Point-adjusted F1 is reported only to show how much it inflates scores.

## Results
_Coming soon._

## Setup
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
bash scripts/download_data.sh
python scripts/check_setup.py
```

## Repo layout
```
data/        raw telemetry (git-ignored)
notebooks/   exploration
src/         loaders, detectors, metrics, models
scripts/     download, setup check, experiment runners
results/     metrics tables and figures
docs/notes/  paper notes
tests/       unit tests (metrics first)
```

## References
- Hundman, K., Constantinou, V., Laporte, C., Colwell, I., Soderstrom, T. (2018). Detecting Spacecraft Anomalies Using LSTMs and Nonparametric Dynamic Thresholding. KDD 2018. arXiv:1802.04431
