# CLAUDE.md — project context for Claude Code

## Who I am
Premansh, Aerospace B.Tech at IIT Bombay (class of 2028, SysCon minor). Comfortable with Python, NumPy, pandas, scikit-learn, Matplotlib; have taken linear algebra, probability, optimization and an intro AI/DS course. New to deep learning and PyTorch. MacBook Pro M2 (PyTorch MPS works).

## Why this project exists
Resume project to (1) actually learn ML from the math up and (2) strengthen my profile for a summer 2027 internship and Dec 2027 placements (target: applied ML / data science roles, ~25 LPA). Deadline: **done by 28 Dec 2026** (vacation ends; Dec 29–31 is buffer).

## What we are building
Anomaly detection on real spacecraft telemetry:
- Data: NASA SMAP + MSL telemetry with labelled anomalies (Hundman et al., KDD 2018, arXiv:1802.04431), then a small ESA-ADB subset (Kotowski et al. 2024).
- Baselines: rolling z-score, PCA via SVD (reconstruction error), Isolation Forest.
- Neural: MLP forecaster → main model = LSTM forecaster (250 past steps → next 10 values) + nonparametric dynamic thresholding (paper §3.2) → advanced = 1D conv autoencoder.
- Evaluation: event-wise precision/recall/F1 (an event = run of consecutive flags; TP if it overlaps a labelled window). Also implement point-adjusted F1 only to show it inflates scores (Kim et al. AAAI 2022; Wu & Keogh 2021).
- Results over 3 seeds (mean ± std); failure analysis; Streamlit dashboard deployed on Streamlit Community Cloud; strong README.

## How to help me (important)
- I must be able to explain every line in interviews. **Do not write the core for me**: metrics, PCA/SVD, training loops, LSTM cell, thresholding, autoencoder. For these, explain the concept, give hints, review my code, and point out bugs.
- You MAY write boilerplate: plotting, file loading, CLI/scripts, Streamlit layout, README formatting, tests scaffolding.
- Keep explanations concise; quiz me at the end of each phase ("explain-it check").
- Commit to git daily with clear messages.

## Timeline and milestones
| Phase | Dates | Milestone |
|---|---|---|
| 1 Data, baselines, evaluation | Dec 9–13 | M1: 3 baselines + event-wise metrics + results table + README v0 |
| 2 Backprop + PyTorch basics | Dec 14–16 | M2: hand-written training loop, MLP forecaster scored |
| 3 LSTM + dynamic thresholding | Dec 17–21 | M3: minimum viable project (LSTM + threshold on all channels) |
| 4 Autoencoder + ESA-ADB subset | Dec 22–25 | M4: final results table on 2 datasets, failure analysis |
| 5 Dashboard, deploy, docs | Dec 26–28 | M5: live demo, final README, resume bullet |
Cut order if behind: ESA-ADB → autoencoder → live deploy. Never cut: evaluation harness, LSTM + thresholding, README.
Full day-by-day roadmap (Claude Doc): https://claude.ai/artifact/7ujSCiRWjGkxyhLxi3RQ9n

Daily routine alongside: 2 LeetCode 150, 2 SQL 50, 1 IndiaBix set. Sundays half days.

## Current status (12 Dec 2026)
- Done (Dec 9 tasks, finished Dec 12):
  - Data in place from Kaggle `patrickfleith/nasa-anomaly-detection-dataset-smap-msl`: 82 train + 82 test `.npy`, `labeled_anomalies.csv` (SMAP 55 ch, 25 dims; MSL 27 ch, 55 dims). `check_setup.py` passes. Did NOT copy the zip's `2018-05-19_15.00.10/` folder (telemanom's own predictions/errors).
  - GitHub: public repo github.com/43premansh/spacecraft-anomaly-detection, `main` tracks origin.
  - Hundman §1–3 read; notes + explain-it check in `docs/notes/hundman2018.md`.
- Behind schedule by ~3 days (Dec 10–11 tasks not started). Phase 1 still due Dec 13.
- Open decisions: l_p = 1 (paper) vs 10 (telemanom code); index alignment of errors vs labels (errors start at l_s).
- Known data quirk: `anomaly_sequences` are not sorted (e.g. P-1); sort when parsing.
- Next (catch-up, Dec 12–13):
  1. EDA notebook: verify column 0 = telemetry, rest = one-hot commands; plot 6 channels with anomaly windows shaded.
  2. `src/metrics.py`: event-wise P/R/F1 (+ point-adjust demo) with unit tests in `tests/`. Do this before baselines: never cut.
  3. `rolling_zscore` in `src/baselines.py`, scored on all 82 channels.
  4. PCA-SVD + Isolation Forest, results table, README v0 (M1). If short on time, push PCA/IF to Dec 14 morning.

## Repo layout
data/ (git-ignored) · notebooks/ · src/ (data.py loaders exist) · scripts/ (download_data.sh, check_setup.py) · results/ · docs/notes/ · tests/
