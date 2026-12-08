#!/usr/bin/env bash
# Gets NASA SMAP/MSL telemetry + labels used by Hundman et al. (2018).
# The original S3 link in the khundman/telemanom README now returns AccessDenied,
# so if it fails this script tells you how to place a manual download.
set -uo pipefail
cd "$(dirname "$0")/.."
mkdir -p data && cd data

if [ -d train ] && [ -d test ] && [ -f labeled_anomalies.csv ]; then
  echo "Data already in place."
else
  curl -sL -o data.zip https://s3-us-west-2.amazonaws.com/telemanom/data.zip
  if unzip -tq data.zip >/dev/null 2>&1; then
    unzip -q data.zip && rm data.zip
    if [ -d data ]; then mv data/* . && rmdir data; fi
  else
    rm -f data.zip
    cat <<'MSG'
Automatic download failed (the original S3 bucket denies access).
Manual route:
  1. Download the SMAP/MSL dataset zip (Kaggle: search "NASA anomaly detection SMAP MSL").
  2. Unzip it and move the contents so you have:
       data/train/*.npy   data/test/*.npy   data/labeled_anomalies.csv
  3. Run: python scripts/check_setup.py
MSG
    exit 1
  fi
fi

[ -f labeled_anomalies.csv ] || curl -sL -O https://raw.githubusercontent.com/khundman/telemanom/master/labeled_anomalies.csv
echo "train files: $(ls train | wc -l)  test files: $(ls test | wc -l)"
head -3 labeled_anomalies.csv
