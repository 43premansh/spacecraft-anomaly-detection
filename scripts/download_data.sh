#!/usr/bin/env bash
# Downloads NASA SMAP/MSL telemetry + labels used by Hundman et al. (2018).
# Source: https://github.com/khundman/telemanom (see its README if a link below has moved).
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data && cd data

if [ ! -d train ]; then
  curl -L -O https://s3-us-west-2.amazonaws.com/telemanom/data.zip
  unzip -q data.zip
  rm data.zip
  # the zip may unpack into data/data/; flatten if so
  if [ -d data ]; then mv data/* . && rmdir data; fi
fi

if [ ! -f labeled_anomalies.csv ]; then
  curl -L -O https://raw.githubusercontent.com/khundman/telemanom/master/labeled_anomalies.csv
fi

echo "train files: $(ls train | wc -l)  test files: $(ls test | wc -l)"
head -3 labeled_anomalies.csv
