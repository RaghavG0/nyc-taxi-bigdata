#!/usr/bin/env bash
# Fetch the raw inputs into data/raw/.
#  * trips:   Kaggle "NYC Taxi Trip Duration" train.csv (1,458,644 rows), via a public
#             Hugging Face mirror. With the Kaggle CLI you can instead run:
#             kaggle competitions download -c nyc-taxi-trip-duration
#  * weather: Kaggle "weather_data_nyc_centralpark_2016.csv". If you have it, copy it to
#             data/raw/ and this script leaves it alone; otherwise it is rebuilt from
#             NOAA GHCN-Daily (station USW00094728, Central Park) on AWS Open Data.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/raw
PY=${PYTHON:-python}

if [ ! -f data/raw/train.csv ]; then
  echo "downloading trips (~200 MB)"
  curl -fL --retry 4 -o data/raw/train.csv \
    "https://huggingface.co/datasets/Daniela-C/nyc_taxi/resolve/main/nyc_taxi.csv"
fi
rows=$(($(wc -l < data/raw/train.csv) - 1))
[ "$rows" -eq 1458644 ] || { echo "unexpected row count $rows (expected 1458644)"; exit 1; }
head -2 data/raw/train.csv | tail -1 | grep -q '^id2875421,' || { echo "first row differs from the Kaggle file"; exit 1; }
echo "trips OK: $rows rows"

if [ ! -f data/raw/weather_data_nyc_centralpark_2016.csv ]; then
  echo "rebuilding weather from NOAA GHCN-Daily"
  curl -fL --retry 4 -o data/raw/USW00094728.csv \
    "https://noaa-ghcn-pds.s3.amazonaws.com/csv/by_station/USW00094728.csv"
  "$PY" scripts/reconstruct_weather.py --ghcn data/raw/USW00094728.csv \
    --out data/raw/weather_data_nyc_centralpark_2016.csv
fi
echo "weather OK: $(($(wc -l < data/raw/weather_data_nyc_centralpark_2016.csv) - 1)) days"
