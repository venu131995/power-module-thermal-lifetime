#!/usr/bin/env bash
# Download the public MeteoSwiss 10-minute data (station Buchs/Aarau, 2020-2029 file, about 40 MB) into data/.
set -euo pipefail
cd "$(dirname "$0")/../data"
curl -fsSL -o ogd-smn_bus_t_historical_2020-2029.csv \
  https://data.geo.admin.ch/ch.meteoschweiz.ogd-smn/bus/ogd-smn_bus_t_historical_2020-2029.csv
