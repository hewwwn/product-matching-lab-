#!/usr/bin/env bash
# Walmart-Amazon (DeepMatcher benchmark) from the Hugging Face mirror matchbench/Walmart-Amazon.
# Only the CSV files are fetched; the repository's loader script is not downloaded or run.
set -euo pipefail
D=data/walmart_amazon; mkdir -p "$D"
for f in tableA.csv tableB.csv train.csv valid.csv test.csv; do
  curl -fsSL -o "$D/$f" "https://huggingface.co/datasets/matchbench/Walmart-Amazon/resolve/main/$f"
done
wc -l "$D"/*.csv
