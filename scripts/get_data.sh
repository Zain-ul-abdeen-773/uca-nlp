#!/usr/bin/env bash
# Fetch the official UCA annotations and released SwinBERT snippet captions.
# Source: https://github.com/Xuange923/Surveillance-Video-Understanding (CVPR 2024)
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/raw
if [ -d data/raw/uca/"UCF Annotation" ]; then echo "UCA already present in data/raw/uca"; exit 0; fi
git clone --depth 1 https://github.com/Xuange923/Surveillance-Video-Understanding.git data/raw/uca
rm -rf data/raw/uca/.git
echo "UCA annotations ready in data/raw/uca"
