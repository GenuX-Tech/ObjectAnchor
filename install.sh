#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

pip install torch==2.14.0 torchvision==0.29.0 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt setuptools packaging ninja psutil
pip install --no-build-isolation \
  "flash-attn-3 @ git+https://github.com/Dao-AILab/flash-attention.git@a05e38220c1c16196c5995aae4bb91fe2b7e3bbd#subdirectory=hopper"
