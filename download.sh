#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

hf download GenuX-Tech/object-anchor normal/ema.safetensors --local-dir checkpoints/object-anchor
hf download MiniMaxAI/MiniMax-H3 \
  --include "transformer_ref/*" "vae/*" "text_encoder/*" "tokenizer/*" "processor/*" \
  --local-dir checkpoints/MiniMax-H3
