#!/usr/bin/env bash
set -e

echo "=== Starting Training (Auto-Resume) ==="
if [ -f "checkpoints/last.ckpt" ]; then
    echo "Found existing checkpoint, resuming..."
    python train_cgan_v2.py --config config.yaml --resume checkpoints/last.ckpt
else
    echo "Starting training from scratch..."
    python train_cgan_v2.py --config config.yaml
fi

echo "=== Starting Streamlit App ==="
streamlit run app.py
