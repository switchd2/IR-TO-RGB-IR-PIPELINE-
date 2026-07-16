@echo off
setlocal enabledelayedexpansion

echo === Starting Training (Auto-Resume) ===
if exist "checkpoints\last.ckpt" (
    echo Found existing checkpoint, resuming...
    python train_cgan_v2.py --config config.yaml --resume checkpoints\last.ckpt
) else (
    echo Starting training from scratch...
    python train_cgan_v2.py --config config.yaml
)
if %ERRORLEVEL% neq 0 exit /b %ERRORLEVEL%

echo === Starting Streamlit App ===
streamlit run app.py
