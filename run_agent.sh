#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"

echo "============================================================"
echo "  Local Agentic Micro-MoE - Universal Linux/macOS Launcher"
echo "============================================================"

export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"

# 1. Install standalone uv if missing (no Python or pip required on host)
if ! command -v uv >/dev/null 2>&1; then
    echo "[1/4] Installing standalone uv package & Python manager..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
fi

# 2. Create isolated Python 3.11 virtual environment
if [ ! -f ".venv/bin/python" ]; then
    echo "[2/4] Setting up isolated Python 3.11 environment in .venv..."
    uv venv .venv --python 3.11
fi

# 3. Install dependencies once
if [ ! -f ".venv/.deps_installed" ]; then
    echo "[3/4] Installing PyTorch, Transformers, Gradio, and system libraries..."
    uv pip install --python ".venv/bin/python" -r requirements.txt
    touch ".venv/.deps_installed"
else
    echo "[3/4] Environment already configured. Skipping installation."
fi

# 4. Verify trained weights exist
if [ ! -f "model_weights/model_fp16.pt" ]; then
    echo ""
    echo "[WARNING] model_weights/model_fp16.pt was not found!"
    echo "Run colab_train_agent_moe.py on Google Colab T4, then unzip"
    echo "model_weights/ into: $(pwd)/model_weights/"
    exit 1
fi

echo "[4/4] Launching Agentic Micro-MoE Control Center..."
.venv/bin/python src/agent_demo.py