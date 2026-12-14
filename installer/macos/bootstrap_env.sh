#!/usr/bin/env bash
set -euo pipefail

APP_DIR="${1:-$(cd "$(dirname "$0")/../.." && pwd)}"
APP_DIR="$(cd "$APP_DIR" && pwd)"

echo "======================================================"
echo " Atratus macOS Python Environment Bootstrap"
echo " Target: $APP_DIR"
echo "======================================================"

# 1. Seed missing user config files from templates without overwriting existing ones
seed_config() {
    local src="$APP_DIR/$1"
    local dst="$APP_DIR/$2"
    if [ -f "$src" ] && [ ! -f "$dst" ]; then
        cp "$src" "$dst"
        echo "[Config] Created $2 from $1"
    fi
}

seed_config ".env.example" ".env"
seed_config "auto_trader_config.example.json" "auto_trader_config.json"
seed_config "scheduler_config.example.json" "scheduler_config.json"
seed_config "macro_calendar.example.json" "macro_calendar.json"
seed_config "watchlist.example.json" "watchlist.json"

# 2. Detect CPU architecture and locate or download uv
ARCH="$(uname -m)"
if [ "$ARCH" = "arm64" ]; then
    UV_ARCH="aarch64-apple-darwin"
elif [ "$ARCH" = "x86_64" ]; then
    UV_ARCH="x86_64-apple-darwin"
else
    echo "[ERROR] Unsupported macOS architecture: $ARCH"
    exit 1
fi

MACOS_DIR="$APP_DIR/installer/macos"
mkdir -p "$MACOS_DIR"

UV_BIN=""
if [ "$ARCH" = "arm64" ] && [ -x "$MACOS_DIR/uv-arm64" ]; then
    UV_BIN="$MACOS_DIR/uv-arm64"
elif [ -x "$MACOS_DIR/uv" ]; then
    UV_BIN="$MACOS_DIR/uv"
elif command -v uv >/dev/null 2>&1; then
    UV_BIN="$(command -v uv)"
fi

if [ -z "$UV_BIN" ]; then
    echo "[1/4] Downloading uv package manager ($UV_ARCH)..."
    TMP_UV_DIR="$(mktemp -d)"
    trap 'rm -rf "$TMP_UV_DIR"' EXIT
    curl -fsSL "https://github.com/astral-sh/uv/releases/latest/download/uv-${UV_ARCH}.tar.gz" -o "$TMP_UV_DIR/uv.tar.gz"
    tar -xzf "$TMP_UV_DIR/uv.tar.gz" -C "$TMP_UV_DIR"
    FOUND_UV="$(find "$TMP_UV_DIR" -type f -name "uv" | head -n 1 || true)"
    if [ -z "$FOUND_UV" ]; then
        echo "[ERROR] Failed to extract uv binary."
        exit 1
    fi
    cp "$FOUND_UV" "$MACOS_DIR/uv"
    chmod +x "$MACOS_DIR/uv"
    rm -rf "$TMP_UV_DIR"
    UV_BIN="$MACOS_DIR/uv"
fi
echo "[uv] Using $UV_BIN"

# 3. Install isolated Python 3.12 and create .venv inside APP_DIR
export UV_PYTHON_INSTALL_DIR="$APP_DIR/.python"
export UV_CACHE_DIR="$APP_DIR/.uv-cache"

echo "[2/4] Installing isolated Python 3.12..."
"$UV_BIN" python install 3.12

VENV_DIR="$APP_DIR/.venv"
echo "[3/4] Creating virtual environment at $VENV_DIR..."
"$UV_BIN" venv --python 3.12 --seed --allow-existing "$VENV_DIR"

VENV_PY="$VENV_DIR/bin/python"
if [ ! -x "$VENV_PY" ]; then
    echo "[ERROR] Virtual environment Python not found at $VENV_PY"
    exit 1
fi

# 4. Install dependencies (strip Windows CUDA index; strip tensorflow on Intel macOS)
REQ_PATH="$APP_DIR/requirements.txt"
if [ ! -f "$REQ_PATH" ]; then
    echo "[ERROR] requirements.txt not found at $REQ_PATH"
    exit 1
fi

TMP_REQ="$(mktemp)"
cleanup_req() {
    rm -f "$TMP_REQ"
}
trap cleanup_req EXIT

if [ "$ARCH" = "x86_64" ]; then
    echo "[Note] Intel macOS detected: skipping tensorflow (no macOS x86_64 wheel for TF 2.20; all core v4 models and WebUI work without it)."
    grep -vE '^\s*(--extra-index-url|tensorflow\b)' "$REQ_PATH" > "$TMP_REQ"
else
    grep -vE '^\s*--extra-index-url' "$REQ_PATH" > "$TMP_REQ"
fi

echo "[4/4] Installing Python dependencies..."
"$UV_BIN" pip install --python "$VENV_PY" -r "$TMP_REQ"

echo "[Verify] Checking core imports..."
"$VENV_PY" -c "import fastapi, uvicorn, lightgbm, catboost, torch, pandas; mps = hasattr(torch.backends, 'mps') and torch.backends.mps.is_available(); print('Environment ready | PyTorch', torch.__version__, '| MPS:', mps)"

rm -rf "$APP_DIR/.uv-cache"
echo ""
echo "Setup completed successfully!"
