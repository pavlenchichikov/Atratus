#!/usr/bin/env bash
set -euo pipefail

VERSION="${1:-1.0.0}"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"

STAGE_ROOT="$ROOT_DIR/installer/stage/macos"
DIST_DIR="$ROOT_DIR/installer/dist"
TOOLS_DIR="$ROOT_DIR/installer/tools"
APP_BUNDLE="$STAGE_ROOT/dmg/Atratus.app"
PAYLOAD_DIR="$APP_BUNDLE/Contents/Resources/payload"
DMG_STAGE="$STAGE_ROOT/dmg"
ICONSET_DIR="$STAGE_ROOT/Atratus.iconset"

echo "======================================================="
echo " Building Atratus macOS Installer (v$VERSION)"
echo "======================================================="

rm -rf "$STAGE_ROOT"
mkdir -p "$APP_BUNDLE/Contents/MacOS" "$PAYLOAD_DIR" "$DIST_DIR" "$TOOLS_DIR" "$ICONSET_DIR"

# 1. Generate Info.plist and VERSION
cat > "$APP_BUNDLE/Contents/Info.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleName</key>
    <string>Atratus</string>
    <key>CFBundleDisplayName</key>
    <string>Atratus</string>
    <key>CFBundleIdentifier</key>
    <string>com.atratus.desktop</string>
    <key>CFBundleVersion</key>
    <string>${VERSION}</string>
    <key>CFBundleShortVersionString</key>
    <string>${VERSION}</string>
    <key>CFBundlePackageType</key>
    <string>APPL</string>
    <key>CFBundleExecutable</key>
    <string>Atratus</string>
    <key>CFBundleIconFile</key>
    <string>Atratus</string>
    <key>LSMinimumSystemVersion</key>
    <string>12.0</string>
    <key>NSHighResolutionCapable</key>
    <true/>
</dict>
</plist>
EOF

printf '%s\n' "$VERSION" > "$APP_BUNDLE/Contents/Resources/VERSION"

# 2. Generate .icns icon from launcher/app_icon.png
ICON_SRC="$ROOT_DIR/launcher/app_icon.png"
ICON_DST="$APP_BUNDLE/Contents/Resources/Atratus.icns"
if [ -f "$ICON_SRC" ]; then
    if command -v sips >/dev/null 2>&1 && command -v iconutil >/dev/null 2>&1; then
        echo "[1/4] Generating Atratus.icns (iconutil)..."
        sips -z 16 16     "$ICON_SRC" --out "$ICONSET_DIR/icon_16x16.png"      >/dev/null
        sips -z 32 32     "$ICON_SRC" --out "$ICONSET_DIR/icon_16x16@2x.png"   >/dev/null
        sips -z 32 32     "$ICON_SRC" --out "$ICONSET_DIR/icon_32x32.png"      >/dev/null
        sips -z 64 64     "$ICON_SRC" --out "$ICONSET_DIR/icon_32x32@2x.png"   >/dev/null
        sips -z 128 128   "$ICON_SRC" --out "$ICONSET_DIR/icon_128x128.png"    >/dev/null
        sips -z 256 256   "$ICON_SRC" --out "$ICONSET_DIR/icon_128x128@2x.png" >/dev/null
        sips -z 256 256   "$ICON_SRC" --out "$ICONSET_DIR/icon_256x256.png"    >/dev/null
        sips -z 512 512   "$ICON_SRC" --out "$ICONSET_DIR/icon_256x256@2x.png" >/dev/null
        sips -z 512 512   "$ICON_SRC" --out "$ICONSET_DIR/icon_512x512.png"    >/dev/null
        sips -z 1024 1024 "$ICON_SRC" --out "$ICONSET_DIR/icon_512x512@2x.png" >/dev/null
        iconutil -c icns "$ICONSET_DIR" -o "$ICON_DST"
    elif command -v python3 >/dev/null 2>&1; then
        echo "[1/4] Generating Atratus.icns (Pillow)..."
        python3 -c "from PIL import Image; Image.open('$ICON_SRC').convert('RGBA').save('$ICON_DST', format='ICNS')" || true
    fi
fi

# 3. Stage tracked runtime files into payload
echo "[2/4] Staging tracked runtime files..."
COPIED=0
while IFS= read -r rel; do
    [ -z "$rel" ] && continue
    case "$rel" in
        .github/*|tests/*|installer/*|launcher/src/*) continue ;;
        assets/screenshot-*.png) continue ;;
        .gitignore|.gitattributes|.editorconfig|.pre-commit-config.yaml|Dockerfile|.dockerignore|CONTRIBUTING.md|SECURITY.md|pyproject.toml|setup_gpu.bat|run_gtrade.bat|activate_env.bat|env_config.bat|run_in_env.bat|auto_research.bat) continue ;;
    esac
    src="$ROOT_DIR/$rel"
    [ -f "$src" ] || continue
    dst="$PAYLOAD_DIR/$rel"
    mkdir -p "$(dirname "$dst")"
    cp "$src" "$dst"
    COPIED=$((COPIED + 1))
done < <(git -C "$ROOT_DIR" -c core.quotepath=false ls-files)

mkdir -p "$PAYLOAD_DIR/installer/macos"
cp "$SCRIPT_DIR/bootstrap_env.sh" "$PAYLOAD_DIR/installer/macos/bootstrap_env.sh"
cp "$SCRIPT_DIR/launch_hub.sh" "$PAYLOAD_DIR/installer/macos/launch_hub.sh"
cp "$SCRIPT_DIR/hub_gui.py" "$PAYLOAD_DIR/installer/macos/hub_gui.py"
chmod +x "$PAYLOAD_DIR/installer/macos/bootstrap_env.sh" "$PAYLOAD_DIR/installer/macos/launch_hub.sh" "$PAYLOAD_DIR/installer/macos/hub_gui.py"

# Bundle portable uv for Apple Silicon (Intel falls back to curl in bootstrap_env.sh)
UV_CACHE_ARM64="$TOOLS_DIR/uv-arm64"
if [ ! -x "$UV_CACHE_ARM64" ]; then
    echo "  Downloading portable uv (aarch64-apple-darwin)..."
    TMP_UV_DL="$(mktemp -d)"
    curl -fsSL "https://github.com/astral-sh/uv/releases/latest/download/uv-aarch64-apple-darwin.tar.gz" -o "$TMP_UV_DL/uv.tar.gz"
    tar -xzf "$TMP_UV_DL/uv.tar.gz" -C "$TMP_UV_DL"
    FOUND_UV="$(find "$TMP_UV_DL" -type f -name "uv" | head -n 1 || true)"
    if [ -z "$FOUND_UV" ]; then
        echo "[ERROR] uv binary not found in archive"
        rm -rf "$TMP_UV_DL"
        exit 1
    fi
    cp "$FOUND_UV" "$UV_CACHE_ARM64"
    chmod +x "$UV_CACHE_ARM64"
    rm -rf "$TMP_UV_DL"
fi
cp "$UV_CACHE_ARM64" "$PAYLOAD_DIR/installer/macos/uv-arm64"
chmod +x "$PAYLOAD_DIR/installer/macos/uv-arm64"

# Safety checks
if [ -e "$PAYLOAD_DIR/.env" ]; then
    echo "[ERROR] SAFETY FAILURE: .env must not be staged!"
    exit 1
fi
if find "$PAYLOAD_DIR" -name "*.db" -print -quit | grep -q .; then
    echo "[ERROR] SAFETY FAILURE: .db files found in payload!"
    exit 1
fi
for bad_dir in models tests backups logs .git; do
    if [ -e "$PAYLOAD_DIR/$bad_dir" ]; then
        echo "[ERROR] SAFETY FAILURE: forbidden directory '$bad_dir' found in payload!"
        exit 1
    fi
done
echo "  Staged $COPIED runtime files into bundle payload."

# 4. Write bundle launcher executable (syncs payload -> Application Support and opens Terminal)
echo "[3/4] Writing Atratus.app entrypoint..."
cat > "$APP_BUNDLE/Contents/MacOS/Atratus" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail

BUNDLE_DIR="$(cd "$(dirname "$0")/.." && pwd)"
PAYLOAD_DIR="$BUNDLE_DIR/Resources/payload"
VERSION_FILE="$BUNDLE_DIR/Resources/VERSION"
APP_DIR="$HOME/Library/Application Support/Atratus"

mkdir -p "$APP_DIR"

BUNDLE_VER="$(cat "$VERSION_FILE" 2>/dev/null || echo "0")"
INSTALLED_VER="$(cat "$APP_DIR/.installed_version" 2>/dev/null || echo "")"

if [ ! -d "$APP_DIR/core" ] || [ "$BUNDLE_VER" != "$INSTALLED_VER" ]; then
    rsync -a "$PAYLOAD_DIR/" "$APP_DIR/"
    chmod +x "$APP_DIR/installer/macos/"*.sh
    if [ -f "$APP_DIR/installer/macos/uv-arm64" ]; then
        chmod +x "$APP_DIR/installer/macos/uv-arm64"
    fi
    printf '%s\n' "$BUNDLE_VER" > "$APP_DIR/.installed_version"
fi

VENV_PY="$APP_DIR/.venv/bin/python"
if [ -x "$VENV_PY" ] && [ -f "$APP_DIR/installer/macos/hub_gui.py" ]; then
    if "$VENV_PY" -c "import tkinter" >/dev/null 2>&1; then
        nohup "$VENV_PY" "$APP_DIR/installer/macos/hub_gui.py" >/dev/null 2>&1 &
        exit 0
    fi
fi

RUNNER="$APP_DIR/run_atratus.command"
cat > "$RUNNER" <<CMD
#!/usr/bin/env bash
cd "$APP_DIR" || exit 1
exec bash "$APP_DIR/installer/macos/launch_hub.sh"
CMD
chmod +x "$RUNNER"

open -a Terminal "$RUNNER"
EOF
chmod +x "$APP_BUNDLE/Contents/MacOS/Atratus"

if command -v codesign >/dev/null 2>&1; then
    codesign --force --deep --sign - "$APP_BUNDLE"
fi

# 5. Build DMG image
echo "[4/4] Creating DMG disk image..."
ln -sfn /Applications "$DMG_STAGE/Applications"

OUT_VER="$DIST_DIR/Atratus-macOS-${VERSION}.dmg"
OUT_LATEST="$DIST_DIR/Atratus-macOS.dmg"
rm -f "$OUT_VER" "$OUT_LATEST"

if command -v hdiutil >/dev/null 2>&1; then
    hdiutil create -volname "Atratus $VERSION" -srcfolder "$DMG_STAGE" -ov -format UDZO "$OUT_VER"
elif command -v genisoimage >/dev/null 2>&1; then
    genisoimage -V "Atratus $VERSION" -D -R -apple -no-pad -o "$OUT_VER" "$DMG_STAGE"
elif command -v mkisofs >/dev/null 2>&1; then
    mkisofs -V "Atratus $VERSION" -D -R -apple -no-pad -o "$OUT_VER" "$DMG_STAGE"
else
    echo "[ERROR] Neither hdiutil nor genisoimage/mkisofs is available to build the DMG image."
    exit 1
fi
cp "$OUT_VER" "$OUT_LATEST"

echo ""
echo "======================================================="
echo " macOS DMG build complete!"
ls -lh "$OUT_VER" "$OUT_LATEST"
echo "======================================================="
