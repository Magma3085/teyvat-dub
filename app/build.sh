#!/bin/bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

export PATH="$HOME/.cargo/bin:$PATH"

APP_NAME="提瓦特伴音"
EXECUTABLE="teyvat-dub"
BUNDLE_ID="com.teyvatdub.player"
DIST_DIR="$ROOT/dist"
APP_BUNDLE="$DIST_DIR/$APP_NAME.app"

echo "Building macOS release binary (Rust)..."
cargo build --release "$@"

BIN="$ROOT/target/release/$EXECUTABLE"
mkdir -p "$DIST_DIR"
rm -rf "$APP_BUNDLE"
mkdir -p "$APP_BUNDLE/Contents/MacOS" "$APP_BUNDLE/Contents/Resources"

cp "$BIN" "$APP_BUNDLE/Contents/MacOS/$EXECUTABLE"
cp "Resources/Info.plist" "$APP_BUNDLE/Contents/Info.plist"
printf 'APPL????' > "$APP_BUNDLE/Contents/PkgInfo"

codesign --force --sign - --identifier "$BUNDLE_ID" "$APP_BUNDLE"
codesign --verify --deep --strict "$APP_BUNDLE"

echo "Built: $APP_BUNDLE"
echo "CLI:   $APP_BUNDLE/Contents/MacOS/$EXECUTABLE"
