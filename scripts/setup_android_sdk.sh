#!/usr/bin/env bash
# One-off: install an Android SDK inside the project for command-line builds.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# The Android tools fail when the SDK path contains spaces, so keep it outside
# the project directory (the project folder is "Default Project").
SDK="${TABLET_ANDROID_SDK:-$HOME/tablet-data/android-sdk}"
TOOLS="$SDK/cmdline-tools"
ZIP="$ROOT/android/.cmdline-tools.zip"

mkdir -p "$TOOLS"
if [ ! -x "$TOOLS/latest/bin/sdkmanager" ]; then
  echo "Downloading command-line tools..."
  curl -fL --retry 3 -o "$ZIP" \
    https://dl.google.com/android/repository/commandlinetools-linux-11076708_latest.zip
  unzip -q -o "$ZIP" -d "$TOOLS"
  rm -rf "$TOOLS/latest"
  mv "$TOOLS/cmdline-tools" "$TOOLS/latest"
  rm -f "$ZIP"
fi

export ANDROID_HOME="$SDK"
export ANDROID_SDK_ROOT="$SDK"
export JAVA_HOME="${JAVA_HOME:-/usr/lib/jvm/java-21-openjdk-amd64}"

yes | "$TOOLS/latest/bin/sdkmanager" --sdk_root="$SDK" --licenses >/dev/null 2>&1 || true

"$TOOLS/latest/bin/sdkmanager" --sdk_root="$SDK" \
  "platform-tools" \
  "platforms;android-37.2" \
  "build-tools;36.0.0"

echo "sdk.dir=$SDK" > "$ROOT/android/local.properties"
echo "SDK ready at $SDK"
