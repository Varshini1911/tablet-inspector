#!/usr/bin/env bash
# Build the debug APK from the command line.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SDK="${TABLET_ANDROID_SDK:-$HOME/tablet-data/android-sdk}"

if [ ! -d "$SDK/platforms/android-37.2" ]; then
  echo "Android SDK not found at $SDK." >&2
  echo "Run scripts/setup_android_sdk.sh first or set TABLET_ANDROID_SDK." >&2
  exit 1
fi

export ANDROID_HOME="$SDK"
export ANDROID_SDK_ROOT="$SDK"
echo "sdk.dir=$SDK" > "$ROOT/android/local.properties"

cd "$ROOT/android"
./gradlew :app:assembleDebug "$@"
echo
echo "APK: $ROOT/android/app/build/outputs/apk/debug/app-debug.apk"
