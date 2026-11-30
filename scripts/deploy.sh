#!/usr/bin/env bash
# One-command deployment to the inspection tablet.
#
#   1. checks adb and exactly one authorised device
#   2. installs the debug APK
#   3. pre-grants CAMERA
#   4. pushes the Llama .pte + tokenizer when TABLET_MODELS is populated
#   5. launches the app
#
# Usage:
#   ./scripts/deploy.sh
#   TABLET_MODELS="$HOME/tablet-data/models/llama32-1b" ./scripts/deploy.sh
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
APK="$ROOT/android/app/build/outputs/apk/debug/app-debug.apk"
PACKAGE="com.pharmavision.inspector"
ACTIVITY="$PACKAGE/.MainActivity"

# Locate adb: PATH first, then the SDK this project installs.
if ! command -v adb >/dev/null 2>&1; then
  for candidate in \
    "${TABLET_ANDROID_SDK:-}" \
    "$HOME/tablet-data/android-sdk"; do
    if [ -n "$candidate" ] && [ -x "$candidate/platform-tools/adb" ]; then
      export PATH="$candidate/platform-tools:$PATH"
      break
    fi
  done
fi
if ! command -v adb >/dev/null 2>&1; then
  echo "adb not found. Install Android SDK Platform-Tools or set TABLET_ANDROID_SDK." >&2
  exit 1
fi

if [ ! -f "$APK" ]; then
  echo "APK not found at $APK. Run scripts/build_android.sh first." >&2
  exit 1
fi

# Require exactly one device in the "device" state.
DEVICES="$(adb devices | awk 'NR>1 && NF>=2 && $2=="device"{print $1}')"
COUNT="$(printf '%s\n' "$DEVICES" | grep -c . || true)"
if [ "$COUNT" -eq 0 ]; then
  echo "No authorised device. Connect the tablet, enable USB debugging," >&2
  echo "and accept the RSA prompt. Current state:" >&2
  adb devices >&2
  exit 1
fi
if [ "$COUNT" -gt 1 ]; then
  echo "More than one device attached; set ANDROID_SERIAL to choose:" >&2
  printf '  %s\n' $DEVICES >&2
  exit 1
fi
SERIAL="$(printf '%s\n' "$DEVICES" | head -1)"

echo "Installing $(du -h "$APK" | cut -f1) APK on $SERIAL..."
adb install -r "$APK"

# CAMERA is a runtime permission; grant it so the first launch is frictionless.
adb shell pm grant "$PACKAGE" android.permission.CAMERA 2>/dev/null || \
  echo "Note: could not pre-grant CAMERA; accept the prompt on the tablet."

# Optional advisory model payload.
MODELS="${TABLET_MODELS:-$HOME/tablet-data/models/llama32-1b}"
# env.example.sh sets TABLET_MODELS to the parent models/ folder; accept both.
if [ -d "$MODELS/llama32-1b" ]; then MODELS="$MODELS/llama32-1b"; fi
if find "$MODELS" -maxdepth 1 -name '*.pte' | grep -q . 2>/dev/null; then
  TABLET_MODELS="$MODELS" "$ROOT/scripts/push_models.sh"
else
  echo "No .pte found in $MODELS."
  echo "Continuing in template mode; push later with scripts/push_models.sh."
fi

echo "Launching $ACTIVITY..."
adb shell am start -n "$ACTIVITY"

cat <<'EOF'

Deployed. Smoke test:
  - the status chip should read "Llama ready" (or "Template mode" if the .pte was skipped)
  - place a pill in the cradle and tap "Capture & Inspect"
  - confirm verdict, severity, heatmap, and the history row
Logs:
  adb logcat -s PharmaVision:V
EOF
