#!/usr/bin/env bash
# Push the ExecuTorch Llama model + tokenizer to the app's external files dir.
#
# The .pte is ~1.1 GB, so it cannot live in the APK. The advisory pipeline
# falls back to the deterministic template until these files are present.
set -euo pipefail

PACKAGE="${PACKAGE:-com.pharmavision.inspector}"
SRC="${TABLET_MODELS:-$HOME/tablet-data/models/llama32-1b}"
DEST="/sdcard/Android/data/$PACKAGE/files/models/llama32-1b"

if ! command -v adb >/dev/null 2>&1; then
  echo "adb not found. Install Android SDK Platform-Tools and add it to PATH." >&2
  exit 1
fi

# env.example.sh sets TABLET_MODELS to the parent models/ folder; accept both.
if ! find "$SRC" -maxdepth 1 -name '*.pte' 2>/dev/null | grep -q . && [ -d "$SRC/llama32-1b" ]; then
  SRC="$SRC/llama32-1b"
fi

PTE="$(find "$SRC" -maxdepth 1 -name '*.pte' | head -1 || true)"
TOKENIZER=""
for candidate in "$SRC/tokenizer.model" "$SRC/tokenizer.bin"; do
  if [ -f "$candidate" ]; then TOKENIZER="$candidate"; break; fi
done

if [ -z "$PTE" ] || [ -z "$TOKENIZER" ]; then
  echo "Missing model files in $SRC (need one .pte and tokenizer.model)." >&2
  echo "Set TABLET_MODELS to the folder that contains them." >&2
  exit 1
fi

echo "Pushing $(basename "$PTE") ($(du -h "$PTE" | cut -f1))..."
adb shell mkdir -p "$DEST"
adb push "$PTE" "$DEST/"
adb push "$TOKENIZER" "$DEST/"
adb shell ls -lh "$DEST"
echo "Done. Relaunch the app; the status chip should change from 'Template mode' to 'Llama ready'."
