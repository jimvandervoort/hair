#!/bin/sh
# Build dist/Hair.app. Run from anywhere.
set -eu
cd "$(dirname "$0")/.."
for m in pose_landmarker_full hand_landmarker; do
    [ -f "models/$m.task" ] || { echo "models/$m.task is missing: see Setup in the README" >&2; exit 1; }
done
uv run --group build pyinstaller --noconfirm --clean --distpath dist --workpath build packaging/hair.spec
echo "Built dist/Hair.app"
