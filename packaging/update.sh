#!/bin/sh
# Build Hair.app, quit the running copy, replace the installed one, and start it again
# if it was running. Install folder: $APPS (default ~/Applications).
set -eu
cd "$(dirname "$0")/.."

APPS="${APPS:-$HOME/Applications}"
DEST="$APPS/Hair.app"
ID=computer.jim.hair
RUNNING="/Hair.app/Contents/MacOS/hair"  # matches the installed copy and dist/

packaging/build.sh   # the old version keeps running meanwhile

was_running=no
if pgrep -f "$RUNNING" >/dev/null; then
    was_running=yes
    echo "Quitting the running Hair..."
    osascript -e "tell application id \"$ID\" to quit" >/dev/null 2>&1 || true  # only when running: telling a closed app to quit would launch it
    for _ in $(seq 1 20); do
        pgrep -f "$RUNNING" >/dev/null || break
        sleep 0.5
    done
    if pgrep -f "$RUNNING" >/dev/null; then
        echo "Still running after 10 s, terminating it."
        pkill -TERM -f "$RUNNING" || true
        sleep 1
    fi
fi

mkdir -p "$APPS"
rm -rf "$DEST.new"
ditto dist/Hair.app "$DEST.new"   # ditto keeps symlinks and the signature intact
rm -rf "$DEST"
mv "$DEST.new" "$DEST"
echo "Installed $DEST"

if [ "$was_running" = yes ]; then
    open "$DEST"
    echo "Started the new version."
else
    echo "Open it with: open \"$DEST\""
fi
