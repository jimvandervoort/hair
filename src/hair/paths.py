"""Where files live: next to the repo in development, inside the bundle when packaged."""

import os
import plistlib
import sys
from pathlib import Path

FROZEN = getattr(sys, "frozen", False)  # True inside the PyInstaller .app

# Models are bundled as data files; in development they sit in the repo.
RESOURCES = Path(sys._MEIPASS) if FROZEN else Path(__file__).resolve().parents[2]
MODELS = RESOURCES / "models"


def _bundled_data_dir() -> Path:
    """The packaged app can't keep data in its bundle: use the folder baked into
    Info.plist at build time (the repo's data/, shared with the CLI), else Application Support."""
    try:
        info = plistlib.loads((Path(sys.executable).parents[1] / "Info.plist").read_bytes())
        if info.get("HairDataDir"):
            return Path(info["HairDataDir"])
    except (OSError, ValueError):
        pass
    return Path.home() / "Library/Application Support/hair"


if "HAIR_DATA" in os.environ:
    DATA_DIR = Path(os.environ["HAIR_DATA"])
elif FROZEN:
    DATA_DIR = _bundled_data_dir()
else:
    DATA_DIR = RESOURCES / "data"
