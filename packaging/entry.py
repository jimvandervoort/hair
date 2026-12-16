"""PyInstaller entry point (the package uses relative imports, so it can't be one itself)."""

import sys
import types

# mediapipe.tasks.python.vision imports matplotlib.pyplot at module level, for drawing
# helpers this app never calls. Importing the real one builds a font cache (~14 s) on
# every launch of a bundle, so the spec leaves matplotlib out and this stands in for it.
for name in ("matplotlib", "matplotlib.pyplot"):
    sys.modules.setdefault(name, types.ModuleType(name))

from hair.app import main  # noqa: E402

main()
