# PyInstaller spec for Hair.app. Build with packaging/build.sh.
#
# CODESIGN_IDENTITY (optional): a signing identity, e.g. "Apple Development: ...".
# Without one the bundle is ad-hoc signed, and macOS asks for camera access again
# after every rebuild, because an ad-hoc signature changes with each build.
import os
import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_dynamic_libs

sys.path.insert(0, str(Path(SPECPATH).parent / "src"))
from hair.version import git_info  # the same lookup the app uses when run from the repo

BUILD = git_info(Path(SPECPATH).parent)  # {} without git

ROOT = Path(SPECPATH).parent
MODELS = ["pose_landmarker_full.task", "hand_landmarker.task"]

a = Analysis(
    [str(ROOT / "packaging" / "entry.py")],
    pathex=[str(ROOT / "src")],
    datas=[(str(ROOT / "models" / m), "models") for m in MODELS] + [(str(ROOT / "src/hair/stats.html"), "hair")],
    # mediapipe loads libmediapipe.dylib from the package mediapipe.tasks.c at runtime
    # (importlib.resources + ctypes), which the import analysis can't see.
    binaries=collect_dynamic_libs("mediapipe"),
    hiddenimports=["mediapipe.tasks.c"],
    excludes=["tkinter", "matplotlib"]  # matplotlib: stubbed in entry.py,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    exclude_binaries=True,
    name="hair",
    console=False,
    codesign_identity=os.environ.get("CODESIGN_IDENTITY") or None,
)
coll = COLLECT(exe, a.binaries, a.datas, name="hair")
app = BUNDLE(
    coll,
    name="Hair.app",
    bundle_identifier="computer.jim.hair",
    version="0.1.0",
    info_plist={
        "CFBundleName": "Hair",
        "CFBundleDisplayName": "Hair",
        # Where the app stores events: the repo's data/, so `uv run hair` and the app share one store.
        # Override at run time with HAIR_DATA.
        "HairDataDir": str(ROOT / "data"),
        # Which commit this was built from; stored with each detection version so changes can be traced.
        "HairGit": BUILD.get("git", ""),
        "HairGitDirty": BUILD.get("dirty", False),
        "HairGitSubject": BUILD.get("subject", ""),
        "LSUIElement": True,  # menu-bar app: no Dock icon, no app menu
        "NSHighResolutionCapable": True,
        "NSCameraUsageDescription": (
            "Hair watches the camera to notice when you pull your hair. "
            "Frames are analysed on this Mac and discarded right away."
        ),
    },
)
