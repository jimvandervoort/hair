"""Identify which detection logic produced an event.

The id is a hash of what decides "pulling or not": the bytecode of the rule
functions, their constants, the thresholds in use and the model files. It is
computed from bytecode instead of source so it also works inside the packaged
app, and so comments, docstrings and renamed local variables don't count as a
change. (Bytecode differs between Python minor versions, so a Python upgrade
shows up as a change too.)

The git commit is recorded next to it for humans, but it is not the id: the
working tree is often dirty while tuning.
"""

import hashlib
import plistlib
import subprocess
import sys
import types
from pathlib import Path

from .paths import FROZEN, RESOURCES

CO_NEWLOCALS = 0x2  # set for functions, whose first constant is the docstring


def _feed(h, obj):
    if isinstance(obj, types.CodeType):
        h.update(b"code")
        h.update(obj.co_code)
        h.update(repr(obj.co_names).encode())
        consts = obj.co_consts
        if obj.co_flags & CO_NEWLOCALS and consts and (consts[0] is None or isinstance(consts[0], str)):
            consts = consts[1:]  # the docstring slot: None when there is none
        for c in consts:
            _feed(h, c)
    elif isinstance(obj, types.FunctionType):
        _feed(h, obj.__code__)
        _feed(h, obj.__defaults__)
    elif isinstance(obj, (tuple, list)):
        h.update(b"seq%d" % len(obj))
        for x in obj:
            _feed(h, x)
    elif isinstance(obj, (set, frozenset)):
        _feed(h, sorted(obj, key=repr))
    elif isinstance(obj, dict):
        _feed(h, sorted(obj.items(), key=lambda kv: repr(kv[0])))
    else:
        h.update(repr(obj).encode())


def digest(*parts) -> str:
    """Short hash of functions (by bytecode), plain values and files (by content)."""
    h = hashlib.sha256()
    for p in parts:
        if isinstance(p, Path):
            h.update(p.name.encode())
            h.update(p.read_bytes())
        else:
            _feed(h, p)
    return h.hexdigest()[:8]


def build_info() -> dict:
    """{"git": short commit, "dirty": bool, "subject": commit subject}, or {} if unknown.

    The packaged app has it baked into Info.plist by the build; in development it asks git.
    """
    if FROZEN:
        try:
            info = plistlib.loads((Path(sys.executable).parents[1] / "Info.plist").read_bytes())
        except (OSError, ValueError):
            return {}
        if not info.get("HairGit"):
            return {}
        return {"git": info["HairGit"], "dirty": bool(info.get("HairGitDirty")), "subject": info.get("HairGitSubject", "")}
    return git_info(RESOURCES)


def git_info(repo: Path) -> dict:
    def git(*args):
        return subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, timeout=5, check=True).stdout.strip()

    try:
        return {
            "git": git("rev-parse", "--short", "HEAD"),
            "dirty": bool(git("status", "--porcelain", "--", "src")),
            "subject": git("log", "-1", "--format=%s"),
        }
    except (OSError, subprocess.SubprocessError):
        return {}
