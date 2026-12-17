"""CUDA DLL search path setup for Windows (pip-installed nvidia-* wheels)."""

import os
import site
import sys
from pathlib import Path

_added: set[str] = set()


def _site_dirs() -> list[str]:
    dirs = list(site.getsitepackages())
    user = site.getusersitepackages()
    if user:
        dirs.append(user)
    return dirs


def ensure_cuda_dlls() -> None:
    """Register every site-packages/nvidia/*/bin folder. Idempotent; no-op if none exist."""
    if sys.platform != "win32":
        return
    for base in _site_dirs():
        for bin_dir in sorted(Path(base, "nvidia").glob("*/bin")):
            key = str(bin_dir)
            if bin_dir.is_dir() and key not in _added:
                os.add_dll_directory(key)
                _added.add(key)
