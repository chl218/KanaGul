import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

_UV = "uv.exe" if os.name == "nt" else "uv"


def find_uv() -> str:
    """uv on PATH, else the WinGet install, else next to the Python running the tests.

    The audit is a security gate, so a missing uv fails the test instead of skipping it.
    """
    found = shutil.which("uv")
    if found:
        return found
    local = os.environ.get("LOCALAPPDATA")
    if local:
        for candidate in sorted((Path(local) / "Microsoft" / "WinGet" / "Packages").glob("astral-sh.uv_*/" + _UV)):
            return str(candidate)
    beside = Path(sys.executable).parent / _UV
    if beside.is_file():
        return str(beside)
    pytest.fail("uv not found (not on PATH, not in the WinGet packages, not next to python); "
                "install uv or put it on PATH: the dependency audit must run")  # fmt: skip


def test_find_uv_falls_back_to_winget(monkeypatch, tmp_path):
    exe = tmp_path / "Microsoft" / "WinGet" / "Packages" / "astral-sh.uv_Microsoft.Winget.Source_x" / _UV
    exe.parent.mkdir(parents=True)
    exe.write_bytes(b"")
    monkeypatch.setattr(shutil, "which", lambda name: None)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    assert find_uv() == str(exe)


def test_find_uv_falls_back_to_next_to_python(monkeypatch, tmp_path):
    (tmp_path / _UV).write_bytes(b"")
    monkeypatch.setattr(shutil, "which", lambda name: None)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "none"))
    monkeypatch.setattr(sys, "executable", str(tmp_path / "python.exe"))
    assert find_uv() == str(tmp_path / _UV)


def test_find_uv_fails_clearly_when_missing(monkeypatch, tmp_path):
    monkeypatch.setattr(shutil, "which", lambda name: None)
    monkeypatch.delenv("LOCALAPPDATA", raising=False)
    monkeypatch.setattr(sys, "executable", str(tmp_path / "python.exe"))
    with pytest.raises(pytest.fail.Exception, match="uv not found"):
        find_uv()


@pytest.mark.network
def test_pip_audit_is_clean(tmp_path):
    """Audit the locked dependency set. Sends package names and versions to the vulnerability database.

    `pip-audit --strict` on the environment errors on packages that are not on PyPI
    (kanagul itself and the +cuXXX local versions of torch), so the locked set is exported
    without the project and with the local suffixes stripped (torch 2.13.0+cu126 is audited
    as 2.13.0). Nothing is ignored: every finding fails the test.
    """
    uv = find_uv()
    export = subprocess.run(
        [uv, "export", "--frozen", "--no-hashes", "--no-emit-project", "--format", "requirements-txt"],
        capture_output=True, text=True, check=True,
    )  # fmt: skip
    requirements = tmp_path / "requirements.txt"
    requirements.write_text(re.sub(r"\+cu\d+", "", export.stdout), encoding="utf-8")
    proc = subprocess.run(
        [uv, "run", "pip-audit", "--strict", "--no-deps", "--disable-pip", "-r", str(requirements)],
        capture_output=True, text=True,
    )  # fmt: skip
    assert proc.returncode == 0, proc.stdout + proc.stderr
