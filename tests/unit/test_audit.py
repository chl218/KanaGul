import re
import subprocess

import pytest

pytestmark = pytest.mark.network


def test_pip_audit_is_clean(tmp_path):
    """Audit the locked dependency set. Sends package names and versions to the vulnerability database.

    `pip-audit --strict` on the environment errors on packages that are not on PyPI
    (kanagul itself and the +cuXXX local versions of torch), so the locked set is exported
    without the project and with the local suffixes stripped (torch 2.13.0+cu126 is audited
    as 2.13.0). Nothing is ignored: every finding fails the test.
    """
    export = subprocess.run(
        ["uv", "export", "--frozen", "--no-hashes", "--no-emit-project", "--format", "requirements-txt"],
        capture_output=True, text=True, check=True,
    )  # fmt: skip
    requirements = tmp_path / "requirements.txt"
    requirements.write_text(re.sub(r"\+cu\d+", "", export.stdout), encoding="utf-8")
    proc = subprocess.run(
        ["uv", "run", "pip-audit", "--strict", "--no-deps", "--disable-pip", "-r", str(requirements)],
        capture_output=True, text=True,
    )  # fmt: skip
    assert proc.returncode == 0, proc.stdout + proc.stderr
