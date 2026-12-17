import subprocess

import pytest

pytestmark = pytest.mark.network


def test_pip_audit_is_clean():
    """Sends dependency names and versions to the vulnerability database."""
    proc = subprocess.run(["uv", "run", "pip-audit", "--strict"], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout + proc.stderr
