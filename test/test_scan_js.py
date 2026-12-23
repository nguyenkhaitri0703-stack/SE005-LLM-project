import shutil
import subprocess
from pathlib import Path

import pytest


@pytest.mark.skipif(not shutil.which("node"), reason="needs Node.js")
def test_scan_logic():
    script = Path(__file__).parent / "scan.test.js"
    run = subprocess.run(["node", "--test", str(script)], capture_output=True, text=True, encoding="utf-8")
    assert run.returncode == 0, run.stdout + run.stderr
