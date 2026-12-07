"""Phát khung giao thức demo trong Node, dùng DOM và WebSocket giả."""
import shutil
import subprocess
from pathlib import Path

import pytest


def test_demo_web_protocol():
    node = shutil.which("node")
    if not node:
        pytest.skip("cần Node để chạy demo-web")
    case = Path(__file__).with_name("demo_web") / "regressions.cjs"
    result = subprocess.run([node, "--test", str(case)], capture_output=True, text=True, timeout=45)
    assert result.returncode == 0, result.stdout + result.stderr
