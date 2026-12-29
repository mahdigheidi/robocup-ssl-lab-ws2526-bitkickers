"""python -m team_control ends when its team process ends, so that a mistake is noticed at once."""

import subprocess
import sys

from team_control.network.ports import MAX_MATCH


def test_a_wrong_argument_ends_everything():
    command = [
        sys.executable,
        "-m",
        "team_control",
        "127.0.0.1",
        "--match",
        str(MAX_MATCH),
        "--wrong",
    ]
    done = subprocess.run(command, capture_output=True, text=True, timeout=60)
    assert done.returncode == 2
    assert "unrecognized arguments: --wrong" in done.stderr
