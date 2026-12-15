"""Real subprocess cleanup used by the test/profile orchestration adapter."""
import os
from pathlib import Path
import sys

import pytest

from hipengine.benchmark.rocprof_cache import _run_monitored, RocprofCacheError


def test_timeout_terminates_descendant_in_process_group(tmp_path):
    child = tmp_path / "child.pid"
    program = (
        "import subprocess,sys,time\n"
        "from pathlib import Path\n"
        "p = subprocess.Popen([sys.executable, '-c', 'import time;time.sleep(60)'])\n"
        "Path(sys.argv[1]).write_text(str(p.pid))\n"
        "time.sleep(60)\n")
    with pytest.raises(RocprofCacheError, match="timed out"):
        _run_monitored([sys.executable, "-c", program, str(child)], cwd=tmp_path,
                       environment=os.environ, stdout_path=tmp_path / "out", stderr_path=tmp_path / "err",
                       timeout_seconds=1)
    pid = int(child.read_text())
    # A terminated orphan may await its OS reaper; a zombie is not running work.
    stat = Path(f"/proc/{pid}/stat")
    assert not stat.exists() or stat.read_text().rsplit(")", 1)[1].split()[0] == "Z"
