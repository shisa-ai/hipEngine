"""The server's speculation modules stand on their own, below the application."""
import subprocess
import sys

import pytest


@pytest.mark.parametrize("module", [
    "errors", "engine_probes", "mtp_accounting", "speculation_routing", "speculation_report",
])
def test_speculation_modules_do_not_load_the_application(module):
    code = (
        f"import sys, hipengine.server.{module}; "
        "sys.exit('hipengine.server.api' in sys.modules or 'torch' in sys.modules)"
    )
    assert subprocess.run([sys.executable, "-c", code], check=False).returncode == 0
