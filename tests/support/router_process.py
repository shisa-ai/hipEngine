"""Run the real router and real worker servers over a fake engine and fake GPUs.

``python -m tests.support.router_process serve ...`` is ``hipengine serve`` whose
workers are ``python -m tests.support.router_process worker ...``. The model
name selects how the fake engine behaves.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def _serve(argv: list[str]) -> int:
    import hipengine.router.cli as router_cli
    import hipengine.router.worker as router_worker
    from hipengine.router.gpus import GpuSet

    count = int(os.environ["FAKE_GPUS"])
    router_cli.usable_gpus = lambda: GpuSet(tuple(range(count)), selects=count > 1)
    router_worker._worker_command = lambda: [
        sys.executable, "-P", "-m", "tests.support.router_process", "worker",
    ]
    return router_cli.serve(argv)


def _worker(argv: list[str]) -> int:
    import atexit

    import hipengine.server.api as api
    from hipengine.generation import GenerationOutput
    from hipengine.server.__main__ import main
    from tests.support.server_api_fakes import FakeLLM

    journal = Path(os.environ["FAKE_JOURNAL"])

    def note(text: str) -> None:
        with journal.open("a", encoding="utf-8") as stream:
            stream.write(text + "\n")

    # Stands for what waits for the GPU at exit; a signal that kills skips it.
    atexit.register(note, "exit handlers ran")

    class Engine(FakeLLM):
        def __init__(self, model: str, **options) -> None:
            super().__init__(**options)
            self.name = Path(model).name
            note(f"load {self.name} gpu={os.environ.get('HIP_VISIBLE_DEVICES')}")
            if "slowload" in self.name:
                time.sleep(3)
            if "broken" in self.name:
                raise ValueError("weights are damaged")

        def prepare(self, **options):
            if "endless" in self.name:
                note(f"prepare {self.name}")
                time.sleep(60)
            return super().prepare(**options)

        def close(self) -> None:
            note(f"close {self.name}")

        def generate_detailed(self, prompts, sampling_params):
            return [GenerationOutput(text="hello") for _ in prompts]

        def stream(self, prompt, sampling_params):
            if "crash" in str(prompt):
                yield "partial"
                time.sleep(0.2)
                os._exit(9)
            if "long" not in str(prompt):
                yield from ("hel", "lo")
                return
            count = 0
            try:
                for count in range(200):
                    yield "tick "
                    time.sleep(0.05)
            finally:
                note(f"stream-end {self.name} {count}")

    api.LLM = lambda model, **options: Engine(model, **options)
    return main(argv)


if __name__ == "__main__":
    command, *arguments = sys.argv[1:]
    raise SystemExit({"serve": _serve, "worker": _worker}[command](arguments))
