"""Opt-in, process-local bad/control paths for collector tests, never dispatch policy.

The context must surround PhaseWindows so mutated work stays inside measured
owner ranges. No mutation is installed outside explicit analysis invocations.
"""
from __future__ import annotations

import copy
import ctypes
from contextlib import AbstractContextManager
from types import MethodType

MUTATIONS = ("none", "serial_rows", "intermediate_roundtrip", "required_output", "warm_allocation")


class DiagnosticMutation(AbstractContextManager):
    def __init__(self, runner, kind="none", marker=None):
        if kind not in MUTATIONS:
            raise ValueError(f"unknown diagnostic mutation: {kind}")
        self.runner, self.kind, self.marker = runner, kind, marker
        self.installed = False

    def __enter__(self):
        if self.kind == "none":
            return self
        self.had = "_step_native_rows" in vars(self.runner)
        self.prior = vars(self.runner).get("_step_native_rows")
        original = self.runner._step_native_rows

        def wrapped(owner, rows, **kwargs):
            if self.kind == "serial_rows":
                manifests = []
                for row in rows:
                    # The complete WorkItem names all rows; let the existing
                    # owner construct a one-row item for this diagnostic call.
                    original([row], **{k: v for k, v in kwargs.items() if k != "work"})
                    manifests.append(copy.deepcopy(owner._last_execution_manifest))
                owner._last_execution_manifest = {"mode": "diagnostic_serial_rows",
                                                  "active_rows": len(rows), "children": manifests}
                return None
            result = original(rows, **kwargs)
            from hipengine.core import memory
            if self.kind == "warm_allocation":
                buffer = memory.malloc(4096)
                try:
                    pass
                finally:
                    memory.free(buffer)
            else:
                # Copy an actual model intermediate, not an unrelated test
                # buffer. Preserve its exact bytes. The control copies it only
                # out as an explicitly requested diagnostic output.
                session = getattr(owner, "_resident_batch_owner", None)
                if session is None:
                    session = rows[0].slot.session
                buffer = session._logits_buf
                host = ctypes.create_string_buffer(buffer.nbytes)
                role = "required_output" if self.kind == "required_output" else "intermediate"
                if self.marker:
                    self.marker.push(f"perflint.copy:{role}:{buffer.nbytes}")
                try:
                    memory.copy_device_to_host(ctypes.addressof(host), buffer, runtime=session.runtime)
                    if role == "intermediate":
                        memory.copy_host_to_device(buffer, ctypes.addressof(host), runtime=session.runtime)
                finally:
                    if self.marker:
                        self.marker.pop()
            return result

        self.runner._step_native_rows = MethodType(wrapped, self.runner)
        self.installed = True
        return self

    def __exit__(self, *exc):
        if self.installed:
            if self.had:
                self.runner._step_native_rows = self.prior
            else:
                del self.runner._step_native_rows
            self.installed = False
