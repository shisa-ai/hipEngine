"""Run the Flash service startup through slot selection without uploading the model."""
from contextlib import closing
from types import SimpleNamespace

import pytest

from hipengine import LLM
from hipengine.generation import nemochonk
from hipengine.llm import ResidentPreparationError, _candidate_budget_owner
from tests._nemochonk_gguf_tiny import write_tiny_mtp_gguf, write_tiny_nemochonk_gguf


def test_flash_publishes_the_budgeted_width_to_the_resident_runner(tmp_path, monkeypatch):
    # Leave 128 MiB for the tiny checkpoint, cache and rollback after the
    # service reserves. A third slot would not fit with the minimum window.
    model = write_tiny_nemochonk_gguf(tmp_path / "model", context_length=131072)
    write_tiny_mtp_gguf(tmp_path / "tiny-MTP" / "head.gguf")
    monkeypatch.delenv("HIPENGINE_NEMOCHONK_FP8", raising=False)
    monkeypatch.delenv("HIPENGINE_MAX_ACTIVE_REQUESTS", raising=False)
    monkeypatch.setattr(LLM, "_resolve_backend", lambda self: "hip_gfx1151")
    runtime = SimpleNamespace(mem_get_info=lambda: (32 << 30, 32 << 30))
    monkeypatch.setattr(nemochonk, "get_hip_runtime", lambda: runtime)
    monkeypatch.setattr(nemochonk, "available_host_bytes", lambda: (21 << 29) + (128 << 20))
    monkeypatch.setattr(nemochonk.NemochonkResidentModelRunner, "prepare", lambda self: None)
    with closing(LLM(str(model))) as llm:
        service = llm._get_text_generator()
        generator = _candidate_budget_owner(service)
        assert service.resident_capacity == generator.resident_capacity == generator._resident_model_runner.capacity == 2
        assert llm.server_mtp_batch_max_active_requests == 2
        assert 8192 <= generator.context_length < 131072
        assert generator._weights is None
    monkeypatch.setenv("HIPENGINE_MAX_ACTIVE_REQUESTS", "3")
    with closing(LLM(str(model))) as llm, pytest.raises(ResidentPreparationError, match="cannot fit 8192"):
        llm._get_text_generator()
    with closing(LLM(str(model), max_active_requests=1)) as llm:
        service = llm._get_text_generator()
        generator = _candidate_budget_owner(service)
        assert service.resident_capacity == generator.resident_capacity == generator._resident_model_runner.capacity == 1
        assert llm.server_mtp_batch_max_active_requests == 1
