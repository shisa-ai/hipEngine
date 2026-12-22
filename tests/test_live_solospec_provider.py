"""Live LLM and server route checks for the explicit SoloSpec provider."""

from __future__ import annotations

import ctypes
import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

MODEL = Path("/models/gguf/cross-182329/dense/Qwen3.8-27B-Q4_K_M.gguf")
ADAPTER = Path("/models/solospec/Qwen3.8-27B-SoloSpec")


def _require_hip_arch() -> str:
    try:
        ctypes.CDLL("libamdhip64.so")
    except OSError:
        pytest.skip("HIP runtime is not available")
    from hipengine.kernels.backends import (
        HIP_TARGET_ARCH_BACKEND,
        detect_hip_target_arches,
    )

    for arch in detect_hip_target_arches():
        if arch in HIP_TARGET_ARCH_BACKEND:
            return arch
    pytest.skip("no supported HIP target arch detected")


@pytest.mark.skipif(
    not (MODEL.is_file() and ADAPTER.is_dir()),
    reason="real Qwen3.8-27B GGUF and SoloSpec adapter not present",
)
def test_solospec_provider_llm_and_server_route_selection() -> None:
    arch = _require_hip_arch()
    os.environ.setdefault("HIPENGINE_HIP_ARCH", arch)
    from hipengine import LLM, SamplingParams
    from hipengine.generation.qwen35_gguf_solospec import (
        QWEN35_SOLOSPEC_EXECUTION_PATH,
    )
    from hipengine.server import ServerConfig, create_app

    llm = LLM(
        str(MODEL),
        backend="hip_gfx1151",
        quant="gguf_q4_k_m",
        speculative_provider="solospec",
        draft_model=str(ADAPTER),
        max_sequence_length=256,
        max_active_requests=1,
    )
    try:
        capabilities = llm.speculative_capabilities
        assert capabilities["provider"] == "solospec"
        assert capabilities["policy"] == "explicit_attach"
        assert capabilities["execution_path"] == QWEN35_SOLOSPEC_EXECUTION_PATH
        assert capabilities["block_width"] == 32
        assert capabilities["exactness_mode"] == "target_corrected_greedy"
        assert capabilities["sampling"] == "greedy_only"

        prompt = "Explain why the sky is blue in one sentence."
        params = SamplingParams(temperature=0.0, max_tokens=16, ignore_eos=True)
        ar = llm.generate_detailed([prompt], params)[0]
        assert len(ar.generated_token_ids) == 16
        assert not ar.telemetry.decode_state.execution_path.startswith(
            "qwen35_gguf_solospec_"
        )

        speculative = llm.generate_speculative_detailed([prompt], params)[0]
        assert speculative.generated_token_ids == ar.generated_token_ids
        assert (
            speculative.telemetry.decode_state.execution_path
            == QWEN35_SOLOSPEC_EXECUTION_PATH
        )
        diagnostics = speculative.telemetry.diagnostics
        assert diagnostics["draft_forwards"] > 0
        assert diagnostics["target_session_reused"] is False
        print(
            f"solospec provider: path={speculative.telemetry.decode_state.execution_path} "
            f"tokens={len(speculative.generated_token_ids)} "
            f"draft_forwards={diagnostics['draft_forwards']} "
            f"mean_acceptance={diagnostics['mean_acceptance']:.4f} "
            f"reused={diagnostics['target_session_reused']}"
        )

        reused = llm.generate_speculative_detailed([prompt], params)[0]
        assert reused.generated_token_ids == ar.generated_token_ids
        assert reused.telemetry.diagnostics["target_session_reused"] is True

        chunks = list(llm.stream_speculative_detailed(prompt, params))
        assert "".join(chunk.text for chunk in chunks) == speculative.text
        assert chunks[-1].generated_token_ids == ar.generated_token_ids
        assert chunks[-1].finish_details is not None

        config = ServerConfig(
            model=str(MODEL),
            backend="hip_gfx1151",
            quant="gguf_q4_k_m",
            served_model_name="solospec-live",
            eager_load=False,
            startup_chat_smoke=False,
            startup_scratch_probe=False,
            max_context_tokens=256,
            speculative_provider="solospec",
            draft_model=str(ADAPTER),
            speculative_candidate_budget=32,
        )
        client = TestClient(create_app(config, llm=llm))
        server_caps = client.get("/v1/hipengine/capabilities").json()["sampling"][
            "speculative"
        ]
        assert server_caps["configured"] is True
        assert server_caps["serving_route"] is True
        assert server_caps["configured_provider"] == "solospec"
        assert server_caps["policy"] == "explicit_only"
        assert server_caps["default_enabled"] is False
        assert server_caps["streaming_compatible"] is True
        assert server_caps["candidate_budget"] == 32
        assert server_caps["provider"] == "solospec"
        assert server_caps["execution_path"] == QWEN35_SOLOSPEC_EXECUTION_PATH
        assert server_caps["block_width"] == 32

        base = {
            "model": "solospec-live",
            "prompt": "The capital of France is",
            "max_tokens": 8,
            "temperature": 0.0,
        }
        ar_response = client.post("/v1/completions", json=base)
        speculative_response = client.post(
            "/v1/completions", json={**base, "speculative": True}
        )
        assert ar_response.status_code == 200
        assert speculative_response.status_code == 200
        ar_body = ar_response.json()
        spec_body = speculative_response.json()
        assert ar_body["hipengine"]["generation_shape"]["route"] != "speculative"
        assert spec_body["hipengine"]["generation_shape"]["route"] == "speculative"
        assert (
            spec_body["choices"][0]["text"] == ar_body["choices"][0]["text"]
        )
        print(
            f"solospec server: default_route={ar_body['hipengine']['generation_shape']['route']} "
            f"explicit_route={spec_body['hipengine']['generation_shape']['route']} "
            f"text={spec_body['choices'][0]['text']!r}"
        )

        blocked = client.post(
            "/v1/completions",
            json={**base, "temperature": 0.2, "speculative": True},
        )
        assert blocked.status_code == 400
        assert (
            "temperature"
            in blocked.json()["error"]["hipengine"]["speculative"]["blockers"]
        )
    finally:
        llm.close()
