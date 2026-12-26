#!/usr/bin/env python3
"""Real-checkpoint NemoChonk resident MTP edge-case parity smoke.

Runs eight concurrent resident requests covering greedy, sampled,
processed-argmax penalties/suppression, stop token, EOS and mixed sampling
modes, comparing speculative MTP outputs to serial AR token-for-token.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from hipengine.generation.engine_loop import EngineLoopConfig, SubmitPollTextGenerator
from hipengine.generation.nemochonk import NemochonkGenerator
from hipengine.generation.registry import GenerationRequest
from hipengine.loading.safetensors import load_weight_index
from hipengine.models.nemochonk import NEMOCHONK

_PROMPTS = (
    "The capital of France is",
    "In the beginning, the universe was",
    "Write a Python function to sort a list.",
    "The quick brown fox jumps over the lazy dog.",
    "Photosynthesis converts sunlight into energy.",
    "A train leaves Paris at noon for Lyon.",
    "The Roman Empire lasted many centuries.",
    "Sourdough bread needs flour, water and salt.",
)


def _default_model_path() -> Path | None:
    hf_home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    root = hf_home / "hub" / "models--mistralai--NemoChonk-Nano-95B-A7B-Preview" / "snapshots"
    if not root.is_dir():
        return None
    candidates = [path for path in root.iterdir() if path.is_dir()]
    return max(candidates, key=lambda path: path.stat().st_mtime) if candidates else None


def run(model_path: Path, *, backend: str = "hip_gfx1151") -> dict[str, Any]:
    index = load_weight_index(model_path)
    generator = NemochonkGenerator(
        model_path=model_path,
        weight_index=index,
        model_plugin=NEMOCHONK,
        backend=backend,
        context_length=1024,
    )
    adapter = SubmitPollTextGenerator(
        generator,
        capacity=8,
        config=EngineLoopConfig(
            max_active_requests=8,
            max_prefill_chunk_tokens=512,
            prefill_decode_policy="protect_ttft",
        ),
    )
    try:
        tokenizer = generator.tokenizer
        prompts = tuple(
            tuple(int(token) for token in tokenizer.encode_special(text))
            for text in _PROMPTS
        )

        def request(row: int, **overrides: Any) -> GenerationRequest:
            values: dict[str, Any] = {
                "prompts": (prompts[row],),
                "max_tokens": 8,
                "temperature": 0.0,
                "top_p": 1.0,
                "ignore_eos": True,
            }
            values.update(overrides)
            return GenerationRequest(**values)

        stop_token = int(
            adapter.generate_detailed(request(5))[0].generated_token_ids[2]
        )
        eos_token = int(
            adapter.generate_detailed(request(6))[0].generated_token_ids[2]
        )
        requests = (
            request(0),
            request(1, temperature=0.8, top_p=0.95, seed=123),
            request(
                2,
                temperature=0.7,
                top_p=0.9,
                top_k=20,
                min_p=0.05,
                seed=7,
            ),
            request(
                3,
                repetition_penalty=1.15,
                presence_penalty=0.2,
                frequency_penalty=0.1,
            ),
            request(4, suppress_token_ids=(10,)),
            request(5, stop_token_ids=(stop_token,)),
            request(6, eos_token_id=eos_token, ignore_eos=False),
            request(7, temperature=0.6, top_p=0.95, seed=11),
        )
        expected = [
            adapter.generate_detailed(req)[0] for req in requests
        ]
        submissions = [
            adapter.submit_speculative_detailed(req) for req in requests
        ]
        ticks = 0
        while not all(adapter.generation_complete(s) for s in submissions):
            adapter.poll(max_ticks=1)
            ticks += 1
            if ticks > 2000:
                raise RuntimeError("resident NemoChonk MTP edge batch stalled")
        actual = [adapter.take_result(s)[0] for s in submissions]
        for index, (want, got) in enumerate(zip(expected, actual, strict=True)):
            if got.generated_token_ids != want.generated_token_ids:
                raise RuntimeError(f"AR/MTP edge parity mismatch at row {index}")
            if got.text != want.text:
                raise RuntimeError(f"AR/MTP edge text mismatch at row {index}")
            if got.finish_details.reason != want.finish_details.reason:
                raise RuntimeError(f"AR/MTP finish reason mismatch at row {index}")
        return {
            "schema": "hipengine.nemochonk.mtp_edge_smoke.v1",
            "rows": len(actual),
            "finish_reasons": [
                got.finish_details.reason for got in actual
            ],
            "sampler_modes": [
                got.telemetry.decode_state.sampler_mode for got in actual
            ],
            "cycles": [
                got.telemetry.diagnostics["specdec2_mtp2"]["cycles"]
                for got in actual
            ],
            "tokens_match": True,
        }
    finally:
        adapter.close()
        generator.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", help="NemoChonk snapshot path (default: HF cache snapshot)")
    parser.add_argument("--backend", default="hip_gfx1151")
    args = parser.parse_args()
    model_path = Path(args.model).resolve() if args.model else _default_model_path()
    if model_path is None or not model_path.is_dir():
        raise SystemExit("NemoChonk snapshot not found; pass --model")
    print(json.dumps(run(model_path, backend=args.backend), indent=2))


if __name__ == "__main__":
    main()
