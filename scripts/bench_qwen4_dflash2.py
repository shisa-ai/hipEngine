"""Plain and DFlash2 decoding of one Qwen4 GGUF, with the release protocol.

512 prompt tokens and 128 decode steps of each category prompt, one request,
prefix cache off, one warmup and three measured runs. Prefill includes the first
output. The two modes load in turn from the same process.

    python3 scripts/bench_qwen4_dflash2.py --model DIR --context 262144 --output FILE
"""
from __future__ import annotations

import argparse
from contextlib import closing
import ctypes
import json
from pathlib import Path
import statistics
import subprocess
import sys

from hipengine import LLM, SamplingParams
from hipengine.core.memory import memory_stats, reset_memory_stats
from scripts import qwen4exp_canonical_ar_bench as canon


def measure(model, context, draft):
    reset_memory_stats()
    # The drafter is the one the server finds beside the model.
    with closing(LLM(model, max_sequence_length=context, max_active_requests=1, prefix_cache="off",
                     speculative_mtp_serving=None if draft else "off")) as llm:
        generator = llm._get_text_generator()
        provider = getattr(generator._speculative_provider, "provider_name", None)
        assert (provider == "qwen4_exp_dflash2") if draft else provider is None
        assert llm.resolved_execution_profile == "production"
        material = canon._read_prompt_rows(canon.DEFAULT_SOURCE_PROMPTS)
        params = SamplingParams(max_tokens=129, temperature=0, ignore_eos=True, speculative_mtp=draft)
        rows, seen = [], {}
        for visit in range(-1, 3):
            for category in canon.CANONICAL_CATEGORIES:
                text, _ = canon._category_material(material, category)
                ids = canon._exact_case_tokens(generator.tokenizer, category_material=text, target_tokens=512)
                out, = llm.generate_detailed([ids], params)
                tokens = out.generated_token_ids
                assert len(tokens) == 129 and seen.setdefault(category, tokens) == tokens
                diagnostics = out.telemetry.diagnostics
                phases = diagnostics["request_phases"]
                assert phases["complete"] and not phases["cached_prompt_tokens"]
                row = dict(category=category, visit=visit, prompt=canon.token_ids_sha256(ids),
                           output=canon.token_ids_sha256(tokens),
                           prefill_tok_s=512e3 / phases["prefill_wall_ms"],
                           decode_tok_s=128e3 / phases["decode_wall_ms"])
                if draft:
                    spec = diagnostics["specdec2_mtp2"]
                    row.update({key: spec[key] for key in (
                        "cycles", "generated_draft_tokens", "accepted_draft_tokens")})
                rows.append(row)
                print(provider, visit, category, round(row["prefill_tok_s"]), round(row["decode_tok_s"], 1), flush=True)
        result = dict(provider=provider, kv_storage=generator.kv_storage,
                      context=generator.runner.max_sequence_length, manifest=llm.execution_profile_manifest_sha256,
                      peak_allocated_gib=memory_stats()["peak_allocated_bytes"] / 2**30, rows=rows, summary={})
    for name in ("prefill_tok_s", "decode_tok_s"):
        rates = [row[name] for row in rows if row["visit"] >= 0]
        by_category = {c: round(statistics.median(r[name] for r in rows if r["visit"] >= 0 and r["category"] == c), 1)
                       for c in canon.CANONICAL_CATEGORIES}
        result["summary"][name] = dict(median=round(statistics.median(rates), 1), min=round(min(rates), 1),
                                       max=round(max(rates), 1), categories=by_category)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", required=True)
    parser.add_argument("--context", type=int, default=4096)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    git = lambda *a: subprocess.check_output(["git", *a], text=True).strip()
    host = canon._host_metadata()
    host.pop("machine_id", None)
    name = ctypes.create_string_buffer(256)
    ctypes.CDLL("libamdhip64.so").hipDeviceGetName(name, len(name), 0)
    report = dict(command=["scripts/bench_qwen4_dflash2.py", *sys.argv[1:]], commit=git("rev-parse", "HEAD"),
                  dirty=bool(git("status", "--porcelain")), host=host, gpu=name.value.decode(),
                  prompts_sha256=canon.sha256_path(canon.DEFAULT_SOURCE_PROMPTS),
                  protocol="512 prompt tokens, 128 decode steps, 4 categories, 1 warmup + 3 runs, medians",
                  plain=measure(args.model, args.context, False), drafted=measure(args.model, args.context, True))
    args.output.write_text(json.dumps(report, indent=1) + "\n")
    for mode in ("plain", "drafted"):
        print(mode, report[mode]["summary"])


if __name__ == "__main__":
    main()
