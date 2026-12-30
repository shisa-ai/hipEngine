#!/usr/bin/env python3
"""hipEngine Muse Glimmer DFlash vs AR mtpbench decode bench (Gate B).

Measures hipEngine DFlash speculative decode and the true no-spec AR control on
the natural-prompt mtpbench suite, under the cross-engine decode boundary
(docs/campaigns/MTP-LLAMACPP-PARITY.md): post-prefill decode wall, output
transitions counted. Reports exact greedy ID equality (DFlash == AR) per prompt
as the anti-gaming correctness gate, plus acceptance economics. The Gate B
target is the llama.cpp draft-dflash rate recorded in
benchmarks/results/2026-11-06-gfx1151-muse-glimmer-llamacpp-dflash-mtpbench-baseline.json
(21.30 tok/s). This historical comparison only applies to the original
8060S run, not other models or hosts. Pass --model and --draft as either
GGUF files or packed INT4 checkpoint directories.

Timing: the provider/generator record last_prefill_seconds and
last_decode_seconds (synchronized by the per-cycle result readback). Decode
tok/s = sum(generated tokens) / sum(decode wall). A transition-normalized
variant subtracts one prompt-produced first output per request to mirror the
llama.cpp (predicted_n - 1) / predicted_ms boundary exactly.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DEFAULT_DIR = Path("/models/gguf/Muse-Glimmer-30B-GGUF")
DEFAULT_SUITE = REPO_ROOT / "benchmarks/prompts/mtpbench-code-general-ja.jsonl"


def _load_suite(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, default=DEFAULT_DIR / "Muse-Glimmer-30B-KQuant-17GB-Q4_K_M.gguf")
    parser.add_argument("--draft", type=Path, default=DEFAULT_DIR / "dflash-Muse-Glimmer-30B-Q4_K_M.gguf")
    parser.add_argument("--suite", type=Path, default=DEFAULT_SUITE)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--max-context", type=int, default=2048)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--max-prompts", type=int, default=0, help="0 = all")
    parser.add_argument("--candidate-budget", type=int, help="fix the depth instead of letting the provider choose")
    parser.add_argument("--no-adaptive-depth", action="store_true",
                        help="disable acceptance-triggered depth adaptation (static budget arm)")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    from hipengine import LLM, SamplingParams
    from hipengine.benchmark.provenance import collect_artifact_provenance

    prompts = _load_suite(args.suite)
    if args.max_prompts > 0:
        prompts = prompts[:args.max_prompts]

    if not prompts or args.repeats <= 0 or args.max_tokens <= 0:
        parser.error('need prompts, positive repeats and a positive token budget')
    params = SamplingParams(max_tokens=args.max_tokens, temperature=0.0, top_p=1.0, ignore_eos=False)
    llm = LLM(
        model=str(args.model), draft_model=str(args.draft), max_sequence_length=args.max_context,
        speculative_provider='dflash', speculative_candidate_budget=args.candidate_budget,
        speculative_adaptive_depth=not args.no_adaptive_depth, prefix_cache='off',
    )
    rows: list[dict[str, Any]] = []
    try:
        # Warm both public routes before reading the attached provider's counters.
        warm = [prompts[0]['messages'][0]['content']]
        llm.generate_detailed(warm, params)
        llm.generate_speculative_detailed(warm, params)
        provider = llm._text_generator._speculative_provider
        gen = provider.target
        backend, quant = llm.resolved_backend, llm.resolved_quant
        profile = llm.resolved_execution_profile
        for rep in range(args.repeats):
            for prompt in prompts:
                content = prompt["messages"][0]["content"]
                ar = llm.generate_detailed([content], params)[0]
                ar_decode = gen.last_decode_seconds
                ar_prefill = gen.last_prefill_seconds
                ar_ids = tuple(ar.generated_token_ids)

                provider.counters.__init__()
                spec = llm.generate_speculative_detailed([content], params)[0]
                spec_decode = provider.last_decode_seconds
                spec_prefill = provider.last_prefill_seconds
                spec_ids = tuple(spec.generated_token_ids)
                c = provider.counters
                exact = spec_ids == ar_ids
                rows.append({
                    "repeat": rep,
                    "id": prompt["id"],
                    "category": prompt.get("category", "uncategorized"),
                    "prompt_tokens": ar.prompt_tokens,
                    "ar_generated": len(ar_ids),
                    "spec_generated": len(spec_ids),
                    "ar_prefill_s": ar_prefill,
                    "ar_decode_s": ar_decode,
                    "spec_prefill_s": spec_prefill,
                    "spec_decode_s": spec_decode,
                    "exact": exact,
                    "proposed": c.proposed,
                    "accepted": c.accepted,
                    "committed": c.committed,
                    "target_forwards": c.target_forwards,
                    "draft_forwards": c.draft_forwards,
                    "lookup_forwards": c.lookup_forwards,
                    "lookup_accepted": c.lookup_accepted,
                    "acceptance": (c.accepted / c.proposed) if c.proposed else None,
                    "depth_summary": getattr(provider, "last_depth_summary", None),
                })
                print(f"[rep {rep}] {prompt['id']}: exact={exact} "
                      f"AR {len(ar_ids)/ar_decode:.2f} tok/s, "
                      f"DFlash {len(spec_ids)/spec_decode:.2f} tok/s, "
                      f"accept={c.accepted}/{c.proposed}", flush=True)
                if not exact:
                    print(f"  DIVERGENCE ar={ar_ids[:16]} spec={spec_ids[:16]}", flush=True)
    finally:
        llm.close()

    def agg(gen_key: str, decode_key: str) -> dict[str, Any]:
        n = sum(r[gen_key] for r in rows)
        wall = sum(r[decode_key] for r in rows)
        requests = len(rows)
        return {
            "generated_tokens": n,
            "decode_wall_s": wall,
            "decode_tok_s": (n / wall) if wall else None,
            "transition_normalized_tok_s": ((n - requests) / wall) if wall else None,
            "per_request_decode_tok_s_median": statistics.median(
                [r[gen_key] / r[decode_key] for r in rows if r[decode_key]]
            ) if rows else None,
        }

    ar_summary = agg("ar_generated", "ar_decode_s")
    spec_summary = agg("spec_generated", "spec_decode_s")
    exact_all = all(r["exact"] for r in rows)
    proposed = sum(r["proposed"] for r in rows)
    accepted = sum(r["accepted"] for r in rows)
    target_forwards = sum(r["target_forwards"] for r in rows)
    committed = sum(r["committed"] for r in rows)

    prov = collect_artifact_provenance(
        repo_root=REPO_ROOT, resolved_backend=backend,
        model_path=str(args.model), quant=quant, kv_dtype="bf16",
        command=[str(Path(__file__).relative_to(REPO_ROOT)), *(sys.argv[1:] if argv is None else argv)],
        timing_protocol="post-prefill decode wall; output transitions; per-cycle result readback sync",
        warmups=1, repetitions=args.repeats,
    )
    # Scope the historical comparison, never the engine's dispatch.
    comparable = (backend == 'hip_gfx1151' and args.model == parser.get_default('model')
                  and args.draft == parser.get_default('draft') and args.suite == DEFAULT_SUITE
                  and not args.max_prompts and args.max_tokens == 512)
    artifact = {
        "schema": 1,
        "kind": "muse_glimmer_hipengine_dflash_mtpbench",
        "status": "diagnostic",
        "performance_claim": False,
        "date": time.strftime("%Y-%m-%d"),
        "hardware": f"{prov['device_name']} / {backend}",
        "execution_profile": profile,
        "max_context": args.max_context,
        "model_path": str(args.model),
        "draft_path": str(args.draft),
        "suite": str(args.suite),
        "max_tokens": args.max_tokens,
        "candidate_budget": provider.candidate_budget,
        "adaptive_depth": provider.chooses_depth,
        "repeats": args.repeats,
        "provenance": prov,
        "gate_b_target_tok_s": 21.300 if comparable else None,
        "exactness_all": exact_all,
        "ar_summary": ar_summary,
        "dflash_summary": spec_summary,
        "speedup_vs_ar": (spec_summary["decode_tok_s"] / ar_summary["decode_tok_s"])
            if ar_summary["decode_tok_s"] else None,
        "beats_gate_b": (exact_all and (spec_summary["transition_normalized_tok_s"] or 0) > 21.300)
            if comparable else None,
        "economics": {
            "proposed": proposed, "accepted": accepted,
            "acceptance": (accepted / proposed) if proposed else None,
            "committed": committed, "target_forwards": target_forwards,
            "tokens_per_target_forward": (committed / target_forwards) if target_forwards else None,
        },
        "rows": rows,
        "timing_boundary": {
            "decode_tok_s": "sum(generated tokens) / sum(post-prefill decode wall)",
            "transition_normalized_tok_s": "(sum(generated) - requests) / sum(decode wall); mirrors llama.cpp (predicted_n-1)/predicted_ms",
            "sync": "each verify/decode cycle ends in a device-to-host result readback",
        },
        "notes": [
            "The historical Gate B baseline is not a comparator for other devices or checkpoints.",
            "Diagnostic until a retained rollup attaches the correctness gate + provenance.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(artifact, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nexactness_all={exact_all}")
    print(f"AR decode {ar_summary['decode_tok_s']:.3f} tok/s | "
          f"DFlash decode {spec_summary['decode_tok_s']:.3f} tok/s "
          f"(transition-norm {spec_summary['transition_normalized_tok_s']:.3f}) | "
          f"speedup vs AR {artifact['speedup_vs_ar']:.3f}x | beats Gate B: {artifact['beats_gate_b']}")
    print(f"acceptance {accepted}/{proposed} = {accepted/max(proposed,1):.1%}, "
          f"tokens/target-forward {committed/max(target_forwards,1):.2f}")
    print(f"wrote {args.output}")
    return 0 if exact_all else 1


if __name__ == "__main__":
    raise SystemExit(main())