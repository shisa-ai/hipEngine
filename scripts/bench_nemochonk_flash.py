#!/usr/bin/env python3
"""Decode, read and image speed of a NemoChonk model with a draft head, arms alternating.

    python3 scripts/bench_nemochonk_flash.py /path/to/model --parts decode read image

An image line has the time to the first token and what of it the image encoder took. The
rest is mostly reading the image's tokens. Compare like with like: until 2026-12-31 this
script gave the first token only, and older notes give the encoder alone.

Each line ends with the GPU clock and socket power after it. Compare arms of one run
only: a Strix Halo laptop differs by 1.4x between power profiles and cools down slowly.
"""
from __future__ import annotations

import argparse
import glob
import time
from pathlib import Path

import numpy as np

PROMPTS = {
    "code": "Write a Python class for an LRU cache with get, put and a size limit, with type hints and docstrings.",
    "explain": "Explain how a refrigerator moves heat from cold to warm, step by step.",
    "math": "A train leaves at 9:40 and covers 210 km at 84 km/h, then waits 15 minutes and drives 96 km at 64 km/h. "
            "When does it arrive? Show the steps.",
    "story": "Write the opening of a short story about a lighthouse keeper who finds a letter.",
    "json": "Return a JSON array of five European capitals with their country, population and founding century.",
    "japanese": "東京から京都までの行き方を三つ、費用と時間を含めて説明してください。",
}


AUTO = -1


def sensors() -> str:
    values = []
    for name, unit, scale in (("freq1_input", "MHz", 1e6), ("power1_average", "W", 1e6)):
        for path in glob.glob(f"/sys/class/drm/card*/device/hwmon/hwmon*/{name}"):
            values.append(f"{int(Path(path).read_text()) / scale:.0f} {unit}")
    return " ".join(values)


def label(depth: int) -> str:
    return {0: "plain", AUTO: "default"}.get(depth, f"{depth} drafts")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model")
    parser.add_argument("--parts", nargs="+", choices=("decode", "read", "image"), default=["decode"])
    parser.add_argument("--depths", nargs="*", type=int, default=[3, AUTO],
                        help=f"draft depths compared with plain decoding; {AUTO} is the default, which the draft head varies")
    parser.add_argument("--prompts", nargs="+", choices=PROMPTS, default=list(PROMPTS))
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--context", type=int, default=262144)
    parser.add_argument("--read-tokens", type=int, default=8192)
    parser.add_argument("--after", type=int, default=0, help="tokens read and stored before the read test")
    args = parser.parse_args()

    from hipengine import LLM, SamplingParams

    llm = LLM(args.model, max_sequence_length=args.context, max_active_requests=1)
    generator = llm._get_text_generator()

    def run(prompt, tokens: int, depth: int):
        if depth:
            llm.speculative_candidate_budget_requested = None if depth == AUTO else depth
            llm.speculative_candidate_budget = 3 if depth == AUTO else depth
        started = time.perf_counter()
        output, = llm.generate_detailed([prompt], SamplingParams(
            temperature=0, max_tokens=tokens, ignore_eos=True, speculative_mtp=bool(depth)))
        return time.perf_counter() - started, output

    try:
        if "decode" in args.parts:
            arms, totals = [0, *args.depths], {}
            for depth in arms:  # Loads and compiles what each arm needs.
                run(generator.render_chat_prompt([{"role": "user", "content": "Hi"}]), 8, depth)
            for index, name in enumerate(args.prompts):
                prompt = generator.render_chat_prompt([{"role": "user", "content": PROMPTS[name]}])
                shift, line, answers = index % len(arms), {}, set()
                for depth in arms[shift:] + arms[:shift]:
                    seconds, output = run(prompt, args.tokens, depth)
                    stats = (output.telemetry.diagnostics or {}).get("specdec2_mtp2", {})
                    accepted, cycles = stats.get("accepted_draft_tokens", 0), stats.get("cycles", 0)
                    answers.add(tuple(output.generated_token_ids))
                    line[depth] = f"{args.tokens / seconds:6.2f}"
                    totals[depth] = np.add(totals.get(depth, 0), (args.tokens, seconds, accepted, cycles))
                same = "same tokens" if len(answers) == 1 else "TOKENS DIFFER"
                print(f"{name:9s}", *(f"{label(depth)}: {line[depth]}" for depth in arms), same, sensors(), flush=True)
            for depth, (tokens, seconds, accepted, cycles) in totals.items():
                cycle = f", {accepted / cycles:.3f} accepted and {1000 * seconds / cycles:.1f} ms per cycle" if cycles else ""
                print(f"  {label(depth)}: {tokens / seconds:.2f} tok/s{cycle}", flush=True)
        if "read" in args.parts:
            text = "\n\n".join(path.read_text(errors="ignore") for path in sorted(Path(__file__).parents[1].glob("docs/*.md")))
            ids = [int(token) for token in generator.tokenize(text)]
            before, at = ids[:args.after], args.after
            if before:
                seconds, _ = run(before, 1, AUTO)
                print(f"read the first {len(before)}: {len(before) / seconds:.0f} tok/s {sensors()}", flush=True)
            for depth in (0, AUTO, AUTO, 0):
                part, at = ids[at:at + args.read_tokens], at + args.read_tokens
                if len(part) < args.read_tokens:
                    raise SystemExit(f"docs/ has only {len(ids)} tokens")
                seconds, _ = run(before + part, 1, depth)
                print(f"read {len(part)} after {len(before)}, {'draft head too' if depth else 'plain'}: "
                      f"{len(part) / seconds:.0f} tok/s {sensors()}", flush=True)
        if "image" in args.parts:
            pixels = np.random.default_rng(0).integers(0, 256, (1540, 1540, 3), dtype=np.uint8)
            tower, spent = generator._ensure_vision_runner(), []
            encode = tower.encode
            reuse = getattr(generator, "_reuse", None)

            def timed(*image, **options):
                started = time.perf_counter()
                try:
                    return encode(*image, **options)
                finally:
                    spent.append(time.perf_counter() - started)

            def evictions() -> int:
                counts = getattr(reuse, "counts", None)
                return int(counts.get("evictions", 0)) if isinstance(counts, dict) else 0

            tower.encode = timed
            for height, width in ((448, 560), (448, 560), (896, 896), (896, 896), (1540, 1540), (1540, 1540)):
                spent.clear()
                evicted = evictions()
                started = time.perf_counter()  # The first one of a size also allocates.
                output = llm.generate_multimodal_detailed(
                    "?", pixels[:height, :width], SamplingParams(temperature=0, max_tokens=1))
                first = time.perf_counter() - started
                evicted = evictions() - evicted
                pixels = np.roll(pixels, 1, 0)
                print(f"image {height}x{width}, first token: {first:.2f} s, encoder {sum(spent):.2f} s, "
                      f"retries {max(0, len(spent) - 1)}, evictions {evicted}, "
                      f"the rest for {output.prompt_tokens} prompt tokens {first - sum(spent):.2f} s {sensors()}", flush=True)
    finally:
        llm.close()


if __name__ == "__main__":
    main()
