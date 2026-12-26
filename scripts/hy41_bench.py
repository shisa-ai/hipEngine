#!/usr/bin/env python3
"""Prefill and decode speed of Hy4.1 Flash through the public API, with and without its drafter.

    python3 scripts/hy41_bench.py --model <checkpoint dir> --output report.json

``--depths 0`` renders each fixture row as one chat turn; a positive depth adds
unrelated notes to reach about that many tokens. Arms alternate order by repeat.
"""
from __future__ import annotations

import argparse
import json
import platform
import socket
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hipengine import LLM, SamplingParams  # noqa: E402
from hipengine.benchmark.provenance import collect_artifact_provenance  # noqa: E402

ARMS = ("draft", "plain")


def background(case):
    """Distinct prose, code and Japanese text from the repo's fixtures, without the case's own answer."""
    prompts = ROOT / "benchmarks/prompts"
    rows = [json.loads(line) for name in ("quality-gate-gold-v1", "qwen4exp-natural-long-tasks-v1")
            for line in (prompts / f"{name}.jsonl").read_text().splitlines() if line.strip()]
    return "\n\n".join(r.get("gold") or r["messages"][-1]["content"] for r in rows if r["id"] != case)


def make_prompt(generator, messages, depth, case=""):
    """One chat turn; a positive depth puts unrelated notes before the question.

    Repeating the question instead would make the model repeat it too, which a
    drafter predicts almost perfectly.
    """
    turn = generator.tokenize(generator.render_chat_prompt(messages))
    if depth <= len(turn):
        if depth:
            raise ValueError(f"{case} alone is {len(turn)} tokens")
        return turn
    notes = generator.tokenize(background(case))
    if len(turn) + len(notes) < depth:
        raise ValueError(f"the fixtures hold {len(notes)} tokens of notes, too few for {depth}")
    text = generator.detokenize(notes[:depth - len(turn)]).rstrip("\ufffd")
    *head, last = messages
    last = {**last, "content": f"Unrelated notes:\n\n{text}\n\nEnd of notes. {last['content']}"}
    return generator.tokenize(generator.render_chat_prompt([*head, last]))


class Clock:
    """Marks the end of prefill and keeps the session's draft counts."""

    def __init__(self, generator):
        self.generator, self.make = generator, generator._make_session
        generator._make_session = self.session

    def session(self, needed, prompt_length):
        made = self.make(needed, prompt_length)
        self.kind, self.stats, self.prefilled = type(made).__name__, getattr(made, "stats", None), None
        prefill = made.prefill_chunk

        def timed(tokens, **kwargs):
            result = prefill(tokens, **kwargs)
            self.prefilled = time.perf_counter()
            return result

        made.prefill_chunk = timed
        return made

    def restore(self):
        self.generator._make_session = self.make


def run(llm, generator, clock, prompt, outputs, arm):
    generator.drafting = arm == "draft"
    generator.reuse.clear()  # Every run reads its whole prompt.
    start = time.perf_counter()
    result, = llm.generate_detailed(prompt, SamplingParams(max_tokens=outputs, temperature=0, ignore_eos=True))
    end = time.perf_counter()
    if result.prompt_tokens != len(prompt) or len(result.generated_token_ids) != outputs:
        raise RuntimeError("the request did not run at the requested size")
    if (arm == "draft") != (clock.kind == "Hy4DflySession"):
        raise RuntimeError(f"arm {arm} ran {clock.kind}")
    return dict(arm=arm, prompt_tokens=len(prompt), session=clock.kind, prefill_s=clock.prefilled - start,
                decode_s=end - clock.prefilled, stats=dict(clock.stats) if clock.stats else None,
                output_ids=list(result.generated_token_ids))


def summarize(rows, outputs):
    decode = (outputs - 1) / statistics.median(r["decode_s"] for r in rows)
    out = dict(prefill_tok_s=rows[0]["prompt_tokens"] / statistics.median(r["prefill_s"] for r in rows),
               decode_tok_s=decode, decode_min=(outputs - 1) / max(r["decode_s"] for r in rows),
               decode_max=(outputs - 1) / min(r["decode_s"] for r in rows))
    stats = rows[0]["stats"]
    if stats and stats["drafts"]:
        out.update(tokens_per_pass=(outputs - 1) / stats["drafts"], rows_per_pass=stats["verified_rows"] / stats["drafts"])
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True)
    parser.add_argument("--prompts", type=Path, default=ROOT / "benchmarks/prompts/mtpbench-code-general-ja.jsonl")
    parser.add_argument("--cases", default="", help="comma-separated prompt IDs (default: all)")
    parser.add_argument("--depths", default="0", help="comma-separated prompt lengths; 0 is the chat turn itself")
    parser.add_argument("--arms", default=",".join(ARMS))
    parser.add_argument("--outputs", type=int, default=129)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--context", type=int, default=4352)
    parser.add_argument("--revision", help="checkpoint revision to record")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    arms, names = args.arms.split(","), set(filter(None, args.cases.split(",")))
    if set(arms) - set(ARMS) or args.outputs < 2 or args.repeats < 1:
        parser.error("need known arms, at least two outputs and one repeat")
    fixture = [json.loads(line) for line in args.prompts.read_text().splitlines() if line.strip()]
    if names - {row["id"] for row in fixture}:
        parser.error("unknown prompt IDs")
    llm = LLM(args.model, backend="hip_gfx1151", max_sequence_length=args.context)
    report = dict(schema=1, model=str(args.model), host=socket.gethostname(), kernel=platform.release(),
                  revision=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                  dirty=bool(subprocess.check_output(["git", "status", "--porcelain", "-uno"], cwd=ROOT)),
                  command=sys.argv, outputs=args.outputs, context=args.context, rows=[], summary=[])
    try:
        start = time.perf_counter()
        llm.prepare()
        report["load_s"] = time.perf_counter() - start
        generator = llm._get_text_generator()
        generator = getattr(generator, "_inner", generator)
        report["execution_profile"] = generator.execution_profile
        report["hipengine_artifact_provenance"] = collect_artifact_provenance(
            repo_root=ROOT, configured_backend="hip_gfx1151", resolved_backend=generator.backend,
            target_arch="gfx1151", model_path=args.model, model_revision=args.revision, kv_dtype="FP32",
            command=sys.argv, warmups=1, repetitions=args.repeats,
            timing_protocol="LLM.generate_detailed; prefill ends when the first logits reach the host")
        clock = Clock(generator)
        try:
            warm = make_prompt(generator, fixture[0]["messages"], 0)
            for arm in arms:
                run(llm, generator, clock, warm, 9, arm)
            for case in fixture:
                if names and case["id"] not in names:
                    continue
                for depth in (int(d) for d in args.depths.split(",")):
                    prompt, rows = make_prompt(generator, case["messages"], depth, case["id"]), []
                    for repeat in range(args.repeats):
                        rows += [run(llm, generator, clock, prompt, args.outputs, arm)
                                 for arm in (arms if repeat % 2 == 0 else arms[::-1])]
                    for row in rows:
                        row.update(case=case["id"], category=case["category"], depth=depth)
                    report["rows"] += rows
                    for arm in arms:
                        mine = [r for r in rows if r["arm"] == arm]
                        if any(r["output_ids"] != mine[0]["output_ids"] for r in mine):
                            raise RuntimeError(f"{case['id']} {arm}: repeated runs differ")
                        line = dict(case=case["id"], category=case["category"], prompt=len(prompt), arm=arm,
                                    **summarize(mine, args.outputs))
                        report["summary"].append(line)
                        print(" ".join(f"{k}={v:.2f}" if isinstance(v, float) else str(v) for k, v in line.items()),
                              flush=True)
        finally:
            clock.restore()
    finally:
        llm.close()
        args.output.write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
