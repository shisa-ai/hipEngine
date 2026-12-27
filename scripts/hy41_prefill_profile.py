#!/usr/bin/env python3
"""Prefill speed of Hy4.1 Flash by chunk size, and the time of each stage.

    python3 scripts/hy41_prefill_profile.py --model <checkpoint dir> --tokens 2048,4096 --rows 512,2048 --stages

Every arm reads the same real text into a new session. The first pass of each
length is not reported: it warms the Engram pages. Stage times synchronize the
GPU around each stage, so they show shares; the plain runs show speed.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from collections import defaultdict
from contextlib import closing
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hipengine import LLM  # noqa: E402
from hipengine.runtime import hy4_device  # noqa: E402

SESSION = ("_engram", "_indexer", "_dense_group", "_dense", "_heads", "_experts_g128", "_attention", "_attention_packed", "_output")
MODULE = ("hy4_hc_gate", "hy4_rms_rows", "hy4_write_keys", "hy4_build_query", "hy4_copy_rows", "hy4_gate_mul",
          "strided_attention", "dense_stage", "dense_packed", "rope_queries", "fused_selected_attention",
          "hy4_sparse_history", "index_history", "hy4_indexer_project", "expert_tile_plan", "hy4_engram_delta", "hy4_router_topk", "hy4_swiglu", "hy4_add", "hy4_rms_residual",
          "int4_g128_stage", "int4_g128_gather", "int4_g128_weighted_sum")


def text(tokenizer, tokens):
    """Source code and prose of this repository."""
    files = sorted((ROOT / "docs").glob("*.md")) + sorted((ROOT / "hipengine/runtime").glob("*.py"))
    ids = []
    for path in files:
        ids += tokenizer(path.read_text()[:40000])
        if len(ids) >= tokens:
            return ids[:tokens]
    raise ValueError("not enough text")


class Stages:
    """Self time of each wrapped call, with the GPU idle at both ends."""

    def __init__(self, session):
        self.session, self.sync = session, session.runtime.stream_synchronize
        self.time, self.calls, self.stack, self.undo = defaultdict(float), defaultdict(int), [], []

    def wrap(self, owner, name, label=None):
        call = getattr(owner, name)

        def timed(*args, **kwargs):
            mark = (label or name).lstrip("_")
            if name in ("_dense", "_heads"):
                mark += ":" + str(args[0]).split(".", 2)[-1].removesuffix(".weight")
            if name == "dense_packed":
                mark += f":{kwargs.get('heads', 1)}x{args[5]}x{args[6]}"
            self.sync(0)
            start = time.perf_counter()
            self.stack.append(0.)
            try:
                return call(*args, **kwargs)
            finally:
                self.sync(0)
                took = time.perf_counter() - start
                inner = self.stack.pop()
                self.time[mark] += took - inner
                self.calls[mark] += 1
                if self.stack:
                    self.stack[-1] += took

        had = name in vars(owner)
        self.undo.append(lambda: setattr(owner, name, call) if had else delattr(owner, name))
        setattr(owner, name, timed)

    def __enter__(self):
        w = self.session.w
        for name in SESSION:
            self.wrap(self.session, name)
        for name in MODULE:
            self.wrap(hy4_device, name)
        for name in ("_g128_gate_up", "_g128_gemm", "_routed_sum"):
            self.wrap(w, name)
        self.wrap(self.session._blas, "sgemm_rowmajor_nt", "router_gemm")
        return self

    def __exit__(self, *exc):
        for undo in reversed(self.undo):
            undo()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True)
    parser.add_argument("--tokens", default="2048,4096")
    parser.add_argument("--rows", default="512,2048")
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--stages", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    lengths, sizes = ([int(v) for v in a.split(",")] for a in (args.tokens, args.rows))
    report = []
    with closing(LLM(args.model, backend="hip_gfx1151", max_sequence_length=max(lengths) + 64)) as llm:
        llm.prepare()
        gen = llm._get_text_generator()
        gen = getattr(gen, "_inner", gen)
        ids = text(gen.tokenize, max(lengths))

        def read(rows, count, stages=False):
            gen.weights.prefill_rows = rows
            with closing(gen._make_session(count + 32, count)) as session:
                if not stages:
                    start = time.perf_counter()
                    logits = gen._prefill(session, ids[:count], check=None)
                    return time.perf_counter() - start, logits, None
                with Stages(session) as seen:
                    start = time.perf_counter()
                    logits = gen._prefill(session, ids[:count], check=None)
                    return time.perf_counter() - start, logits, seen

        for count in lengths:
            read(sizes[0], count)
            times, last = defaultdict(list), {}
            for repeat in range(args.repeats):
                for rows in sizes if repeat % 2 == 0 else sizes[::-1]:
                    took, last[rows], _ = read(rows, count)
                    times[rows].append(took)
            for rows in sizes:
                same = bool(np.array_equal(last[rows], last[sizes[0]]))
                line = dict(tokens=count, rows=rows, tok_s=count / statistics.median(times[rows]), seconds=times[rows],
                            equal_logits=same)
                report.append(line)
                print(f"{count} tokens, chunk {rows}: {line['tok_s']:.1f} tok/s, logits equal {same}", flush=True)
            if args.stages:
                for rows in sizes:
                    took, _, seen = read(rows, count, True)
                    report.append(dict(tokens=count, rows=rows, traced_s=took, stages=dict(seen.time)))
                    other = took - sum(seen.time.values())
                    print(f"-- {count} tokens, chunk {rows}: {took / count * 1e3:.3f} ms/token traced, "
                          f"{other / count * 1e3:.3f} outside stages")
                    for name, spent in sorted(seen.time.items(), key=lambda item: -item[1]):
                        if spent / took > .004:
                            print(f"   {spent / count * 1e3:7.3f}  {seen.calls[name]:6d}  {name}")
    if args.output:
        args.output.write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
