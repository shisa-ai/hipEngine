#!/usr/bin/env python3
"""Next-token NLL at every prompt position of Hy4.1 Flash, for the prefill kernels and for those they replace.

    python3 scripts/hy41_prefill_nll.py --model <checkpoint dir> --texts 8 --output nll.json

``quality_gate.py`` scores tokens that were decoded one by one. This reads text
as prompts and scores each position, so it measures prefill arithmetic. The
other arm runs the same weights without one-pass attention and FP16 products.
"""
from __future__ import annotations

import argparse
import json
import sys
from contextlib import closing
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hipengine import LLM  # noqa: E402

TOKENS, ROWS = 4096, 256


def texts(tokenize, count):
    """Equal parts of documentation and source code of this repository."""
    kinds = [("docs", sorted((ROOT / "docs").rglob("*.md"))), ("code", sorted((ROOT / "hipengine").rglob("*.py")))]
    for n in range(count):
        kind, files = kinds[n % 2]
        ids = []
        for path in files[n * 7 % len(files):] + files:
            ids += tokenize(path.read_text()[:12000])
            if len(ids) >= TOKENS:
                break
        yield kind, ids[:TOKENS]


def score(session, ids, buffer):
    """NLL of each next token, and the most likely tokens."""
    losses, best = [], []

    def output(count, pending):
        session._buf["logits"] = buffer
        for first in range(0, count, ROWS):
            logits = session._output_rows(first, min(ROWS, count - first), pending).astype(np.float64)
            top = logits.max(-1, keepdims=True)
            total = top[:, 0] + np.log(np.exp(logits - top).sum(-1))
            rows = np.arange(len(logits))
            target = np.asarray([*ids[1:], 0])[first:first + len(logits)]
            losses.append(total - logits[rows, target])
            best.append(logits.argmax(-1))
        return logits[-1]

    session._output = output
    session.prefill_chunk(ids)
    return np.concatenate(losses)[:-1], np.concatenate(best)[:-1]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True)
    parser.add_argument("--texts", type=int, default=8)
    parser.add_argument("--profile", default="production")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    report = []
    with closing(LLM(args.model, backend="hip_gfx1151", max_sequence_length=TOKENS + 64,
                     execution_profile=args.profile)) as llm:
        llm.prepare()
        gen = llm._get_text_generator()
        gen = getattr(gen, "_inner", gen)
        w, runtime = gen.weights, gen.weights.runtime
        fused = w._fused_attention, w._dense_fp16
        buffer = runtime.malloc(ROWS * gen.model.config.vocab * 4)
        try:
            for kind, ids in texts(gen.tokenize, args.texts):
                arms = {}
                for name, kernels in (("new", fused), ("replaced", (None, None))):
                    w._fused_attention, w._dense_fp16 = kernels
                    with closing(gen._make_session(TOKENS + 32, TOKENS)) as session:
                        arms[name] = score(session, ids, buffer)
                (new, a), (old, b) = arms["new"], arms["replaced"]
                report.append(dict(kind=kind, new=new.mean(), replaced=old.mean(), delta=(new - old).mean(),
                                   stderr=(new - old).std() / np.sqrt(len(new)), same_top1=float((a == b).mean()),
                                   top1_right=[float((x == np.asarray(ids[1:])).mean()) for x in (a, b)]))
                print(json.dumps(report[-1]), flush=True)
        finally:
            runtime.free(buffer)
    delta = [r["delta"] for r in report]
    print(f"mean delta NLL {np.mean(delta):+.5f} nats/token over {len(report)} texts, worst {max(delta):+.5f}")
    if args.output:
        args.output.write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
