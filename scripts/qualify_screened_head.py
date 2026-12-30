#!/usr/bin/env python3
"""Does the screened output head of Qwen4 find the token of the whole head on real model states?

Every text is read by the model in checks of 16 rows. For each row the whole head and the screen get the same
input. Reported for each text:

- ``different``: rows whose tokens differ. ``lost`` are those where the screen dropped the better token, and
  not one whose logit is the same up to the rounding of two kernels.
- ``deviations``: how far the winner's logit lies above the estimate from one sign per weight, and from two, in
  standard deviations of that estimate. The screen loses a winner beyond ``ScreenedHead.DEVIATIONS``. If the
  theory holds, these numbers have a normal distribution with a deviation of 1.
- ``close``: rows in which the second token is less than 0.1 behind the first.
- ``fallbacks``: rows of passes that left more tokens than there is room for. The runner then uses the whole head.

The screen also runs a second time in other company. Its results must have the same bits.

    python3 scripts/qualify_screened_head.py --model MODEL --output out.json --text russian=ru.txt
"""
from __future__ import annotations

import argparse
import json
from contextlib import closing
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
ROWS = 16


def repository_texts() -> dict[str, str]:
    """Prompts, code and documents that are in the repository anyway."""

    def prompts(*names: str) -> str:
        parts = []
        for name in names:
            for line in (ROOT / "benchmarks/prompts" / name).read_text().splitlines():
                parts += [str(value) for value in json.loads(line).values() if isinstance(value, str) and len(value) > 40]
        return "\n\n".join(parts)

    def files(*names: str) -> str:
        return "\n\n".join((ROOT / name).read_text() for name in names)

    return {
        "gold answers": prompts("quality-gate-gold-v1.jsonl", "quality-gate-general-extra-v1.jsonl"),
        "mixed languages": prompts("quality-gate-mixed-extra-v1.jsonl", "mtpbench-code-general-ja.jsonl"),
        "python": files("hipengine/generation/engine_loop.py"),
        "kernels": files("hipengine/kernels/hip_gfx1100/moe/router.hip", "hipengine/kernels/hip_gfx1100/convert/cast.hip"),
        "documents": files("docs/ARCHITECTURE.md", "docs/TESTING.md"),
    }


class Judge:
    """Compares the two heads on the input that the last pass of ``batch`` left behind."""

    def __init__(self, batch) -> None:
        from hipengine.core.memory import copy_device_to_host, host_array_ptr, malloc

        self.batch, self.screen, self.runtime = batch, batch._screen, batch.runtime
        self._read = lambda buffer, shape, dtype: self._get(copy_device_to_host, host_array_ptr, buffer, shape, dtype)
        self.vocabulary = self.screen.sketch.vocabulary
        about, seconds, closer = self.screen.sketch._buffers[2:5]  # After the common direction and the signs.
        self.about = self._read(about, (self.vocabulary, 4), np.float32)
        self.seconds = self._read(seconds, (self.vocabulary, 64), np.uint32)
        self.closer = self._read(closer, (self.vocabulary, 4), np.float32)
        self.lists = [malloc(ROWS * 64, runtime=self.runtime) for _ in range(2)]

    def _get(self, copy, address, buffer, shape, dtype):
        out = np.empty(shape, dtype=dtype)
        copy(address(out), buffer, out.nbytes, runtime=self.runtime)
        return out

    def close(self) -> None:
        from hipengine.core.memory import free

        for buffer in self.lists:
            free(buffer, runtime=self.runtime)

    def _result(self, first: int, rows: int) -> np.ndarray:
        self.screen.launch(self.batch.head_scratch.mixed.ptr + first * 2048 * 4, rows)
        if self.screen.tokens(rows) is None:
            return np.zeros(rows, dtype=np.uint64)
        return self._read(self.screen._results, (ROWS,), np.uint64)[:rows]

    def __call__(self, whole: np.ndarray) -> dict[str, np.ndarray]:
        from hipengine.core.memory import DeviceBuffer

        apart = np.concatenate([self._result(0, 1), self._result(1, 6), self._result(7, 9)])
        best = self._result(0, ROWS)
        found = (~best & 0xFFFFFFFF).astype(np.int64)
        words = self._read(self.screen._queries, (ROWS, 8 + 64 * 6), np.uint32)
        query, planes = words[:, :8].view(np.float32).astype(np.float64), words[:, 8:].reshape(ROWS, 64, 6)
        common, scale, offset, shift, reach = query[:, :5].T
        logits = np.empty((ROWS, 2))
        upper = np.empty(ROWS)
        size = self.vocabulary * 4
        row_floats = (self.vocabulary + 31) // 32 * 32
        for n in range(ROWS):
            for k, token in enumerate((whole[n], found[n])):
                logits[n, k] = self._read(DeviceBuffer(self.batch.logits.ptr + n * size + int(token) * 4, 4), (1,), np.float32)[0]
            upper[n] = self._read(
                DeviceBuffer(self.screen._upper.ptr + (n * row_floats + int(whole[n])) * 4, 4), (1,), np.float32)[0]
        about, closer = self.about[whole].astype(np.float64), self.closer[whole].astype(np.float64)
        first_estimate = upper - 1e-3 - about[:, 2] * reach
        product = (first_estimate - about[:, 0] * common) / about[:, 1]
        ones = np.bitwise_count(self.seconds[whole][:, :, None] & planes).sum(axis=1) @ (1 << np.arange(6))
        second = scale * 2.0 * ones + offset * (2.0 * closer[:, 3] - 2048) + shift
        second_estimate = about[:, 0] * common + closer[:, 0] * (product + closer[:, 1] * second)
        length = reach / self.screen.DEVIATIONS
        self.screen.shortlist(self.batch.head_scratch.mixed.ptr, ROWS, *(buffer.ptr for buffer in self.lists))
        self.runtime.device_synchronize()
        values = self._read(self.lists[1], (ROWS, 16), np.float32)
        return {
            "whole": whole, "found": found, "fallback": best == 0, "gap": values[:, 0] - values[:, 1],
            "behind": logits[:, 0] - logits[:, 1], "repeats": (apart == best) | (apart == 0) | (best == 0),
            "one": (logits[:, 0] - first_estimate) / (about[:, 2] * length),
            "two": (logits[:, 0] - second_estimate) / (closer[:, 2] * length),
        }


def read(batch, judge: Judge, tokens: list[int], positions: int, *, requests: int) -> dict[str, np.ndarray]:
    """Read ``positions`` tokens as so many requests side by side, and judge every row."""

    each, count = positions // requests // (ROWS // requests) * (ROWS // requests), ROWS // requests
    texts = [tokens[i * each:(i + 1) * each] for i in range(requests)]
    owners = [batch.admit(slot, positions=each + 1) for slot in range(requests)]
    parts = []
    try:
        for at in range(0, each, count):
            pass_ = batch.check([(slot, owner, text[at:at + count])
                                 for slot, (owner, text) in enumerate(zip(owners, texts, strict=True))])
            parts.append(judge(pass_.tokens))
            batch.commit_check([count] * requests)
    finally:
        for slot, owner in enumerate(owners):
            batch.release(slot, owner)
    return {name: np.concatenate([part[name] for part in parts]) for name in parts[0]}


def figures(rows: dict[str, np.ndarray]) -> dict[str, object]:
    different = (rows["whole"] != rows["found"]) & ~rows["fallback"]
    return {
        "positions": len(different), "tokens": len(np.unique(rows["whole"])), "different": int(different.sum()),
        "lost": int((different & (rows["behind"] > 1e-3)).sum()), "fallbacks": int(rows["fallback"].sum()),
        "close": int((rows["gap"] < 0.1).sum()), "not_repeated": int((~rows["repeats"]).sum()),
        "deviations": {name: {"mean": round(float(rows[name].mean()), 3), "std": round(float(rows[name].std()), 3),
                              "largest": round(float(rows[name].max()), 2)} for name in ("one", "two")},
    }


def main() -> int:
    from hipengine import LLM, SamplingParams
    from hipengine.generation.qwen4_exp_ar_batch import make_qwen4_exp_ar_batch_runner

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--text", action="append", default=[], metavar="NAME=FILE", help="A further text, in UTF-8.")
    parser.add_argument("--positions", type=int, default=4096, help="Tokens of each text.")
    parser.add_argument("--long", type=int, default=8192, help="Tokens of the one long context.")
    args = parser.parse_args()
    texts = repository_texts() | {name: Path(path).read_text() for name, _, path in (item.partition("=") for item in args.text)}
    report, everything, started = {"model": Path(args.model).name, "texts": {}}, [], time.monotonic()
    with closing(LLM(args.model, kv_storage="bf16", max_sequence_length=1024, max_active_requests=1, prefix_cache="off",
                     speculative_mtp_serving="off")) as llm:
        llm.generate([(5, 6, 7)], SamplingParams(max_tokens=2, temperature=0))
        generator = llm._get_text_generator()
        ids = {name: list(generator.tokenizer.encode(text[:args.positions * 12])) for name, text in texts.items()}
        rng = np.random.default_rng(0)
        ids["random tokens"] = rng.integers(0, 240000, args.positions).tolist()
        with closing(make_qwen4_exp_ar_batch_runner(
                generator, state_slots=4, max_positions=max(args.long, args.positions) + 16, check_rows=ROWS)) as batch:
            if batch._screen is None:
                raise SystemExit("this model's output head has no screen")
            batch.screened_head = False  # The passes themselves use the whole head.
            with closing(Judge(batch)) as judge:
                jobs = [(name, tokens, min(len(tokens), args.positions), 4) for name, tokens in ids.items()]
                long = [token for name in ("python", "documents", "kernels") for token in ids[name]][:args.long]
                jobs.append(("one long context", long, len(long), 1))
                for name, tokens, positions, requests in jobs:
                    if positions < 4 * ROWS:
                        print(f"{name}: too short, left out")
                        continue
                    rows = read(batch, judge, tokens, positions, requests=requests)
                    everything.append(rows)
                    report["texts"][name] = figures(rows)
                    f = report["texts"][name]
                    print(f"{name:18} {f['positions']:6} positions, {f['tokens']:5} tokens, different {f['different']},"
                          f" lost {f['lost']}, fallbacks {f['fallbacks']}, close {f['close']},"
                          f" largest {f['deviations']['one']['largest']} / {f['deviations']['two']['largest']} deviations", flush=True)
    rows = {name: np.concatenate([part[name] for part in everything]) for name in everything[0]}
    report["all"], report["seconds"] = figures(rows), round(time.monotonic() - started)
    normal = [0.0227501, 0.00134990, 3.16712e-5]
    report["all"]["share_beyond_2_3_4_deviations"] = {
        "one": [float((rows["one"] > k).mean()) for k in (2, 3, 4)],
        "two": [float((rows["two"] > k).mean()) for k in (2, 3, 4)], "normal": normal}
    print("all", json.dumps(report["all"]))
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n")
    return 1 if report["all"]["lost"] or report["all"]["not_repeated"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
