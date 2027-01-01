#!/usr/bin/env python3
"""Does the screened output head of Qwen3.5 to 4, Gemma 4, Inkling 2, Hy4.1 or NemoChonk find the whole head's tokens on real states?

Every text is read by the model, and its rows are judged 16 at a time. For each row the whole head and the
screen get the same input. Reported for each text:

- ``by_rows``: for passes of 1, 2, 4, 8 and 16 rows, how many rows the screen decided itself (``screen``), how many it
  left to the whole head (``whole_head``, all rows of a pass in which one has too many candidates), and how many of its
  own decisions name another token (``wrong``). A row that went to the whole head says nothing about the screen.
- ``different``: rows whose tokens differ, among those that the screen decided in passes of 16. ``lost`` are those where the screen dropped the better token, and
  not one whose logit is the same up to the rounding of two kernels.
- ``deviations``: how far the winner's logit lies above the estimate from one sign per weight, and from two, in
  standard deviations of that estimate. The screen loses a winner beyond ``ScreenedHead.DEVIATIONS``. If the
  theory holds, these numbers have a normal distribution with a deviation of 1.
- ``close``: rows in which the second token is less than 0.1 behind the first.
- ``fallbacks``: rows of passes that left more tokens than there is room for. The runner then uses the whole head.

The screen also runs a second time in other company. Its results must have the same bits.

Then every row draws a token, at one of five temperatures and with one of four limits, from the whole row and from
what the screen has found for a draw:

- ``different``: draws that give another token. ``whole``: the share of draws that had to read the whole row, by
  temperature.
- ``outside``: rows that weigh more or less than the screen says is possible, and the largest share of a row
  (``most_outside``) that was missed that way.

    python3 scripts/qualify_screened_head.py --model MODEL --output out.json --text russian=ru.txt
"""
from __future__ import annotations

import argparse
import json
from contextlib import closing, contextmanager
from functools import partial
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
ROWS = 16
WIDTHS = (1, 2, 4, 8, 16)  # Rows of a pass: what serving runs.
TEMPERATURES = (0.3, 0.6, 0.8, 1.0, 1.3)
LIMITS = ({}, {"top_p": 0.95}, {"top_k": 40}, {"min_p": 0.05})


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
    """Compares the two heads on 16 inputs of theirs, with the logits of the whole head beside them."""

    def __init__(self, screen) -> None:
        from hipengine.core.memory import copy_device_to_host, host_array_ptr, malloc

        self.screen, self.runtime = screen, screen.runtime
        self._read = lambda buffer, shape, dtype: self._get(copy_device_to_host, host_array_ptr, buffer, shape, dtype)
        self.vocabulary, self.signs = screen.sketch.vocabulary, screen.form.signs
        about, seconds, closer = screen.sketch._buffers[2:5]  # After the common direction and the signs.
        self.about = self._read(about, (self.vocabulary, 4), np.float32)
        self.seconds = self._read(seconds, (self.vocabulary, self.signs // 32), np.uint32)
        self.closer = self._read(closer, (self.vocabulary, 4), np.float32)
        self.lists = [malloc(ROWS * 64, runtime=self.runtime) for _ in range(2)]
        self.draws = 0

    def _get(self, copy, address, buffer, shape, dtype):
        out = np.empty(shape, dtype=dtype)
        copy(address(out), buffer, out.nbytes, runtime=self.runtime)
        return out

    def close(self) -> None:
        from hipengine.core.memory import free

        for buffer in self.lists:
            free(buffer, runtime=self.runtime)

    def _result(self, inputs: int, first: int, rows: int) -> np.ndarray:
        self.screen.launch(inputs + first * self.screen._stride, rows)
        if self.screen.tokens(rows) is None:
            return np.zeros(rows, dtype=np.uint64)
        return self._read(self.screen._results, (ROWS,), np.uint64)[:rows]

    def _draw(self, inputs: int, whole_logits: int) -> dict[str, np.ndarray]:
        """Draw one token from each row, with and without the whole row."""

        from hipengine.core.memory import DeviceBuffer
        from hipengine.generation.registry import GenerationRequest
        from hipengine.generation.sampling import RowSamplingState, select_listed_token, select_token

        rows = self._read(DeviceBuffer(whole_logits, ROWS * self.vocabulary * 4), (ROWS, self.vocabulary), np.float32)
        first, self.draws = self.draws, self.draws + ROWS
        temperatures = [TEMPERATURES[(first + n) % len(TEMPERATURES)] for n in range(ROWS)]
        self.screen.launch_draws(inputs, temperatures)
        out = {"temperature": np.array(temperatures), "draw_whole": np.zeros(ROWS, bool),
               "draw_different": np.zeros(ROWS, bool), "outside": np.zeros(ROWS)}
        for n, (near, temperature) in enumerate(zip(self.screen.shortlists(), temperatures, strict=True)):
            request = GenerationRequest(prompts=((1,),), max_tokens=1, temperature=temperature, ignore_eos=True,
                                        **{"top_p": 1.0, **LIMITS[(first + n) // 7 % len(LIMITS)]})
            token, listed = (choose(given, request, RowSamplingState(prompt_tokens=(1,), seed=first + n, row_index=0))
                             for choose, given in ((select_token, rows[n]), (select_listed_token, near)))
            out["draw_whole"][n] = listed is None
            out["draw_different"][n] = listed is not None and listed.token_id != token.token_id
            if near is not None:
                weight = float(np.exp((rows[n].astype(np.float64) - near.scores[0]) / temperature).sum())
                out["outside"][n] = max(0.0, abs(weight - near.weight) - near.error) / weight
        return out

    def __call__(self, whole: np.ndarray, inputs: int, whole_logits: int) -> dict[str, np.ndarray]:
        from hipengine.core.memory import DeviceBuffer

        by_rows = {width: np.concatenate([self._result(inputs, first, width) for first in range(0, ROWS, width)])
                   for width in WIDTHS}  # The last one leaves the upper bounds of all rows behind.
        best = by_rows[ROWS]
        found = np.where(best == 0, whole, (~best & 0xFFFFFFFF).astype(np.int64))  # After a fallback, the whole head's.
        count = self.signs // 32
        words = self._read(self.screen._queries, (ROWS, 8 + count * 6), np.uint32)
        query, planes = words[:, :8].view(np.float32).astype(np.float64), words[:, 8:].reshape(ROWS, count, 6)
        common, scale, offset, shift, reach = query[:, :5].T
        logits = np.empty((ROWS, 2))
        upper = np.empty(ROWS)
        size = self.vocabulary * 4
        row_floats = (self.vocabulary + 31) // 32 * 32
        for n in range(ROWS):
            for k, token in enumerate((whole[n], found[n])):
                logits[n, k] = self._read(DeviceBuffer(whole_logits + n * size + int(token) * 4, 4), (1,), np.float32)[0]
            upper[n] = self._read(
                DeviceBuffer(self.screen._upper.ptr + (n * row_floats + int(whole[n])) * 4, 4), (1,), np.float32)[0]
        about, closer = self.about[whole].astype(np.float64), self.closer[whole].astype(np.float64)
        first_estimate = upper - 1e-3 - about[:, 2] * reach
        product = (first_estimate - about[:, 0] * common) / about[:, 1]
        ones = np.bitwise_count(self.seconds[whole][:, :, None] & planes).sum(axis=1) @ (1 << np.arange(6))
        second = scale * 2.0 * ones + offset * (2.0 * closer[:, 3] - self.signs) + shift
        second_estimate = about[:, 0] * common + closer[:, 0] * (product + closer[:, 1] * second)
        length = reach / self.screen.DEVIATIONS
        self.screen.shortlist(inputs, ROWS, *(buffer.ptr for buffer in self.lists))
        self.runtime.device_synchronize()
        values = self._read(self.lists[1], (ROWS, 16), np.float32)
        return {
            "whole": whole, "found": found, "fallback": best == 0, "gap": values[:, 0] - values[:, 1],
            "behind": logits[:, 0] - logits[:, 1], "repeats": np.all(
                [(other == best) | (other == 0) | (best == 0) for other in by_rows.values()], axis=0),
            **{f"fallback_{width}": other == 0 for width, other in by_rows.items()},
            **{f"wrong_{width}": (other != 0) & ((~other & 0xFFFFFFFF).astype(np.int64) != whole)
               for width, other in by_rows.items()},
            "one": (logits[:, 0] - first_estimate) / (about[:, 2] * length),
            "two": (logits[:, 0] - second_estimate) / (closer[:, 2] * length),
            **self._draw(inputs, whole_logits),
        }


def read_nemochonk(runner, judge: Judge, tokens: list[int], positions: int, *, requests: int) -> dict[str, np.ndarray]:
    """Read ``positions`` tokens as so many prompts one after the other, and judge every row."""

    size, parts = runner.spec.hidden_size * 2, []
    each = positions // requests // ROWS * ROWS
    for request in range(requests):
        runner.reset()
        for at in range(request * each, (request + 1) * each, 512):
            part = tokens[at:min(at + 512, (request + 1) * each)]
            _, hidden = runner.forward_device(part, compute_logits=False, return_hidden=True)
            for first in range(0, len(part), ROWS):
                inputs, logits = hidden + first * size, runner.ws["logits"]
                with runner._arithmetic(True):  # The bits of the one-row head.
                    runner._gemm_f32(inputs, runner.weights.ptr("lm_head"), logits, ROWS, runner.spec.hidden_size, judge.vocabulary)
                parts.append(judge(np.array(runner.argmax_logits(logits, ROWS)), inputs, logits))
    return {name: np.concatenate([part[name] for part in parts]) for name in parts[0]}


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
            parts.append(judge(pass_.tokens, batch.head_scratch.mixed.ptr, batch.logits.ptr))
            batch.commit_check([count] * requests)
    finally:
        for slot, owner in enumerate(owners):
            batch.release(slot, owner)
    return {name: np.concatenate([part[name] for part in parts]) for name in parts[0]}


def figures(rows: dict[str, np.ndarray]) -> dict[str, object]:
    different = (rows["whole"] != rows["found"]) & ~rows["fallback"]
    return {
        "by_rows": {str(width): {
            "screen": int((~rows[f"fallback_{width}"]).sum()), "whole_head": int(rows[f"fallback_{width}"].sum()),
            "wrong": int(rows[f"wrong_{width}"].sum())} for width in WIDTHS},
        "positions": len(different), "tokens": len(np.unique(rows["whole"])), "different": int(different.sum()),
        "lost": int((different & (rows["behind"] > 1e-3)).sum()), "fallbacks": int(rows["fallback"].sum()),
        "close": int((rows["gap"] < 0.1).sum()), "not_repeated": int((~rows["repeats"]).sum()),
        "deviations": {name: {"mean": round(float(rows[name].mean()), 3), "std": round(float(rows[name].std()), 3),
                              "largest": round(float(rows[name].max()), 2)} for name in ("one", "two")},
        "draws": {"different": int(rows["draw_different"].sum()),
                  "whole": {at: round(float(rows["draw_whole"][rows["temperature"] == at].mean()), 3) for at in TEMPERATURES},
                  "outside": int((rows["outside"] > 0).sum()), "most_outside": float(rows["outside"].max())},
    }


def read_gemma4(runner, judge: Judge, tokens: list[int], positions: int, *, requests: int) -> dict[str, np.ndarray]:
    """Read ``positions`` tokens as so many prompts one after the other, 16 at a time, and judge every row."""

    parts, each = [], positions // requests // ROWS * ROWS
    for request in range(requests):
        runner.reset()
        for at in range(request * each, (request + 1) * each, ROWS):
            logits = runner.forward(tokens[at:at + ROWS], apply_softcap=False, logits_rows=ROWS, verification=True)
            parts.append(judge(logits.argmax(axis=1), runner._normalized.ptr, runner._logits.ptr))
    return {name: np.concatenate([part[name] for part in parts]) for name in parts[0]}


def read_inkling2(model, judge: Judge, tokens: list[int], positions: int, *, requests: int) -> dict[str, np.ndarray]:
    """Read ``positions`` tokens as so many prompts, and judge every row against the head of a single decode step."""

    from hipengine.core.memory import DeviceBuffer, copy_host_to_device, free, host_array_ptr, malloc

    projection, runtime, parts = model.projection, judge.runtime, []
    each, size = positions // requests // ROWS * ROWS, judge.vocabulary * 4
    inputs, logits = malloc(ROWS * judge.screen._stride, runtime=runtime), malloc(ROWS * size, runtime=runtime)
    matrix = projection._matrix(projection._head.name, judge.vocabulary)
    try:
        for request in range(requests):
            with closing(model.session(each)) as session:
                for at in range(0, each, 512):
                    part, captured = tokens[request * each + at:request * each + min(at + 512, each)], {}
                    model.prefill_with_taps(session, part, (), captured, logits=False)
                    hidden = np.ascontiguousarray(captured[len(model.plan.visits)], dtype=np.float32)
                    for first in range(0, len(part), ROWS):
                        rows = np.ascontiguousarray(hidden[first:first + ROWS])
                        copy_host_to_device(inputs, host_array_ptr(rows), rows.nbytes, runtime=runtime)
                        for n in range(ROWS):
                            projection._launch_projection(
                                inputs.ptr + n * judge.screen._stride, logits.ptr + n * size, 1, 1, matrix, None)
                        whole = judge._read(DeviceBuffer(logits.ptr, ROWS * size), (ROWS, judge.vocabulary), np.float32)
                        parts.append(judge(whole.argmax(axis=1), inputs.ptr, logits.ptr))
    finally:
        free(logits, runtime=runtime)
        free(inputs, runtime=runtime)
    return {name: np.concatenate([part[name] for part in parts]) for name in parts[0]}


def read_qwen35(session, judge: Judge, tokens: list[int], positions: int, *, requests: int) -> dict[str, np.ndarray]:
    """Read ``positions`` tokens as so many prompts one after the other, 16 at a time, and judge every row."""

    parts, each = [], positions // requests // ROWS * ROWS
    for request in range(requests):
        session.reset()
        session.prefill(tokens[request * each:request * each + ROWS], return_logits=False)
        for at in range(request * each + ROWS, (request + 1) * each, ROWS):
            session.verify_target_block(tokens[at:at + ROWS])
            (inputs, rows), logits = session._state_storage().head.source, session.block_logits()
            assert rows == ROWS
            whole = judge._read(logits, (ROWS, judge.vocabulary), np.float32) if logits.nbytes == ROWS * judge.vocabulary * 4 else (
                judge._read(type(logits)(logits.ptr, ROWS * judge.vocabulary * 4), (ROWS, judge.vocabulary), np.float32))
            parts.append(judge(whole.argmax(axis=1), inputs, logits.ptr))
    return {name: np.concatenate([part[name] for part in parts]) for name in parts[0]}


def read_hy4(generator, judge: Judge, tokens: list[int], positions: int, *, requests: int) -> dict[str, np.ndarray]:
    """Read ``positions`` tokens as so many prompts, 32 at a time, and judge every row."""

    from hipengine.core.memory import free, malloc

    parts, chunk = [], 2 * ROWS
    each = positions // requests // chunk * chunk
    logits = malloc(ROWS * judge.vocabulary * 4, runtime=judge.runtime)
    try:
        for request in range(requests):
            with closing(generator._make_session(each, each)) as session:
                session._buf["logits"] = logits.ptr  # With room for all rows of a pass here.

                def judge_all(count, pending, session=session):
                    session._screened = None
                    session._output_hidden(0, count, pending)
                    for first in range(0, count, ROWS):
                        whole = session._whole_scores(first, ROWS)
                        parts.append(judge(whole.argmax(axis=1), session._buf["y"] + first * judge.screen._stride, logits.ptr))

                session._output = judge_all
                for at in range(request * each, (request + 1) * each, chunk):
                    session.prefill_chunk(tokens[at:at + chunk])
    finally:
        free(logits, runtime=judge.runtime)
    return {name: np.concatenate([part[name] for part in parts]) for name in parts[0]}


@contextmanager
def opened(model: str, positions: int):
    """The model's tokenizer, its screen, and a function that reads a text and judges its rows."""

    from hipengine import LLM, SamplingParams
    from hipengine.generation.nemochonk import NemochonkGenerator
    from hipengine.kernels.hip_gfx1100.quant.gguf_screened_head import ScreenedHead
    from hipengine.generation.qwen4_exp_ar_batch import make_qwen4_exp_ar_batch_runner

    if Path(model).name.startswith(("Qwen3.5", "Qwen3.6", "Qwen3.8-27B")):
        from hipengine.runtime.gguf_launch_policy import LaunchDecisionOwner
        from hipengine.runtime.qwen35_gguf_runner import Qwen35GGUFResidentSession
        from hipengine.tokenization.gguf import Qwen35GGUFTokenizer
        from hipengine.loading.gguf import GGUFReader

        with closing(Qwen35GGUFResidentSession(
                model, max_sequence_length=positions + 32, launch_decision_owner=LaunchDecisionOwner(production=True))) as session:
            yield (Qwen35GGUFTokenizer.from_gguf_info(GGUFReader(model).info),
                   session.runner.weights.root("lm_head").greedy_head.screen, partial(read_qwen35, session))
        return
    nemochonk = (Path(model) / "params.json").exists()  # Its checkpoints have no config.json.
    any_cache = nemochonk or any(name in Path(model).name.lower() for name in ("inkling", "hy4"))
    options = {"max_sequence_length": positions + 16} if any_cache else {
        "kv_storage": "bf16", "max_sequence_length": 1024, "prefix_cache": "off"}
    with closing(LLM(model, max_active_requests=1, speculative_mtp_serving="off", **options)) as llm:
        llm.generate([(5, 6, 7)], SamplingParams(max_tokens=2, temperature=0))
        generator = llm._get_text_generator()
        if nemochonk:
            while not isinstance(generator, NemochonkGenerator):
                generator = generator.inner
            runner = generator._ensure_runner()
            yield generator.tokenizer, runner._screen, partial(read_nemochonk, runner)
            return
        if hasattr(getattr(getattr(generator, "model", None), "projection", None), "greedy_head_scores"):  # Inkling 2.
            with closing(ScreenedHead(generator.model.projection.head_sketch, ROWS)) as screen:
                yield SimpleNamespace(encode=generator.tokenize), screen, partial(read_inkling2, generator.model)
            return
        if getattr(getattr(generator, "weights", None), "head_screen", None) is not None:  # Hy4.1.
            yield SimpleNamespace(encode=generator.tokenize), generator.weights.head_screen, partial(read_hy4, generator)
            return
        if hasattr(generator, "verify_dense_exact"):  # Gemma 4.
            from hipengine.runtime.gemma4 import Gemma4Runner

            with closing(Gemma4Runner(weights=generator._ensure_runner().weights, capacity=positions + 16, max_block=ROWS,
                                      max_logits_rows=ROWS, verify_dense_exact=False, screened_head=True)) as runner:
                yield generator.tokenizer, runner._screen, partial(read_gemma4, runner)
            return
        with closing(make_qwen4_exp_ar_batch_runner(
                generator, state_slots=4, max_positions=positions + 16, check_rows=ROWS)) as batch:
            batch.screened_head = False  # The passes themselves use the whole head.
            yield generator.tokenizer, batch._screen, partial(read, batch)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--text", action="append", default=[], metavar="NAME=FILE", help="A further text, in UTF-8.")
    parser.add_argument("--positions", type=int, default=4096, help="Tokens of each text.")
    parser.add_argument("--long", type=int, default=8192, help="Tokens of the one long context.")
    args = parser.parse_args()
    texts = repository_texts() | {name: Path(path).read_text() for name, _, path in (item.partition("=") for item in args.text)}
    report, everything, started = {"model": Path(args.model).name, "texts": {}}, [], time.monotonic()
    with opened(args.model, max(args.long, args.positions)) as (tokenizer, screen, read_text):
        if screen is None:
            raise SystemExit("this model's output head has no screen")
        ids = {name: list(tokenizer.encode(text[:args.positions * 12])) for name, text in texts.items()}
        rng = np.random.default_rng(0)
        ids["random tokens"] = rng.integers(0, min(240000, screen.sketch.vocabulary), args.positions).tolist()
        with closing(Judge(screen)) as judge:
            jobs = [(name, tokens, min(len(tokens), args.positions), 4) for name, tokens in ids.items()]
            long = [token for name in ("python", "documents", "kernels") for token in ids[name]][:args.long]
            jobs.append(("one long context", long, len(long), 1))
            for name, tokens, positions, requests in jobs:
                if positions < 4 * ROWS:
                    print(f"{name}: too short, left out")
                    continue
                rows = read_text(judge, tokens, positions, requests=requests)
                everything.append(rows)
                report["texts"][name] = figures(rows)
                f = report["texts"][name]
                split = ", ".join(f"{width}: {n['screen']}/{n['whole_head']}/{n['wrong']}" for width, n in f["by_rows"].items())
                print(f"{name:18} {f['positions']:6} positions, {f['tokens']:5} tokens; rows by the screen/by the whole"
                      f" head/wrong by the screen in passes of {split}; lost {f['lost']}, close {f['close']},"
                      f" largest {f['deviations']['one']['largest']} / {f['deviations']['two']['largest']} deviations;"
                      f" draws {f['draws']}", flush=True)
    rows = {name: np.concatenate([part[name] for part in everything]) for name in everything[0]}
    report["all"], report["seconds"] = figures(rows), round(time.monotonic() - started)
    real = [part for name, part in zip(report["texts"], everything, strict=True) if name != "random tokens"]
    report["real_text"] = figures({name: np.concatenate([part[name] for part in real]) for name in real[0]})["by_rows"]
    normal = [0.0227501, 0.00134990, 3.16712e-5]
    report["all"]["share_beyond_2_3_4_deviations"] = {
        "one": [float((rows["one"] > k).mean()) for k in (2, 3, 4)],
        "two": [float((rows["two"] > k).mean()) for k in (2, 3, 4)], "normal": normal}
    print("real text", json.dumps(report["real_text"]))
    print("all", json.dumps(report["all"]))
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n")
    wrong = sum(passes["wrong"] for passes in report["all"]["by_rows"].values())
    return 1 if wrong or report["all"]["lost"] or report["all"]["not_repeated"] or report["all"]["draws"]["different"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
