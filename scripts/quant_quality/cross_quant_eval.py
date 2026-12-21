#!/usr/bin/env python3
"""Score a list of external quant files on one committed teacher-logit fixture.

Two subcommands implement the cross-publisher normalization workflow:

``capture``
    Teacher-force a fixed prompt set through one reference model and write a
    compact top-k log-probability fixture (JSON) plus model/build/eval-set
    provenance.  The teacher continuation is greedy; the fixture stores true
    full-vocabulary top-k log-probs, the target token for PPL, and top-k mass.

``score``
    Score every ``--model`` file through the same engine build on that exact
    fixture.  Every file is teacher-forced through the fixture's prompt and
    target token IDs, so files are compared on the same scored positions,
    estimator, top-k and vocab size.  The report records each file's full
    SHA-256, size, resolved engine identity, fixture SHA-256, eval-set identity
    and engine build.

Never compare a publisher's printed KL/top-1/PPL with these numbers unless the
publisher's file was re-scored here on this fixture; publisher eval sets and
scored positions differ.  Use ``--from-position`` on both capture and score to
match a different position convention (for example llama.cpp's second-half
scoring).

Example::

    uv run python scripts/quant_quality/cross_quant_eval.py capture \\
        --model /models/gguf/qwen35-08b/Qwen3.5-0.8B-Q8_0.gguf \\
        --prompts benchmarks/prompts/cross-quant-eval-smoke-v1.jsonl \\
        --steps 8 --top-k 16 --max-sequence-length 512 \\
        --output benchmarks/fixtures/teacher_logits/qwen35-08b-q8-ref-smoke-v1.json

    uv run python scripts/quant_quality/cross_quant_eval.py score \\
        --fixture benchmarks/fixtures/teacher_logits/qwen35-08b-q8-ref-smoke-v1.json \\
        --model /models/gguf/qwen35-08b/Qwen3.5-0.8B-Q8_0.gguf \\
        --model /models/gguf/qwen35-08b/Qwen3.5-0.8B-UD-Q4_K_XL.gguf \\
        --output /tmp/cross-quant-eval.json
"""

from __future__ import annotations

import argparse
from contextlib import closing, contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Iterator, Mapping, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hipengine.benchmark.cross_quant_eval import (  # noqa: E402
    DEFAULT_SCORING_POSITIONS,
    DEFAULT_TOP_K,
    KL_ESTIMATOR,
    RESULT_KIND,
    RESULT_SCHEMA_VERSION,
    SCORED_POSITION_RULE,
    build_teacher_fixture,
    compare_window_and_cut_logits,
    file_sha256,
    load_teacher_fixture,
    model_file_identity,
    repo_build_identity,
    score_teacher_fixture_logits,
    teacher_fixture_eval_set_sha256,
)
from scripts.quality_gate import GateError, _close, build_arm, forcing_runner  # noqa: E402


def _row(logits: Any) -> np.ndarray:
    array = np.asarray(logits, dtype=np.float32)
    if array.ndim == 2 and array.shape[0] == 1:
        array = array[0]
    if array.ndim != 1 or array.size == 0:
        raise GateError(f"teacher-forced logits must be one nonempty row, got shape {array.shape}")
    if not np.isfinite(array).all():
        raise GateError("teacher-forced logits contain non-finite values")
    return np.ascontiguousarray(array, dtype=np.float32)


class _RunnerBackend:
    """Teacher forcing through a generator's reset/prefill/step runner."""

    def __init__(self, runner: Any) -> None:
        self.runner = runner

    def _prefill(self, prompt_ids: Sequence[int], steps: int) -> np.ndarray:
        self.runner.reset()
        sized = getattr(self.runner, "prefill_for_scoring", None)
        result = (
            sized(list(prompt_ids), steps=int(steps))
            if callable(sized)
            else self.runner.prefill(list(prompt_ids))
        )
        return _row(result.logits)

    def _step(self, token_id: int) -> np.ndarray:
        return _row(self.runner.step(int(token_id)).logits)

    def greedy_logits(self, prompt_ids: Sequence[int], steps: int) -> tuple[list[int], np.ndarray]:
        row = self._prefill(prompt_ids, max(0, int(steps) - 1))
        targets: list[int] = []
        rows: list[np.ndarray] = []
        for index in range(int(steps)):
            rows.append(row)
            token = int(np.argmax(row))
            targets.append(token)
            if index + 1 < int(steps):
                row = self._step(token)
        return targets, np.stack(rows, axis=0)

    def logits_for_sequence(
        self, prompt_ids: Sequence[int], target_ids: Sequence[int]
    ) -> np.ndarray:
        if not target_ids:
            raise ValueError("target_ids must be nonempty")
        row = self._prefill(prompt_ids, len(target_ids) - 1)
        rows = [row]
        for previous in target_ids[:-1]:
            rows.append(self._step(int(previous)))
        return np.stack(rows, axis=0)


class _Qwen35SessionBackend:
    """Teacher forcing through the resident Qwen3.5 GGUF session."""

    def __init__(self, session: Any) -> None:
        self.session = session

    def _prefill(self, prompt_ids: Sequence[int], steps: int) -> np.ndarray:
        del steps
        self.session.reset()
        result = self.session.prefill(list(prompt_ids), return_logits=True)
        return _row(result.logits)

    def _step(self, token_id: int) -> np.ndarray:
        result = self.session.step(int(token_id), return_logits=True)
        return _row(result.logits)

    def greedy_logits(self, prompt_ids: Sequence[int], steps: int) -> tuple[list[int], np.ndarray]:
        row = self._prefill(prompt_ids, max(0, int(steps) - 1))
        targets: list[int] = []
        rows: list[np.ndarray] = []
        for index in range(int(steps)):
            rows.append(row)
            token = int(np.argmax(row))
            targets.append(token)
            if index + 1 < int(steps):
                row = self._step(token)
        return targets, np.stack(rows, axis=0)

    def logits_for_sequence(
        self, prompt_ids: Sequence[int], target_ids: Sequence[int]
    ) -> np.ndarray:
        if not target_ids:
            raise ValueError("target_ids must be nonempty")
        row = self._prefill(prompt_ids, len(target_ids) - 1)
        rows = [row]
        for previous in target_ids[:-1]:
            rows.append(self._step(int(previous)))
        return np.stack(rows, axis=0)


class _InklingSessionBackend:
    """Teacher forcing through an Inkling GGUF session's block API."""

    def __init__(self, generator: Any) -> None:
        self.generator = generator

    def _prefill_prompt(self, session: Any, prompt_ids: Sequence[int]) -> np.ndarray:
        width = int(self.generator.prefill_block_width)
        if width < 1:
            raise GateError("Inkling prefill_block_width must be positive")
        scores: Any = None
        for start in range(0, len(prompt_ids), width):
            block = [int(token) for token in prompt_ids[start : start + width]]
            final = start + len(block) == len(prompt_ids)
            if len(block) == 1:
                scores = session.step(block[0], logits=final)
            else:
                scores = session.prefill_block(block, logits=final)
        return _row(scores)

    def greedy_logits(self, prompt_ids: Sequence[int], steps: int) -> tuple[list[int], np.ndarray]:
        length = len(prompt_ids) + int(steps)
        if length > int(self.generator.max_sequence_length):
            raise GateError("prompt and teacher steps exceed Inkling max_sequence_length")
        targets: list[int] = []
        rows: list[np.ndarray] = []
        with closing(self.generator.model.session(length - 1)) as session:
            scores = self._prefill_prompt(session, prompt_ids)
            for index in range(int(steps)):
                rows.append(scores)
                token = int(np.argmax(scores))
                targets.append(token)
                if index + 1 < int(steps):
                    scores = _row(session.step(token))
        return targets, np.stack(rows, axis=0)

    def logits_for_sequence(
        self, prompt_ids: Sequence[int], target_ids: Sequence[int]
    ) -> np.ndarray:
        if not target_ids:
            raise ValueError("target_ids must be nonempty")
        length = len(prompt_ids) + len(target_ids)
        if length > int(self.generator.max_sequence_length):
            raise GateError("prompt and target tokens exceed Inkling max_sequence_length")
        with closing(self.generator.model.session(length - 1)) as session:
            rows = [self._prefill_prompt(session, prompt_ids)]
            if len(target_ids) > 1 and hasattr(self.generator, "prepare_decode"):
                self.generator.prepare_decode(session)
            for previous in target_ids[:-1]:
                rows.append(_row(session.step(int(previous))))
        return np.stack(rows, axis=0)


@dataclass
class _EngineHandle:
    backend: Any
    identity: dict[str, Any]
    surface: str
    generator: Any
    file_metadata: dict[str, Any]


@contextmanager
def _qwen35_session_backend(
    generator: Any, max_sequence_length: int
) -> Iterator[_Qwen35SessionBackend]:
    if not callable(getattr(generator, "prepare", None)) or not callable(
        getattr(generator, "_resident_session_scope", None)
    ):
        raise GateError(
            "Qwen35 GGUF generator does not expose the resident session scope; "
            "cannot teacher-force full logits"
        )
    generator.prepare(max_sequence_length=int(max_sequence_length))
    shared_runner = generator._get_shared_runner()
    with generator._resident_session_scope(
        shared_runner=shared_runner,
        pool_name="cross_quant_eval",
        max_sequence_length=int(max_sequence_length),
    ) as (session, _reused):
        yield _Qwen35SessionBackend(session)


def _gguf_file_metadata(model_path: str | Path) -> dict[str, Any]:
    path = Path(model_path)
    try:
        from hipengine.loading import load_gguf_index

        if path.is_file():
            info = load_gguf_index(path)
        else:
            from hipengine.loading.gguf import discover_gguf_files

            files = discover_gguf_files(path)
            if not files:
                return {}
            info = load_gguf_index(files[0])
        return {
            "architecture": getattr(info, "architecture", None),
            "file_type_name": getattr(info, "file_type_name", None),
            "vocab_size": getattr(info, "vocab_size", None),
        }
    except Exception:
        return {}


@contextmanager
def _open_engine(
    model_path: str | Path,
    *,
    backend: str,
    quant: str,
    profile: str,
    max_sequence_length: int,
) -> Iterator[_EngineHandle]:
    from scripts.quality_gate import _inkling_session_api

    generator, identity = build_arm(
        str(model_path),
        backend=backend,
        quant=quant,
        profile=profile,
        max_sequence_length=int(max_sequence_length),
    )
    file_metadata = _gguf_file_metadata(model_path)
    try:
        if type(generator).__name__ == "Qwen35GGUFBringupGenerator":
            with _qwen35_session_backend(generator, int(max_sequence_length)) as session_backend:
                yield _EngineHandle(
                    backend=session_backend,
                    identity=identity,
                    surface="qwen35_resident_session_scope",
                    generator=generator,
                    file_metadata=file_metadata,
                )
        elif _inkling_session_api(generator):
            yield _EngineHandle(
                backend=_InklingSessionBackend(generator),
                identity=identity,
                surface="inkling_gguf_session",
                generator=generator,
                file_metadata=file_metadata,
            )
        else:
            runner = forcing_runner(generator)
            yield _EngineHandle(
                backend=_RunnerBackend(runner),
                identity=identity,
                surface=f"{type(generator).__name__}.runner",
                generator=generator,
                file_metadata=file_metadata,
            )
    finally:
        _close(generator)


def _quant_label(identity: Mapping[str, Any], file_metadata: Mapping[str, Any]) -> Any:
    file_type = file_metadata.get("file_type_name")
    if isinstance(file_type, str) and file_type.upper().startswith("MOSTLY_"):
        return "gguf_" + file_type.split("_", 1)[1].lower()
    return identity.get("quant")


def _display_path(path: Path) -> str:
    resolved = path.resolve()
    try:
        return str(resolved.relative_to(ROOT))
    except ValueError:
        return str(resolved)


def _load_prompt_rows(path: Path, limit: int | None) -> list[dict[str, Any]]:
    rows = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict) or not str(row.get("id", "")).strip():
            raise GateError(f"{path}:{line_number}: prompt row needs a nonempty id")
        rows.append(row)
    if limit is not None:
        rows = rows[: int(limit)]
    if not rows:
        raise GateError(f"{path}: no prompt rows")
    ids = [str(row["id"]) for row in rows]
    if len(set(ids)) != len(ids):
        raise GateError(f"{path}: duplicate prompt ids")
    return rows


def _encode_capture_prompt(handle: _EngineHandle, row: Mapping[str, Any]) -> list[int]:
    if "prompt_ids" in row:
        ids = row["prompt_ids"]
        if not isinstance(ids, list) or not ids or any(type(token) is not int or token < 0 for token in ids):
            raise GateError(f"prompt {row['id']!r} has invalid prompt_ids")
        return [int(token) for token in ids]
    tokenizer = getattr(handle.generator, "tokenizer", None)
    encode = getattr(tokenizer, "encode", None) or getattr(handle.generator, "tokenize", None)
    if not callable(encode):
        raise GateError(
            f"generator {type(handle.generator).__name__} exposes no tokenizer.encode; "
            "supply prompt_ids in the prompt source"
        )
    if "text" in row:
        text = str(row["text"])
        return [int(token) for token in encode(text)]
    if "messages" in row:
        render = getattr(handle.generator, "render_chat_prompt", None)
        if not callable(render):
            raise GateError(
                f"generator {type(handle.generator).__name__} exposes no render_chat_prompt; "
                "use text or prompt_ids in the prompt source"
            )
        text = render(list(row["messages"]), enable_thinking=False)
        return [int(token) for token in encode(text)]
    raise GateError(f"prompt {row['id']!r} needs prompt_ids, text or messages")


def capture(args: argparse.Namespace) -> int:
    prompts_path = Path(args.prompts).resolve()
    prompt_rows = _load_prompt_rows(prompts_path, args.limit)
    model_path = Path(args.model).resolve()
    if not model_path.exists():
        raise GateError(f"reference model does not exist: {model_path}")
    build_identity = repo_build_identity(ROOT)
    model_identity = model_file_identity(model_path)
    output_path = Path(args.output).resolve()

    with _open_engine(
        model_path,
        backend=args.backend,
        quant=args.quant,
        profile=args.execution_profile,
        max_sequence_length=args.max_sequence_length,
    ) as handle:
        sequences = []
        vocab_size: int | None = None
        target_rules: set[str] = set()
        for row in prompt_rows:
            prompt_ids = _encode_capture_prompt(handle, row)
            started = time.perf_counter()
            if "target_ids" in row:
                raw_targets = row["target_ids"]
                if (
                    not isinstance(raw_targets, list)
                    or not raw_targets
                    or any(type(token) is not int or token < 0 for token in raw_targets)
                ):
                    raise GateError(f"prompt {row['id']!r} has invalid target_ids")
                target_ids = [int(token) for token in raw_targets]
                length = len(prompt_ids) + len(target_ids)
                if length > int(args.max_sequence_length):
                    raise GateError(
                        f"prompt {row['id']!r} plus {len(target_ids)} target tokens needs "
                        f"{length} tokens, exceeding max_sequence_length "
                        f"{args.max_sequence_length}"
                    )
                logits = handle.backend.logits_for_sequence(prompt_ids, target_ids)
                target_rules.add("explicit target_ids teacher-forced")
            else:
                length = len(prompt_ids) + int(args.steps)
                if length > int(args.max_sequence_length):
                    raise GateError(
                        f"prompt {row['id']!r} plus {args.steps} steps needs {length} tokens, "
                        f"exceeding max_sequence_length {args.max_sequence_length}"
                    )
                target_ids, logits = handle.backend.greedy_logits(prompt_ids, int(args.steps))
                target_rules.add("greedy argmax teacher continuation")
            if vocab_size is None:
                vocab_size = int(logits.shape[1])
            elif int(logits.shape[1]) != vocab_size:
                raise GateError("reference logits vocabulary changed between prompts")
            sequences.append(
                {
                    "id": str(row["id"]),
                    "category": str(row.get("category", "uncategorized")),
                    "prompt_ids": prompt_ids,
                    "target_ids": target_ids,
                    "logits": logits,
                }
            )
            print(
                f"[capture] {row['id']}: {len(prompt_ids)} prompt + {len(target_ids)} targets, "
                f"vocab {logits.shape[1]} ({time.perf_counter() - started:.1f}s)",
                flush=True,
            )
        identity = handle.identity
        surface = handle.surface
        file_metadata = handle.file_metadata
        assert vocab_size is not None
        eval_set = {
            "name": args.eval_name or f"cross-quant-eval:{prompts_path.stem}",
            "prompt_source": _display_path(prompts_path),
            "prompt_source_sha256": file_sha256(prompts_path),
            "prompt_count": len(prompt_rows),
            "rendering": args.rendering or "raw text tokenized by the reference model tokenizer",
            "target_rule": (
                next(iter(target_rules))
                if len(target_rules) == 1
                else "mixed: " + ", ".join(sorted(target_rules))
            ),
            "scoring_positions": {
                "from_position": int(args.from_position),
                "rule": SCORED_POSITION_RULE,
            },
        }
        fixture = build_teacher_fixture(
            sequences,
            fixture_id=args.fixture_id or f"{prompts_path.stem}-{model_path.stem}",
            description=args.description or "Cross-quant teacher-logit fixture",
            eval_set=eval_set,
            reference_model={
                **model_identity,
                "quant": _quant_label(identity, file_metadata),
                "resolved_quant": identity.get("quant"),
                "model": identity.get("model"),
                **file_metadata,
            },
            reference_runtime={
                **identity,
                "surface": surface,
                "engine_build": build_identity,
            },
            vocab_size=vocab_size,
            top_k=int(args.top_k),
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(fixture, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    eval_sha = teacher_fixture_eval_set_sha256(fixture)
    print(
        f"wrote {output_path} ({len(fixture['sequences'])} sequences, "
        f"{sum(len(s['target_ids']) for s in fixture['sequences'])} positions, "
        f"top_k={fixture['top_k']}, vocab={fixture['vocab_size']})"
    )
    print(
        f"fixture_sha256={file_sha256(output_path)} eval_set_sha256={eval_sha} "
        f"reference_quant={fixture['reference_model'].get('quant')} "
        f"file_type={fixture['reference_model'].get('file_type_name')}"
    )
    return 0


def _resolved_from_position(fixture: Mapping[str, Any], override: int | None) -> int:
    if override is not None:
        return int(override)
    scoring = fixture.get("eval_set", {}).get("scoring_positions", {})
    return int(scoring.get("from_position", 0))


def score(args: argparse.Namespace) -> int:
    fixture_path = Path(args.fixture).resolve()
    fixture = load_teacher_fixture(fixture_path)
    fixture_sha = file_sha256(fixture_path)
    eval_set_sha = teacher_fixture_eval_set_sha256(fixture)
    effective_from = _resolved_from_position(fixture, args.from_position)
    if effective_from < 0:
        raise GateError("--from-position must be nonnegative")
    build_identity = repo_build_identity(ROOT)
    model_paths = [Path(path).resolve() for path in args.model]
    if not model_paths:
        raise GateError("at least one --model is required")
    seen_paths: set[Path] = set()
    for path in model_paths:
        if path in seen_paths:
            raise GateError(f"duplicate --model path: {path}")
        seen_paths.add(path)
        if not path.exists():
            raise GateError(f"model path does not exist: {path}")

    entries = []
    for model_path in model_paths:
        started = time.perf_counter()
        model_identity = model_file_identity(model_path)
        with _open_engine(
            model_path,
            backend=args.backend,
            quant=args.quant,
            profile=args.execution_profile,
            max_sequence_length=args.max_sequence_length,
        ) as handle:
            candidate_logits: dict[str, np.ndarray] = {}
            for sequence in fixture["sequences"]:
                logits = handle.backend.logits_for_sequence(
                    sequence["prompt_ids"], sequence["target_ids"]
                )
                if int(logits.shape[1]) != int(fixture["vocab_size"]):
                    raise GateError(
                        f"{model_path}: candidate vocabulary {logits.shape[1]} does not match "
                        f"fixture vocabulary {fixture['vocab_size']}"
                    )
                candidate_logits[sequence["id"]] = logits
            if bool(args.window_sequence) != bool(args.cut_sequence):
                raise GateError(
                    "--window-sequence and --cut-sequence must be supplied together"
                )
            if args.window_sequence and args.cut_sequence:
                combined = compare_window_and_cut_logits(
                    fixture,
                    candidate_logits,
                    window_sequence_id=str(args.window_sequence),
                    cut_sequence_id=str(args.cut_sequence),
                    from_position=effective_from,
                )
                metrics = combined["metrics"]
                metrics["window_cut"] = combined["window_cut"]
            else:
                metrics = score_teacher_fixture_logits(
                    fixture,
                    candidate_logits,
                    from_position=effective_from,
                    include_position_rows=bool(args.include_per_position),
                )
            entry = {
                "model_file": model_identity,
                "quant": _quant_label(handle.identity, handle.file_metadata),
                "resolved": handle.identity,
                "surface": handle.surface,
                "file_metadata": handle.file_metadata,
                "metrics": metrics,
                "elapsed_seconds": round(time.perf_counter() - started, 3),
            }
        entries.append(entry)
        print(
            f"[score] {model_path.name}: KL@topk={metrics['mean_kl_topk_nats']:.6f} "
            f"top1={metrics['top1_agreement_pct']:.2f}% ppl={metrics['ppl']:.4f} "
            f"teacher_mass={metrics['teacher_mass']['mean']:.4f} "
            f"rows={metrics['rows']} ({entry['elapsed_seconds']:.1f}s)",
            flush=True,
        )
        mass_buckets = metrics.get("teacher_mass_buckets")
        if isinstance(mass_buckets, dict):
            def _fmt(bucket):
                if not bucket or not bucket.get("rows"):
                    return "rows=0"
                return (
                    f"rows={bucket['rows']} KL@topk={bucket['mean_kl_topk_nats']:.6f} "
                    f"mass={bucket['mean_teacher_mass']:.4f}"
                )
            print(
                f"  teacher-mass buckets (>{mass_buckets['high_mass_threshold']}): "
                f"all=[{_fmt(mass_buckets['all_positions'])}] "
                f"high_pos=[{_fmt(mass_buckets['high_mass_positions'])}] "
                f"high_seq={mass_buckets['high_mass_sequences']['sequence_ids']} "
                f"[{_fmt(mass_buckets['high_mass_sequences'])}]",
                flush=True,
            )
            prompt_mask = mass_buckets.get("prompt_mask")
            if isinstance(prompt_mask, dict):
                print(
                    f"  prompt-mask buckets: prompt=[{_fmt(prompt_mask['prompt_positions'])}] "
                    f"non_prompt=[{_fmt(prompt_mask['non_prompt_positions'])}] "
                    f"unmasked_rows={prompt_mask['unmasked_rows']}",
                    flush=True,
                )
        for label, bucket in metrics["position_buckets"].items():
            if bucket["rows"]:
                print(
                    f"  bucket {label:>7}: rows={bucket['rows']} "
                    f"KL@topk={bucket['mean_kl']:.6f} "
                    f"top1={bucket['top1_agreement_pct']:.2f}% "
                    f"NLL={bucket['mean_nll']:.4f}",
                    flush=True,
                )
        if "window_cut" in metrics:
            comparison = metrics["window_cut"]
            print(
                f"  window-vs-cut: matched={comparison['matched_tokens']} "
                f"offset={comparison['cut_offset']}",
                flush=True,
            )
            for label, bucket in comparison["delta"]["buckets"].items():
                if bucket["rows"]:
                    print(
                        f"    delta {label:>7}: rows={bucket['rows']} "
                        f"dKL={bucket['mean_kl_delta']:+.6f} "
                        f"dNLL={bucket['mean_nll_delta']:+.4f}",
                        flush=True,
                    )

    report = {
        "schema": RESULT_SCHEMA_VERSION,
        "kind": RESULT_KIND,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "command": [Path(sys.argv[0]).name, *sys.argv[1:]],
        "fixture": {
            "path": _display_path(fixture_path),
            "file_sha256": fixture_sha,
            "fixture_id": fixture["fixture_id"],
            "eval_set_sha256": eval_set_sha,
            "eval_set": fixture["eval_set"],
            "reference_model": fixture.get("reference_model"),
            "reference_runtime": fixture.get("reference_runtime"),
            "top_k": fixture["top_k"],
            "kl_estimator": fixture["kl_estimator"],
            "vocab_size": fixture["vocab_size"],
            "sequences": [
                {
                    "id": sequence["id"],
                    "category": sequence["category"],
                    "prompt_tokens": len(sequence["prompt_ids"]),
                    "target_tokens": len(sequence["target_ids"]),
                }
                for sequence in fixture["sequences"]
            ],
        },
        "engine_build": build_identity,
        "scored_positions": {
            "from_position": effective_from,
            "rule": SCORED_POSITION_RULE,
        },
        "common_options": {
            "backend": args.backend,
            "quant": args.quant,
            "execution_profile": args.execution_profile,
            "max_sequence_length": int(args.max_sequence_length),
        },
        "same_fixture_build": True,
        "comparison_scope": (
            "Every file was re-scored on this exact fixture with this engine build; "
            "do not compare these values directly with publisher-printed numbers from "
            "another eval set or engine build."
        ),
        "models": entries,
    }
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(
        f"wrote {output_path} ({len(entries)} files, fixture_sha256={fixture_sha}, "
        f"eval_set_sha256={eval_set_sha}, head={build_identity['head'][:12]})"
    )
    return 0


def _add_common_engine_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--backend", default="auto")
    parser.add_argument("--quant", default="auto")
    parser.add_argument("--execution-profile", default="production")
    parser.add_argument("--max-sequence-length", type=int, default=512)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    capture_parser = sub.add_parser("capture", help="capture a compact teacher-logit fixture")
    capture_parser.add_argument("--model", required=True, help="reference GGUF file or directory")
    capture_parser.add_argument("--prompts", type=Path, required=True, help="prompt JSONL")
    capture_parser.add_argument("--output", type=Path, required=True)
    capture_parser.add_argument("--steps", type=int, default=8)
    capture_parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    capture_parser.add_argument("--limit", type=int, default=None)
    capture_parser.add_argument("--from-position", type=int, default=0)
    capture_parser.add_argument("--fixture-id", default=None)
    capture_parser.add_argument("--eval-name", default=None)
    capture_parser.add_argument("--description", default=None)
    capture_parser.add_argument("--rendering", default=None)
    _add_common_engine_args(capture_parser)
    capture_parser.set_defaults(func=capture)

    score_parser = sub.add_parser("score", help="score one or more quant files on a fixture")
    score_parser.add_argument("--fixture", type=Path, required=True)
    score_parser.add_argument(
        "--model",
        action="append",
        required=True,
        help="quant file or directory; repeat for each external file",
    )
    score_parser.add_argument("--output", type=Path, required=True)
    score_parser.add_argument(
        "--from-position",
        type=int,
        default=None,
        help="override fixture scoring_positions.from_position",
    )
    score_parser.add_argument(
        "--include-per-position",
        action="store_true",
        help="include per-position rows in the metrics JSON",
    )
    score_parser.add_argument(
        "--window-sequence",
        default=None,
        help="window sequence id for window-vs-cut comparison (requires --cut-sequence)",
    )
    score_parser.add_argument(
        "--cut-sequence",
        default=None,
        help="fresh cut sequence id for window-vs-cut comparison (requires --window-sequence)",
    )
    _add_common_engine_args(score_parser)
    score_parser.set_defaults(func=score)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if getattr(args, "steps", 1) < 1:
        print("--steps must be positive", file=sys.stderr)
        return 2
    if getattr(args, "top_k", 1) < 1:
        print("--top-k must be positive", file=sys.stderr)
        return 2
    if getattr(args, "max_sequence_length", 1) < 1:
        print("--max-sequence-length must be positive", file=sys.stderr)
        return 2
    try:
        return int(args.func(args))
    except (GateError, ValueError, OSError, RuntimeError) as error:
        print(f"cross-quant eval failed: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
