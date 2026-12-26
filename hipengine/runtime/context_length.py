"""The context a model serves when the caller names none."""

from __future__ import annotations

from pathlib import Path

from hipengine.core.hip import get_hip_runtime

# Prompt scratch, logits and tokenizer buffers a request needs beside its history.
_SCRATCH_RESERVE = 4 << 30


def default_context_length(limit: int, bytes_per_token: int, weight_bytes: int, *, at_least: int = 1) -> int:
    """The model's own length, or what half the memory left beside its weights holds.

    The cap is memory, not a round number, so the same model gets a longer window
    on a larger card. It never leaves the machine with less free memory than the
    history itself takes. A caller may name a longer window: if it does not fit,
    the allocation says so. ``at_least`` is served even where memory looks short.
    """

    if bytes_per_token <= 0:
        return int(limit)
    try:
        free_bytes, total_bytes = get_hip_runtime().mem_get_info()
    except Exception:
        # No device to ask. Sizing happens when the history is allocated.
        return int(limit)
    budget = min(int(free_bytes), int(total_bytes)) - int(weight_bytes) - _SCRATCH_RESERVE
    return min(int(limit), max(int(at_least), budget // 2 // int(bytes_per_token)))


def weight_file_bytes(path) -> int:
    """Size of a checkpoint's weight files: a directory, one GGUF, or its numbered shards."""

    path = Path(path)
    if path.is_dir():
        files = [*path.glob("*.safetensors"), *path.glob("*.gguf")]
    else:
        stem, _, rest = path.name.partition("-00001-of-")
        files = path.parent.glob(f"{stem}-*-of-{rest}") if rest else [path]
    return sum(file.stat().st_size for file in files if file.is_file())


__all__ = ["default_context_length", "weight_file_bytes"]
