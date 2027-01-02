"""A long English text that stays the same. Documents under ``docs/`` change, and answers near a tie change with them."""
import json
from pathlib import Path


def long_text() -> str:
    """About 3,900 tokens, or 2,000 words, of the load benchmark's first document."""

    prompts = json.loads((Path(__file__).parents[1] / "benchmarks/prompts/load-v1.json").read_text(encoding="utf-8"))
    return prompts["prompts"]["doc"][0]["text"]
