"""Locate the original 30B weights used by the Muse Glimmer 1.0 live oracles."""
from __future__ import annotations

import os
from pathlib import Path


DIRECTORY = Path(os.environ.get("HIPENGINE_TEST_MUSE_GLIMMER_DIR", "/models/gguf/Muse-Glimmer-30B-GGUF"))
TARGET = DIRECTORY / "Muse-Glimmer-30B-KQuant-17GB-Q4_K_M.gguf"
DRAFT = DIRECTORY / "dflash-Muse-Glimmer-30B-Q4_K_M.gguf"


def prefix_pair() -> tuple[Path, Path]:
    """The prefix suite also accepts 1.5, unless the caller explicitly selects 1.0."""
    if "HIPENGINE_TEST_MUSE_GLIMMER_DIR" not in os.environ and not (TARGET.is_file() and DRAFT.is_file()):
        root = Path("/models/gguf/Muse-Glimmer-1.5-30B-GGUF")
        target = root / "Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf"
        draft = root / "dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf"
        if target.is_file() and draft.is_file():
            return target, draft
    return TARGET, DRAFT
