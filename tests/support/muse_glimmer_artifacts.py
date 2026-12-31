"""Locate the matching target and draft for each Muse Glimmer live oracle."""
from __future__ import annotations

import os
from pathlib import Path


DIRECTORY = Path(os.environ.get("HIPENGINE_TEST_MUSE_GLIMMER_DIR", "/models/gguf/Muse-Glimmer-30B-GGUF"))
TARGET = DIRECTORY / "Muse-Glimmer-30B-KQuant-17GB-Q4_K_M.gguf"
DRAFT = DIRECTORY / "dflash-Muse-Glimmer-30B-Q4_K_M.gguf"


def _glimmer15_pair() -> tuple[Path, Path]:
    # Prefer a pair in one directory, then a target for the AR-only tests.
    pairs = [(root / 'Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf', root / 'dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf')
             for root in (Path('/models/gguf/Muse-Glimmer-1.5-30B-GGUF'),
                          Path('/models/gguf/unsloth-Muse-Glimmer-1.5-30B-GGUF'))]
    return max(pairs, key=lambda pair: (pair[0].is_file(), pair[1].is_file()))


TARGET_15, DRAFT_15 = _glimmer15_pair()
SOLOSPEC_15 = Path('/models/solospec/Muse-Glimmer-1.5-30B-SoloSpec-GGUF/Muse-Glimmer-1.5-30B-SoloSpec-F16.gguf')


def prefix_pair() -> tuple[Path, Path]:
    """The prefix suite also accepts 1.5, unless the caller explicitly selects 1.0."""
    if "HIPENGINE_TEST_MUSE_GLIMMER_DIR" not in os.environ and not (TARGET.is_file() and DRAFT.is_file()):
        if TARGET_15.is_file() and DRAFT_15.is_file():
            return TARGET_15, DRAFT_15
    return TARGET, DRAFT
