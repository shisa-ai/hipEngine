#!/usr/bin/env python3
"""Audit target/draft checkpoints for MTP availability and tokenizer parity."""

from __future__ import annotations

import argparse
import json
import sys
from hipengine.speculative.draft_audit import (
    AUDIT_SCHEMA,
    audit_draft_compatibility,
    audit_target_checkpoint,
    find_draft_candidates,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--target",
        required=True,
        help="Target checkpoint path (HF directory, safetensors file, or GGUF file/directory).",
    )
    parser.add_argument(
        "--draft",
        action="append",
        default=[],
        help="Draft checkpoint path; repeat for multiple candidates.",
    )
    parser.add_argument(
        "--search",
        metavar="FAMILY",
        help="Search the Hugging Face hub for draft/MTP checkpoints for this family.",
    )
    parser.add_argument("--limit", type=int, default=100, help="Hub search result limit.")
    parser.add_argument("--timeout", type=float, default=15.0, help="Hub request timeout (s).")
    parser.add_argument(
        "--revision",
        help="Pinned revision for remote Hugging Face repo ids (defaults to the model API sha).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    hub_search = None
    if args.search:
        try:
            hub_search = find_draft_candidates(
                args.search, limit=args.limit, timeout=args.timeout
            )
        except Exception as error:  # noqa: BLE001 - report network failures in output
            hub_search = {
                "family": args.search,
                "queries": {},
                "matches": [],
                "error": f"{type(error).__name__}: {error}",
            }
    target = audit_target_checkpoint(
        args.target, revision=args.revision, timeout=args.timeout
    )
    drafts = [
        audit_draft_compatibility(
            args.target,
            draft,
            hub_search=hub_search,
            timeout=args.timeout,
        )
        for draft in args.draft
    ]
    output = {
        "schema": AUDIT_SCHEMA,
        "target": target,
        "drafts": drafts,
        "hub_search": hub_search,
    }
    json.dump(output, sys.stdout, indent=2, sort_keys=False)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
