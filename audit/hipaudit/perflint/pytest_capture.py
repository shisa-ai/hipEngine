"""Invoke pytest unchanged, recording its collection and deselection outcomes."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest


class CollectionReceipt:
    def __init__(self):
        self.selected = []
        self.deselected = []
        self.collection_complete = False
        self.exitstatus = None

    def pytest_collection_finish(self, session):
        self.selected = [item.nodeid for item in session.items]
        self.collection_complete = True

    def pytest_deselected(self, items):
        self.deselected.extend(item.nodeid for item in items)

    def pytest_sessionfinish(self, session, exitstatus):
        self.exitstatus = int(exitstatus)


def main():
    output, *args = sys.argv[1:]
    plugin = CollectionReceipt()
    result = pytest.main(args, plugins=[plugin])
    Path(output).write_text(json.dumps(vars(plugin), indent=2, sort_keys=True) + "\n")
    return int(result)


if __name__ == "__main__":
    raise SystemExit(main())
