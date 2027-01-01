"""The table of what drafts bring, from the cells of the load benchmark."""
import importlib.util
import json
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("drafting_gain", Path(__file__).parents[1] / "scripts/drafting_gain.py")
gain = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gain)
ENGINES = ["--engine", "ours=on/off", "--engine", "theirs=their-on/their-off"]


def _cell(arm, speed, kind="code", requests=4, **more):
    return {"arm": arm, "kind": kind, "tokens_per_second": speed, "requests_at_once": requests, **more}


def test_medians_over_rounds_gains_and_shares(tmp_path, capsys):
    cells = [_cell("on", speed) for speed in (100, 150, 400)] + [_cell("off", speed) for speed in (90, 100, 110)]
    cells += [_cell("their-on", 300), _cell("their-off", 125), _cell("on", 5, kind="prose")]
    (tmp_path / "filed.json").write_text(json.dumps(cells))
    assert gain.main([str(tmp_path / "filed.json"), *ENGINES]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[2:] == ["| code, 4 | 100 | 150 | +50% | 125 | 300 | +140% | 80% | 50% |"], "prose is not complete"


def test_the_benchmarks_own_files_and_one_state(tmp_path, capsys):
    ours = {"cells": [{"arm": arm, "kind": "edit", "in_flight": 8, "tokens_per_second": speed}
                      for arm, speed in (("on", 90), ("off", 100))]}
    theirs = [_cell("their-on", speed, "edit", 8, state=state) for speed, state in ((200, "new"), (1, "old"))]
    theirs.append(_cell("their-off", 100, "edit", 8, state="new"))
    (tmp_path / "a.json").write_text(json.dumps(ours))
    (tmp_path / "b.json").write_text(json.dumps(theirs))
    gain.main([str(tmp_path / "a.json"), str(tmp_path / "b.json"), "--state", "new", *ENGINES])
    assert "| edit, 8 | 100 | 90 | -10% | 100 | 200 | +100% | 100% | 45% |" in capsys.readouterr().out


def test_an_arm_that_is_not_there_is_named(tmp_path):
    (tmp_path / "a.json").write_text(json.dumps([_cell("on", 1)]))
    with pytest.raises(SystemExit, match="no cells of off, their-on, their-off; there are on"):
        gain.main([str(tmp_path / "a.json"), *ENGINES])
