"""Host ownership checks for the GGUF control comparison driver."""

from types import SimpleNamespace

import pytest

from scripts import execution_profile_gguf_control_smoke as smoke


@pytest.mark.parametrize("changed", [False, True])
def test_capture_receipt_preserves_identity_and_smoke_limits(tmp_path, changed):
    import hashlib
    import json

    capture = tmp_path / "candidate.json"
    raw = b'{"run_id": "candidate", "logits_path": "logits.npy"}\n'
    capture.write_bytes(raw)
    logits = tmp_path / "logits.npy"
    logits.write_bytes(b"fixture array bytes")
    before = {"commit": "before", "dirty_fingerprint": "clean"}
    after = dict(before, commit="after") if changed else dict(before)
    path = smoke._write_capture_provenance(
        tmp_path, source_before=before, source_after=after,
        model={"path": "fixture.gguf"}, builds=[{"digest": "fixture"}],
        backend="fixture", target_arch="fixture", capture_paths=[capture],
    )
    receipt = json.loads(path.read_text())
    assert receipt["source"] == before
    assert receipt["source_after"] == after
    assert receipt["source_changed_during_capture"] is changed
    assert receipt["captures"] == [{"path": str(capture.resolve()),
                                     "sha256": hashlib.sha256(raw).hexdigest(),
                                     "logits": {"path": str(logits.resolve()),
                                                "sha256": hashlib.sha256(logits.read_bytes()).hexdigest()}}]
    assert receipt["coverage"] == {"controls": "schedule_derived",
                                    "task_quality": "smoke_only",
                                    "full_profile_contract": "unknown"}
    assert capture.read_bytes() == raw
    capture.unlink()
    with pytest.raises(FileNotFoundError):
        smoke._write_capture_provenance(
            tmp_path, source_before=before, source_after=after, model={}, builds=[],
            backend="fixture", target_arch="fixture", capture_paths=[capture],
        )


@pytest.mark.parametrize("fail", [False, True])
def test_route_owner_restores_fields_without_process_mutation(monkeypatch, fail):
    owner = SimpleNamespace(router_f32w_coop=None,
                            router_f32w_persistent_counter=False,
                            q8_t16_rowtile_all=True)
    session = SimpleNamespace(runner=owner)
    before = vars(owner).copy()
    monkeypatch.setenv(smoke._ROUTER_COOP_ENV, "caller")
    try:
        with smoke._route_owner(session, smoke._STRICT_ROUTE_ENV):
            assert all(value is False for value in vars(owner).values())
            with smoke._route_owner(session, smoke._PRODUCTION_ROUTE_ENV):
                assert owner.router_f32w_coop is True
                assert owner.router_f32w_persistent_counter is True
                assert owner.q8_t16_rowtile_all is True
            assert all(value is False for value in vars(owner).values())
            if fail:
                raise RuntimeError("comparison failure")
    except RuntimeError:
        assert fail
    assert vars(owner) == before
    import os
    assert os.environ[smoke._ROUTER_COOP_ENV] == "caller"
