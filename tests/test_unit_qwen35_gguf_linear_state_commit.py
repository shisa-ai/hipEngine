from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from hipengine.core.dtype import DType
from hipengine.core.memory import DeviceBuffer
from hipengine.runtime import qwen35_gguf_runner as gguf_runner
from hipengine.runtime.qwen35_gguf_runner import Qwen35GGUFResidentSession


class _FakeRuntime:
    def __init__(self) -> None:
        self.memcpy_async_calls: list[tuple[int, int, int, object, int]] = []

    def memcpy_async(self, dst: int, src: int, nbytes: int, kind: object, stream: int) -> None:
        self.memcpy_async_calls.append((int(dst), int(src), int(nbytes), kind, int(stream)))


def _fake_gguf_commit_session() -> Qwen35GGUFResidentSession:
    session = Qwen35GGUFResidentSession.__new__(Qwen35GGUFResidentSession)
    session.runtime = _FakeRuntime()
    session.runner = SimpleNamespace(hidden_size=4)
    session.scratch = SimpleNamespace(
        layer_conv_states=(
            DeviceBuffer(0x1000, 64),
            None,
            DeviceBuffer(0x2000, 64),
        ),
        layer_recurrent_states=(
            DeviceBuffer(0x3000, 128),
            None,
            DeviceBuffer(0x4000, 128),
        ),
        hidden_seed_fp32=DeviceBuffer(0x5000, 16),
        position_host=np.zeros((1,), dtype=np.int64),
        context_host=np.zeros((1,), dtype=np.int64),
        position_buf=DeviceBuffer(0x6000, 8),
        context_buf=DeviceBuffer(0x7000, 8),
    )
    session._verify_hidden_seed_buf = DeviceBuffer(0x8000, 2 * 4 * DType.FP32.itemsize)
    session._verify_linear_conv_state_rows = (
        DeviceBuffer(0x9000, 2 * 64),
        None,
        DeviceBuffer(0xA000, 2 * 64),
    )
    session._verify_linear_recurrent_state_rows = (
        DeviceBuffer(0xB000, 2 * 128),
        None,
        DeviceBuffer(0xC000, 2 * 128),
    )
    session._verify_linear_state_rows_capacity = 2
    session._dflash_commit_library = object()
    session._runtime_state_library = object()
    session._buffers = ()
    session._position = 0
    session._hidden_seed_fp32_populated = False
    return session


@pytest.mark.parametrize("fused_flag", [None, "0", "false", "1"])
@pytest.mark.parametrize("retired", [None, "0", "false", "1"])
def test_gguf_verify_linear_state_commit_uses_fused_chunked_kernel(monkeypatch, retired, fused_flag) -> None:
    allocated: list[DeviceBuffer] = []
    h2d_calls: list[tuple[int, int]] = []
    commit_calls: list[tuple[tuple[object, ...], dict[str, object]]] = []
    set_position_calls: list[tuple[int, int, int]] = []

    def fake_malloc(nbytes, *, runtime):
        _ = runtime
        buf = DeviceBuffer(0xD000 + len(allocated) * 0x100, int(nbytes))
        allocated.append(buf)
        return buf

    def fake_copy_host_array_to_device(buffer, _array, nbytes=None, *, runtime):
        _ = runtime
        count = int(_array.nbytes if nbytes is None else nbytes)
        h2d_calls.append((int(buffer.ptr), count))

    def fake_chunked(*args, **kwargs):
        commit_calls.append((args, kwargs))

    if fused_flag is None:
        monkeypatch.delenv("HIPENGINE_FUSED_LINEAR_STATE_COMMIT", raising=False)
    else:
        monkeypatch.setenv("HIPENGINE_FUSED_LINEAR_STATE_COMMIT", fused_flag)
    if retired is None:
        monkeypatch.delenv("HIPENGINE_LINEAR_STATE_COMMIT_CHUNKED", raising=False)
    else:
        monkeypatch.setenv("HIPENGINE_LINEAR_STATE_COMMIT_CHUNKED", retired)
    monkeypatch.setattr(gguf_runner, "malloc", fake_malloc)
    monkeypatch.setattr(gguf_runner, "copy_host_array_to_device", fake_copy_host_array_to_device)
    monkeypatch.setattr(gguf_runner, "linear_state_pair_commit_chunked_i32", fake_chunked)
    monkeypatch.setattr(
        gguf_runner,
        "set_decode_position_i64",
        lambda position_ptr, context_ptr, position, **kwargs: set_position_calls.append(
            (int(position_ptr), int(context_ptr), int(position))
        ),
    )

    session = _fake_gguf_commit_session()
    session._commit_verify_linear_state_row(1, position=17, stream=5)

    assert len(commit_calls) == 1
    commit_args, commit_kwargs = commit_calls[0]
    assert commit_args[2] == 64
    assert commit_args[5] == 128
    assert commit_args[7] == 2
    assert commit_kwargs["stream"] == 5
    assert len(allocated) == 5
    assert len(h2d_calls) == 5
    assert session.runtime.memcpy_async_calls == [
        (
            0x5000,
            0x8000 + 1 * 4 * DType.FP32.itemsize,
            4 * DType.FP32.itemsize,
            gguf_runner.HipMemcpyKind.DEVICE_TO_DEVICE,
            5,
        )
    ]
    assert set_position_calls == [(0x6000, 0x7000, 17)]
    assert session.position == 17
    assert bool(session._hidden_seed_fp32_populated)


def test_gguf_verify_linear_state_commit_rejects_partial_captured_rows(monkeypatch) -> None:
    chunked_calls: list[object] = []

    monkeypatch.delenv("HIPENGINE_FUSED_LINEAR_STATE_COMMIT", raising=False)
    monkeypatch.setattr(
        gguf_runner,
        "linear_state_pair_commit_chunked_i32",
        lambda *args, **kwargs: chunked_calls.append(args),
    )

    session = _fake_gguf_commit_session()
    session._verify_linear_conv_state_rows = (
        session._verify_linear_conv_state_rows[0],
        None,
        None,
    )

    with pytest.raises(RuntimeError, match="linear-state rows for layer 2 were not captured"):
        session._commit_verify_linear_state_row(1, position=17, stream=5)

    assert chunked_calls == []


def test_gguf_commit_preserves_nonuniform_per_layer_copy_fallback(monkeypatch) -> None:
    session = _fake_gguf_commit_session()
    session.scratch.layer_conv_states = (DeviceBuffer(0x1000, 64), None, DeviceBuffer(0x2000, 96))
    monkeypatch.setattr(gguf_runner, "linear_state_pair_commit_chunked_i32",
                        lambda *a, **k: pytest.fail("nonuniform state launched fused commit"))
    monkeypatch.setattr(gguf_runner, "set_decode_position_i64", lambda *a, **k: None)
    session._commit_verify_linear_state_row(1, position=17, stream=5)
    assert [(dst, src, size) for dst, src, size, _, _ in session.runtime.memcpy_async_calls] == [
        (0x1000, 0x9040, 64), (0x3000, 0xB080, 128),
        (0x2000, 0xA060, 96), (0x4000, 0xC080, 128),
        (0x5000, 0x8010, 16),
    ]
    assert session.position == 17


def test_gguf_fused_commit_failure_does_not_retry_or_publish_hidden_cursor(monkeypatch) -> None:
    session = _fake_gguf_commit_session()
    monkeypatch.setattr(gguf_runner, "malloc", lambda nbytes, **k: DeviceBuffer(0xD000, nbytes))
    monkeypatch.setattr(gguf_runner, "copy_host_array_to_device", lambda *a, **k: None)

    def fail(*args, **kwargs):
        raise RuntimeError("commit launch failed")

    monkeypatch.setattr(gguf_runner, "linear_state_pair_commit_chunked_i32", fail)
    with pytest.raises(RuntimeError, match="commit launch failed"):
        session._commit_verify_linear_state_row(1, position=17, stream=5)
    assert session.runtime.memcpy_async_calls == []
    assert session.position == 0
    assert not session._hidden_seed_fp32_populated


class _Device:
    """Buffers that hold what was uploaded, and copies that read them when they run.

    A copy queued on the default stream runs before the next upload, as HIP orders it. One
    on another stream runs only when that stream or the device is waited for. A decode graph
    destroys its stream, and nothing may name it afterwards.
    """

    def __init__(self, monkeypatch) -> None:
        self.live: dict[int, DeviceBuffer] = {}
        self.memory: dict[int, np.ndarray] = {}
        self.queued: list = []
        self.copied: list[list[tuple[int, int, int, int]]] = []
        self.made = 0
        self.destroyed: set[int] = set()
        monkeypatch.setattr(gguf_runner, "malloc", self.malloc)
        monkeypatch.setattr(gguf_runner, "free", self.free)
        monkeypatch.setattr(gguf_runner, "copy_host_array_to_device", self.upload)
        monkeypatch.setattr(gguf_runner, "linear_state_pair_commit_chunked_i32", self.launch)
        monkeypatch.setattr(gguf_runner, "set_decode_position_i64", lambda *a, **k: None)

    def malloc(self, nbytes, *, runtime):
        self.made += 1
        buffer = DeviceBuffer(0x10000 * self.made, int(nbytes))
        self.live[buffer.ptr] = buffer
        return buffer

    def free(self, buffer, *, runtime):
        self.stream_synchronize(0)
        del self.live[buffer.ptr]

    def upload(self, buffer, array, nbytes=None, *, runtime):
        self.stream_synchronize(0)
        assert array.nbytes <= self.live[buffer.ptr].nbytes
        self.memory[buffer.ptr] = array.copy()

    def launch(self, src, dst, _size, src2, dst2, _size2, row, entries, *, stream, **_kwargs):
        def run():
            offset = int(self.memory[row][0]) if row in self.memory else 0
            columns = (self.memory[table][:entries].tolist() for table in (src, dst, src2, dst2))
            self.copied.append([(*copy, offset) for copy in zip(*columns, strict=True)])
        self.queued.append((stream, run))

    def stream_destroy(self, stream):
        self.stream_synchronize(stream)
        self.destroyed.add(stream)

    def device_synchronize(self):
        for stream in sorted({queued for queued, _run in self.queued}):
            self.stream_synchronize(stream)

    def stream_synchronize(self, stream):
        assert stream not in self.destroyed
        ready = [run for queued, run in self.queued if queued == stream]
        self.queued = [item for item in self.queued if item[0] != stream]
        for run in ready:
            run()

    def memcpy_async(self, *_args):
        return None


def _group(rows: int, base: int) -> list[tuple[int, int, int, int, int, int]]:
    return [(base + row, base + 100 + row, base + 200 + row, base + 300 + row, 64, 128)
            for row in range(rows)]


@pytest.mark.parametrize("streams", ("default", "one", "one per graph"))
def test_copies_of_changing_size_share_one_set_of_tables(monkeypatch, streams) -> None:
    device = _Device(monkeypatch)
    session = _copy_session(device)
    own = [(0x9000, 0x1000, 0xB000, 0x3000, 1), (0xA000, 0x2000, 0xC000, 0x4000, 1)]
    expected = []
    # Groups of two to four slots (two linear layers each) between this session's own
    # commits, as when requests come and go beside a drafting one.
    for turn, slots in enumerate((2, 3, 4, 3, 2, 4) * 3):
        stream = {"default": 0, "one": 7, "one per graph": 100 + turn}[streams]
        copies = _group(2 * slots, 0x100000 * (turn + 1))
        assert session._fused_linear_state_pair_copy(copies, runtime=device, stream=stream)
        session._commit_verify_linear_state_row(1, position=17, stream=stream)
        expected += [[(*copy[:4], 0) for copy in copies], own]
        if streams == "one per graph":
            device.stream_destroy(stream)
    device.device_synchronize()

    assert device.copied == expected
    assert len(device.live) == 5
    session._state_storage().copy_tables.close(
        gguf_runner.StateMemory(device, device.malloc, device.free))
    assert device.live == {}


def test_a_failed_table_upload_is_repeated(monkeypatch) -> None:
    device = _Device(monkeypatch)
    session = _fake_gguf_commit_session()
    session.runtime = device
    session._commit_verify_linear_state_row(0, position=17)
    upload, broken = device.upload, [True]

    def fail_once(buffer, array, nbytes=None, *, runtime):
        if broken and array.size == 2:
            broken.clear()
            device.stream_synchronize(0)
            device.memory[buffer.ptr] = np.zeros_like(array)  # half written
            raise RuntimeError("upload failed")
        upload(buffer, array, nbytes, runtime=runtime)

    monkeypatch.setattr(gguf_runner, "copy_host_array_to_device", fail_once)
    rows = session._verify_linear_conv_state_rows
    session._verify_linear_conv_state_rows = tuple(
        None if row is None else DeviceBuffer(row.ptr + 0x80, row.nbytes) for row in rows)
    with pytest.raises(RuntimeError, match="upload failed"):
        session._commit_verify_linear_state_row(0, position=17)
    session._verify_linear_conv_state_rows = rows  # what the table held before the failure
    session._commit_verify_linear_state_row(0, position=17)
    device.stream_synchronize(0)
    assert device.copied[0] == device.copied[1]


def _copy_session(device) -> Qwen35GGUFResidentSession:
    """A session with two linear layers whose fused copies run on ``device``."""

    session = _fake_gguf_commit_session()
    session.runtime = device
    session._fused_linear_state_transfer_enabled = lambda: True
    return session


@pytest.mark.parametrize("changed", ("addresses", "row"))
@pytest.mark.parametrize("last", (0, 9))
def test_a_repeated_copy_on_another_stream_keeps_the_first_one_waited_for(
    monkeypatch, changed, last,
) -> None:
    device = _Device(monkeypatch)
    session = _copy_session(device)
    first = gguf_runner.LinearRowCopies.of(_group(4, 0x1000))
    other = gguf_runner.LinearRowCopies.of(_group(4, 0x2000)) if changed == "addresses" else first
    row = 0 if changed == "addresses" else 1
    # The second copy needs nothing uploaded, so it does not wait for the first.
    for rows, index, stream in ((first, 0, 7), (first, 0, 0), (other, row, last)):
        session._launch_linear_row_copies(rows, row=index, runtime=device, stream=stream)
    device.device_synchronize()

    def ran(rows, index):
        return [(*copy, index) for copy in zip(*(t.tolist() for t in rows.tables), strict=True)]

    assert sorted(device.copied) == sorted([ran(first, 0), ran(first, 0), ran(other, row)])


@pytest.mark.parametrize("streams", ((0, 0), (0, 7), (7, 0), (7, 9)))
def test_a_one_slot_import_copies_row_zero_after_any_commit(monkeypatch, streams) -> None:
    """The import and the commit have the same number of entries, so they share the tables.

    An import used to take whatever row the last commit left, or an index nobody had
    written, and fault on the GPU although every address in the tables was valid.
    """

    device = _Device(monkeypatch)
    session = _copy_session(device)
    captured = gguf_runner.LinearRowCopies.of(session._captured_row_copies(session))
    expected = []
    # None is a commit that takes its row from a buffer on the device.
    for turn, row in enumerate((None, 1, 3, 1, None, 2)):
        if row is None:
            device.memory[0xE000] = np.asarray([1], dtype=np.int32)
        session._launch_linear_row_copies(
            captured, row=row, row_ptr=0xE000, runtime=device, stream=streams[0])
        imports = _group(2, 0x1000 * (turn // 2 + 1))  # the same addresses twice in a row
        assert session._fused_linear_state_pair_copy(imports, runtime=device, stream=streams[1])
        device.device_synchronize()
        expected.append([(*copy[:4], 0) for copy in imports])
        assert expected[-1] in device.copied[-2:]
    assert len(device.copied) == 12


def test_growing_the_tables_leaks_nothing_when_the_device_wait_fails(monkeypatch) -> None:
    device = _Device(monkeypatch)
    session = _copy_session(device)
    small, large = _group(4, 0x1000), _group(8, 0x2000)
    assert session._fused_linear_state_pair_copy(small, runtime=device, stream=7)
    held = dict(device.live)
    wait = device.device_synchronize

    def fail():
        raise RuntimeError("wait failed")

    device.device_synchronize = fail
    with pytest.raises(RuntimeError, match="wait failed"):
        session._fused_linear_state_pair_copy(large, runtime=device, stream=7)
    assert device.live == held  # the queued copy still reads the old tables
    device.device_synchronize = wait
    assert session._fused_linear_state_pair_copy(large, runtime=device, stream=7)
    device.device_synchronize()
    assert device.copied == [[(*copy[:4], 0) for copy in group] for group in (small, large)]
    assert len(device.live) == 5
