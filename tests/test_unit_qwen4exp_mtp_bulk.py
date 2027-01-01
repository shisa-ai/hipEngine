"""The predictor input is [embedding, branch-hidden] for every row/branch."""
import numpy as np
import pytest

from hipengine.runtime.qwen4_exp_mtp_prefill import prompt_fusion_indices


@pytest.mark.parametrize("rows,branches", [(1, 1), (3, 4), (17, 2), (64, 4)])
def test_prompt_fusion_gather_keeps_row_and_branch_order(rows, branches):
    indices = prompt_fusion_indices(rows, branches)
    embedding = np.arange(rows * 5).reshape(rows, 5)
    hidden = 1000 + np.arange(rows * branches * 5).reshape(rows * branches, 5)
    source = np.concatenate((embedding, hidden), axis=0)
    got = source[indices].reshape(rows, branches, 10)
    for row in range(rows):
        for branch in range(branches):
            np.testing.assert_array_equal(got[row, branch, :5], embedding[row])
            np.testing.assert_array_equal(got[row, branch, 5:], hidden[row * branches + branch])
    assert indices.dtype == np.int64
    assert indices.min() >= 0 and indices.max() < 2 * rows * branches


@pytest.mark.parametrize("rows,branches", [(0, 4), (1, 0), (-1, 2)])
def test_prompt_fusion_gather_rejects_empty_geometry(rows, branches):
    with pytest.raises(ValueError, match="positive"):
        prompt_fusion_indices(rows, branches)


def test_target_consumer_borrows_each_chunk_outside_projection_context(monkeypatch):
    from tests.test_unit_qwen4exp_prefill_chunks import _target
    from hipengine.runtime.gguf_linear import raw_k_prefill_rowbatch

    runner = _target(monkeypatch)
    runner.config.residual_width = 2
    consumed = []

    def chunk(tokens, **kwargs):
        assert not kwargs["capture_hidden_seeds"]
        assert raw_k_prefill_rowbatch() == 32
        runner.position += len(tokens)
        return 100 + (len(tokens) - 1) * 4, None

    def consume(tokens, buffer):
        assert raw_k_prefill_rowbatch() == 0
        assert buffer.ptr == 100 and buffer.nbytes == len(tokens) * 4
        consumed.append(tuple(tokens))
        return np.array([tokens[-1], runner.position], dtype=np.float32)

    runner._prefill_chunk = chunk
    result = runner.prefill_append((1, 2, 3, 4, 5), capture_hidden_seeds=True,
                                  hidden_seed_consumer=consume)
    assert consumed == [(1, 2), (3, 4), (5,)]
    np.testing.assert_array_equal(result.hidden_seeds, [[5, 5]])


def test_bulk_stage_failure_restores_authoritative_cursors():
    from tests.test_unit_qwen4exp_prefill_chunks import _draft
    draft = _draft()
    positions = []
    draft.attention.set_position = positions.append

    def fail(*args):
        draft.index.count = 2
        raise RuntimeError("injected stage failure")

    draft._prefill_workspace.append = fail
    with pytest.raises(RuntimeError, match="injected"):
        draft.prime_prompt_chunk((1, 2, 3), np.zeros((3, 2)), previous_hidden=None)
    assert draft.position == draft.index.count == 0
    assert positions == [0]


def test_draft_closes_bulk_workspace_once():
    from tests.test_unit_qwen4exp_prefill_chunks import _draft
    draft = _draft()
    closed = []
    draft._prefill_workspace.close = lambda: closed.append("workspace")
    draft.index.close = lambda: closed.append("index")
    draft.attention.close = lambda: closed.append("attention")
    draft.close()
    draft.close()
    assert closed == ["workspace", "index", "attention"]
    assert draft._prefill_workspace is None


@pytest.mark.parametrize("abi,variant,batched", [
    ("pack8", "pack8_gemv_bf16_bf16_out", True),
    ("raw", "wmma_bf16_bf16_out", False),
    ("t16", "gemv_bf16_bf16_out", False),
])
def test_bulk_linear_preserves_parent_policy_and_trace(monkeypatch, abi, variant, batched):
    from hipengine.runtime import gguf_linear as linear
    calls, groups = [], []
    weight, fn = object(), object()
    key = dict(backend="test", layer="linear", quant="test", variant=variant)

    def launch(weight, source, destination, rows, inputs, outputs, **kw):
        calls.append((source, destination, rows))
        linear._record_gguf_linear_dispatch(**key, abi=abi, rows=rows,
            in_features=inputs, out_features=outputs,
            activation_dtype=kw["activation_dtype"], output_dtype=kw["output_dtype"])

    def batch(kernel, resident, source, destination, rows, inputs, outputs, kw):
        assert kernel is fn and resident is weight and kw["threads"] == 128
        groups.append((source, destination, rows))

    monkeypatch.setattr(linear, "launch_gguf_linear", launch)
    monkeypatch.setattr(linear, "resolve", lambda **kw: fn)
    monkeypatch.setattr(linear, "_pack8_gemv_decode_threads", lambda **kw: 128)
    monkeypatch.setitem(linear._LAUNCH_ABI, abi, batch)
    with linear.record_gguf_linear_dispatch() as records:
        linear.launch_gguf_linear_decode_rows(weight, 100, 200, 12, 3, 2,
            reference_rows=4, activation_dtype="bf16", output_dtype="bf16")
    assert calls == ([(100, 200, 4)] if batched else [(100, 200, 4), (124, 216, 4), (148, 232, 4)])
    assert groups == ([(124, 216, 8)] if batched else [])
    assert sum(record["rows"] for record in records) == 12
    assert all(record["key"] == key for record in records)


@pytest.mark.parametrize('rows', [1, 2, 17, 64])
@pytest.mark.parametrize('k,n,threads', [(2048, 512, 256), (4096, 2048, 128)])
def test_fixed_q8_first_row_reuses_pack8_for_remaining_rows(monkeypatch, rows, k, n, threads):
    from hipengine.runtime import gguf_linear as linear

    fixed = linear.Q8_FIXED_DECODE_VARIANT
    parent = 'pack8_gemv_f32_f32_out'
    calls = []

    def launch(weight, x, y, count, inputs, outputs, **kwargs):
        calls.append((fixed, x, y, count, threads))
        linear._record_gguf_linear_dispatch(
            backend='hip_gfx1100', layer='linear', quant='gguf_q8_0', variant=fixed,
            abi='raw', rows=count, in_features=inputs, out_features=outputs,
            activation_dtype='f32', output_dtype='f32')

    def batch(kernel, weight, x, y, count, inputs, outputs, kwargs):
        calls.append((kernel, x, y, count, kwargs['threads']))

    monkeypatch.setattr(linear, 'launch_gguf_linear', launch)
    monkeypatch.setattr(linear, 'resolve', lambda **key: key['variant'])
    monkeypatch.setitem(linear._LAUNCH_ABI, 'raw', batch)
    with linear.record_gguf_linear_dispatch() as records:
        linear.launch_gguf_linear_decode_rows(object(), 100, 200, rows, k, n)
    expected = [(fixed, 100, 200, 1, threads)]
    if rows > 1:
        expected.append((parent, 100 + 4 * k, 200 + 4 * n, rows - 1, threads))
    assert calls == expected
    assert [(r['key']['variant'], r['rows']) for r in records] == [(c[0], c[3]) for c in expected]


@pytest.mark.parametrize('matrix', [False, True])
def test_cache_tile_reads_mixed_rows_without_residual_injection(monkeypatch, matrix):
    from types import SimpleNamespace as NS
    from hipengine.runtime import qwen4_exp_mtp_prefill as module

    workspace = object.__new__(module.Qwen4ExpMTPPrefillWorkspace)
    workspace.closed, workspace.rows, workspace.runtime, workspace.wide = False, 64, object(), None
    workspace.buffers = {name: NS(ptr=128) for name in (
        'tokens', 'hidden', 'indices', 'embedding', 'normalized', 'fused', 'residual')}
    workspace.gr = object()
    weight = NS(spec=NS(quant_key='test'), allocation=lambda _: NS(tensor=NS(ptr=1)))
    gr = NS(norm_weight_ptr=1, down=weight, up=weight, inject=weight)
    workspace.owner = NS(mtp_eh_prefill=matrix, prompt_target=None,
                         config=NS(hidden_size=4, residual_width=16, residual_branch_count=4,
                                   residual_low_rank=2, vocab_size=10, attention_rms_epsilon=1e-6),
                         position=0, index=NS(count=0), max_sequence_length=64, backend='test',
                         resident=NS(weight=lambda _: weight), binding=NS(attention_gr=gr))
    noop = lambda *args, **kwargs: None
    monkeypatch.setattr(module, 'resolve', lambda **kwargs: noop)
    for name in ('copy_host_array_to_device', 'gguf_rmsnorm_bf16_f32_weight',
                 'qwen4_exp_gather_bf16_lanes'):
        monkeypatch.setattr(module, name, noop)
    calls = []
    monkeypatch.setattr(module, 'launch_gguf_linear_decode_rows', lambda *a, **kw: calls.append((False, a, kw)))
    monkeypatch.setattr(module, 'launch_gguf_linear', lambda *a, **kw: calls.append((True, a, kw)))

    def read(residual, norm, down, up, inject, scratch, **kwargs):
        assert inject is None and kwargs['decode_rows'] and kwargs['rows'] == 3
        raise StopIteration

    monkeypatch.setattr(module, 'run_qwen4_exp_gr_read', read)
    with pytest.raises(StopIteration):
        workspace.append([1, 2, 3], np.zeros((3, 16)))
    [(batched, args, kwargs)] = calls
    assert batched is matrix and args[3:] == (12, 8, 4)
    if matrix:
        assert kwargs['use_wmma_prefill'] and not kwargs['use_gemv_decode']
        assert 'reference_rows' not in kwargs
    else:
        assert kwargs['reference_rows'] == 4


def test_drafts_of_several_requests_share_one_prompt_workspace(monkeypatch):
    from types import SimpleNamespace as NS
    from hipengine.runtime import qwen4_exp_mtp, qwen4_exp_mtp_prefill

    made, closed = [], []
    monkeypatch.setattr(qwen4_exp_mtp_prefill, "Qwen4ExpMTPPrefillWorkspace",
                        lambda owner: made.append(owner) or NS(close=lambda: closed.append(owner)))

    def draft(lender):
        one = object.__new__(qwen4_exp_mtp.Qwen4ExpGGUFMTPDraftRunner)
        one._lender, one._prefill_workspace, one.closed = lender, None, False
        return one

    first = draft(None)
    second, third = draft(first), draft(first)
    assert second._prompt_workspace() is third._prompt_workspace() is first._prompt_workspace()
    assert all(one._prompt_workspace().owner is one for one in (third, second, first))
    assert made == [first]
    second.close()
    assert not closed and first._prompt_workspace() is third._prompt_workspace()
    first.close()
    assert closed == [first]


@pytest.mark.parametrize("rows,wide", [(39, False), (40, True), (512, True)])
def test_a_long_tile_runs_in_the_kernels_of_the_target_s_prompts(monkeypatch, rows, wide):
    import contextlib
    from types import SimpleNamespace as NS
    from hipengine.runtime import qwen4_exp_mtp_prefill as module

    calls, noop = [], lambda *args, **kwargs: None
    workspace = object.__new__(module.Qwen4ExpMTPPrefillWorkspace)
    workspace.closed, workspace.rows, workspace.runtime, workspace.append_calls = False, 1024, object(), 0
    workspace.buffers = {name: NS(ptr=at) for at, name in enumerate((
        'tokens', 'hidden', 'indices', 'embedding', 'normalized', 'fused', 'residual', 'projected'), 1)}
    workspace.gr = workspace.qsa = workspace.metadata = None
    workspace.wide = lambda x, w, y, *shape, **kw: calls.append(("wide", x, y, *shape))
    weight = NS(spec=NS(quant_key='test'), allocation=lambda _: NS(tensor=NS(ptr=77)))
    target = NS(gr_wide=True)
    config = NS(hidden_size=4, residual_width=16, residual_branch_count=4, residual_low_rank=2, vocab_size=10,
                attention_rms_epsilon=1e-6, attention_head_count=1, attention_kv_head_count=1, attention_key_length=2,
                rope_dimension_count=2, rope_freq_base=1.0, indexer_head_count=1, indexer_key_length=2)
    owner = NS(mtp_eh_prefill=True, prompt_target=target, config=config, position=0, index=NS(count=0), attention=None,
               max_sequence_length=2048, backend='test', resident=NS(weight=lambda _: weight),
               binding=NS(attention_gr=NS(norm_weight_ptr=1, down=weight, up=weight), mixer=None))
    workspace.owner = owner
    monkeypatch.setattr(module, 'resolve', lambda **kwargs: noop)
    for name in ('copy_host_array_to_device', 'gguf_rmsnorm_bf16_f32_weight', 'qwen4_exp_gather_bf16_lanes',
                 'bf16_to_fp16', 'f32_to_bf16'):
        monkeypatch.setattr(module, name, noop)
    monkeypatch.setattr(module, 'launch_gguf_linear', lambda *a, **kw: calls.append(("matrix", a[3])))

    @contextlib.contextmanager
    def kernels(whose, count):
        assert whose is target and count == rows
        calls.append("in")
        yield
        calls.append("out")

    monkeypatch.setattr(module, 'prompt_piece_kernels', kernels)
    monkeypatch.setattr(module, 'run_qwen4_exp_gr_read', lambda *a, **kw: calls.append(
        ("mixer", kw['decode_rows'], kw['gr_wide'])) or NS(mixed=NS(ptr=5)))
    monkeypatch.setattr(module, 'run_qwen4_exp_qsa_prefill_token_mixer', lambda *a, **kw: calls.append(
        ("kv", kw['cache_only'], kw['prefill_cache_only'])))
    workspace.append([1] * rows, np.zeros((rows, 16)))
    assert calls == ([("wide", 6, 8, rows * 4, 8, 4), "in", ("mixer", False, True), ("kv", True, True), "out"] if wide
                     else [("matrix", rows * 4), ("mixer", True, False), ("kv", True, False)])


def test_workspace_allocation_failure_releases_owned_buffers(monkeypatch):
    from types import SimpleNamespace as NS
    from hipengine.core.memory import DeviceBuffer
    from hipengine.runtime import qwen4_exp_mtp_prefill as module
    allocated, freed, closed = [], [], []
    owner = NS(runtime=object(), max_sequence_length=128, prompt_target=None, config=NS(
        hidden_size=4, residual_branch_count=2, residual_width=8, residual_low_rank=2,
        attention_head_count=2, attention_kv_head_count=1, attention_key_length=2,
        indexer_head_count=1, indexer_key_length=2))

    def allocate(size, **kw):
        buffer = DeviceBuffer(100 + len(allocated), size)
        allocated.append(buffer)
        return buffer

    def fail(**kw):
        raise MemoryError("injected QSA allocation failure")

    monkeypatch.setattr(module, "malloc", allocate)
    monkeypatch.setattr(module, "free", lambda buffer, **kw: freed.append(buffer))
    monkeypatch.setattr(module.Qwen4ExpGRScratch, "allocate", lambda **kw: NS(close=lambda: closed.append("gr")))
    monkeypatch.setattr(module.Qwen4ExpQSAScratch, "allocate", fail)
    with pytest.raises(MemoryError, match="injected"):
        module.Qwen4ExpMTPPrefillWorkspace(owner)
    assert freed == list(reversed(allocated)) and len(freed) == 7
    assert closed == ["gr"]


@pytest.mark.parametrize("reads_hidden", [True, False])
def test_public_submission_consumes_device_rows_once(monkeypatch, reads_hidden):
    from types import SimpleNamespace as NS
    from tests.test_unit_qwen4exp_mtp_submission import _driver, _request, _finish

    from tests._qwen4_exp_c1_control import select_request_owned_c1
    select_request_owned_c1(monkeypatch)
    driver, target, draft = _driver()
    draft._prefill_workspace = NS(append_calls=0)
    draft.reads_hidden = reads_hidden
    original, calls, stands = target.prefill_append, [], []

    def consume(tokens, buffer, *, stands_at, **kw):
        stands.append(stands_at)
        draft.prime_prompt_chunk(tokens, None, **kw)
        draft._prefill_workspace.append_calls += 1
        return target._hidden(tokens[-1])

    def prefill(tokens, **kw):
        calls.append((kw["capture_hidden_seeds"], kw["final_chunk"]))
        result = original(tokens, **{**kw, "capture_hidden_seeds": True})
        seed = kw["hidden_seed_consumer"](tokens, NS(ptr=100, nbytes=len(tokens) * 4))
        result.hidden_seeds, result.hidden_seed = seed[None, :], seed
        return result

    draft.prime_prompt_device_chunk = consume
    target.prefill_append = prefill
    try:
        submission = driver.submit_speculative_detailed(_request())
        output, _ = _finish(driver, submission)
        assert [tokens for tokens, _ in draft.chunks] == [(1, 2), (3, 4)]
        # Nothing of this prompt is stored, so the context is used at its end only.
        assert stands == [4, 4]
        # A drafter that reads taps leaves the target free to skip the last layer's output before the end.
        assert calls == ([(True, True)] * 2 if reads_hidden else [(False, False), (False, True)])
        assert output.telemetry.diagnostics["mtp_prefill"] == {"device_hidden_rows": 4, "cache_tiles": 2}
    finally:
        driver.close()


@pytest.mark.parametrize("mode", ["serial", "batched", "k0", "head_only"])
def test_direct_device_prefill_does_not_leak_consumer_into_decode(mode):
    from tests.test_unit_qwen4exp_mtp_steps import (
        _TargetRunner, _BatchedTargetRunner, _DraftRunner, _provider, _request,
    )
    target = _BatchedTargetRunner() if mode == "batched" else _TargetRunner()
    draft = _DraftRunner()
    consumed = []
    original = target.prefill
    draft.reset = lambda: setattr(draft, "position", 0)

    def consume(tokens, buffer, **kw):
        kw["check_cancelled"]()
        consumed.append(tuple(tokens))
        draft.position += len(tokens)
        return target._hidden(tokens[-1])

    def prefill(tokens, *, hidden_seed_consumer, **kw):
        result = original(tokens, **kw)
        seed = hidden_seed_consumer(tokens, object())
        result.hidden_seeds = seed[None, :]
        return result

    target.prefill = prefill
    draft.prime_prompt_device_chunk = consume
    provider, _, _ = _provider(runner=target, draft=draft)
    count = 1 if mode == "head_only" else 5
    iterator = provider.iter_generate((1, 2), _request(max_tokens=count))
    next(iterator)
    while True:
        try:
            iterator.send(0 if mode == "k0" else None)
        except StopIteration as stopped:
            output = stopped.value
            break
    assert consumed == [(1, 2)] and draft.prime_calls == 0
    assert output.generated_token_ids == tuple(range(10, 10 + count))
    assert output.telemetry.diagnostics["phase_census"]["target_and_draft_prefill"]["calls"] == 1
