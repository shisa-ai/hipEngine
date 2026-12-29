"""Where sampled MoE requests may draft."""

from __future__ import annotations

from types import SimpleNamespace


def test_moe_plugin_admits_explicit_sampled_through_c2_and_refuses_wider() -> None:
    """Sampled MTP is contractually available at the server's c1-c2 widths.

    The declaration bounds the offered width, so an explicit sampled request
    resolves at c1 and c2 and a wider one is refused by name instead of being
    silently clamped or downgraded to greedy.
    """

    from hipengine.models.qwen35 import Qwen35MoeGGUFModel
    from hipengine.speculative.serving import SpeculativeMTPServingKey

    plugin = Qwen35MoeGGUFModel()

    def key(rows: int) -> SpeculativeMTPServingKey:
        return SpeculativeMTPServingKey(
            artifact_sha256=None,
            artifact_size_bytes=None,
            content_verified=False,
            backend="hip_gfx1100",
            target_arch="gfx1100",
            weight_quant="gguf_q4_k_m",
            kv_storage="bf16",
            kv_layout="uniform",
            realized_group_rows=rows,
            resident_capacity=max(rows, 2),
            candidate_budget=2,
            sampling_mode="sampled",
            memory_fit=True,
        )

    for rows in (1, 2):
        decision = plugin.resolve_speculative_mtp_serving_plan(
            key=key(rows), request_mode="explicit"
        )
        assert decision.admitted, rows
        payload = decision.as_dict()
        assert payload["admission_basis"] == "implementation"
        assert payload["implementation_key"] == "gguf_moe_bf16_gfx1100_native_chain"

    wider = plugin.resolve_speculative_mtp_serving_plan(
        key=key(3), request_mode="explicit"
    )
    assert not wider.admitted
    assert wider.as_dict()["reason"] == "moe_group_above_offered_width"


def test_dense_adapter_qualifies_the_moe_sampled_route_only_where_declared() -> None:
    """The packed lane's sampled qualification follows the plugin declaration.

    The dense adapter's sampled qualification is plugin- and backend-scoped:
    the MoE declaration covers sampled on both supported gfx backends.
    """

    from hipengine.generation.qwen35_gguf_mtp2 import Qwen35GGUFMTP2Adapter
    from hipengine.models.qwen35 import Qwen35MoeGGUFModel

    adapter = Qwen35GGUFMTP2Adapter.__new__(Qwen35GGUFMTP2Adapter)
    adapter.quant = "gguf_q4_k_m"

    adapter.generator = SimpleNamespace(
        backend="hip_gfx1100",
        target_arch="gfx1100",
        model_plugin=Qwen35MoeGGUFModel(),
    )
    assert adapter._sampled_route_qualified() is True

    adapter.generator = SimpleNamespace(
        backend="hip_gfx1151",
        target_arch="gfx1151",
        model_plugin=Qwen35MoeGGUFModel(),
    )
    assert adapter._sampled_route_qualified() is True


def test_packed_batch_refuses_sampled_rows_without_device_results_by_name() -> None:
    """A sampled row on a host-batch lane is a named refusal, never argmax.

    The packed target can only decide a sampled row from resident device
    results; the host-visible batch lane has no per-row logits span to draw
    from. The guard must stay a named RuntimeError (contained by the shared
    recovery boundary) rather than letting the greedy argmax decide the row.
    """

    import inspect

    from hipengine.generation.qwen35_gguf_mtp2 import Qwen35GGUFMTP2Adapter

    source = inspect.getsource(Qwen35GGUFMTP2Adapter._execute_target_frontier_batch)
    assert "any(self._sampled_route_request(rid) for rid in ids)" in source
    assert (
        "sampled physical verification requires resident device results" in source
    )
