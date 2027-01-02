"""Qwen4 with the kernels that its newer ones replaced in December 2026, for the tests of their switches.

The older kernels remain the fallback where a newer one does not fit the shape, the format or the backend. Nothing
but these tests still reaches them on gfx1151, so the tests step back to the choices that were made before.
"""


def use_older_qwen4_kernels(monkeypatch) -> None:
    from hipengine.runtime import gguf_linear
    from hipengine.runtime import qwen4_exp_batch_qsa as batch_attention
    from hipengine.runtime import qwen4_exp_runner as runner

    monkeypatch.setattr(runner, "GDN_HEADS_VARIANT", "not_registered")
    monkeypatch.setattr(runner, "_register_tiles", lambda *_: None)
    monkeypatch.setattr(runner, "_shared_experts_kernels", lambda *_: None)
    monkeypatch.setattr(batch_attention, "_split_rows_attention", lambda *_, **__: None)
    # Wide products and mixers began at 257 rows.
    monkeypatch.setattr(gguf_linear, "DENSE_WIDE_LEAST_ROWS", 257)
    monkeypatch.setattr(runner, "WIDE_MIXER_ROWS", 257)
