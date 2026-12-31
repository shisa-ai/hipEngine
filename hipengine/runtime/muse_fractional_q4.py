"""Native fractional-Q4 text session. KV remains BF16, not QAT Q4."""
from contextlib import contextmanager

from hipengine.core.hip import get_hip_runtime
from hipengine.kernels.hip_gfx1100.convert.cast import bf16_to_f32, f32_to_bf16
from hipengine.kernels.hip_gfx1100.quant.muse_fractional_q4 import workspace_bytes
from hipengine.kernels.registry import resolve
from hipengine.loading.muse_fractional_q4 import materialize_text
from hipengine.runtime.muse_glimmer import MuseGlimmerResidentSession
from hipengine.runtime.muse_glimmer_dflash import MuseGlimmerDFlashDrafter


class FractionalTextSession(MuseGlimmerResidentSession):
    def _begin_prefill(self, ids, start):
        # The packed gather skips invalid IDs. Reject them before the output
        # buffer or the cached prefix from a previous request can be reused.
        if ids.min() < 0 or ids.max() >= self.config.vocab_size:
            raise ValueError('packed Muse prompt token outside the vocabulary')
        super()._begin_prefill(ids, start)

    def _allocate(self):
        self._lookup = resolve(backend=self.backend, layer='embedding', quant='fractional_q4',
                               variant='lookup_bf16_out')
        self._prepare = resolve(backend=self.backend, layer='quantize', quant='fractional_q4',
                                variant='per_token_int8')
        self._product = resolve(backend=self.backend, layer='linear', quant='fractional_q4',
                                variant='wmma_int8_f32')
        super()._allocate()
        try:
            m = min(self.max_context, self.prefill_chunk)
            cfg = self.config
            k = max(cfg.n_embd, cfg.qkv_dim, cfg.n_ff)
            self._x = self._scratch.alloc(m * k * 4, self.runtime)
            self._y = self._scratch.alloc(max(m * k, self._MAX_VERIFY_ROWS * cfg.vocab_size) * 4, self.runtime)
            self._work = self._scratch.alloc(workspace_bytes(m, k), self.runtime)
        except BaseException:
            self.close()
            raise

    def _embedding(self, weight, token_ids_ptr, out_ptr, rows, hidden_size, vocab_size, **kwargs):
        self._lookup(token_ids_ptr, weight.allocation().tensor.ptr, out_ptr, rows, hidden_size,
                     vocab_size, runtime=self.runtime, stream=kwargs.get('stream', 0))

    def _linear(self, weight, x_ptr, out_ptr, rows, in_features, out_features, **kwargs):
        self._block_linears(x_ptr, in_features, ((weight, out_ptr, out_features),), rows=rows, kw=kwargs)

    def _decode_linears(self, x_ptr, in_features, items, *, waves, kw):
        self._block_linears(x_ptr, in_features, items, rows=1, kw=kw)

    def _block_linears(self, x_ptr, in_features, items, *, rows, kw,
                       boundary=None, swiglu_out=None):
        # The norm output is shared by Q/K/V/gate or by FFN gate/up. The
        # workspace belongs to this group only; normed.ptr is reused by layers.
        if boundary is not None:
            from hipengine.kernels.hip_gfx1100.attention.muse_glimmer_decode_attention import (
                muse_glimmer_add_rmsnorm_rmsnorm,
            )
            cfg = self.config
            muse_glimmer_add_rmsnorm_rmsnorm(
                *boundary, x_ptr, rows=rows, hidden_size=in_features,
                post_eps=cfg.post_norm_eps, pre_eps=cfg.rms_eps, **kw,
            )
        stream = kw.get('stream', 0)
        if rows * in_features * 4 > self._x.nbytes or any(rows * n * 4 > self._y.nbytes for _, _, n in items):
            raise ValueError('fractional projection exceeds the session scratch')
        bf16_to_f32(x_ptr, self._x.ptr, rows * in_features, runtime=self.runtime, stream=stream)
        self._prepare(self._x.ptr, self._work.ptr, rows, in_features, runtime=self.runtime, stream=stream)
        for weight, out_ptr, n in items:
            self._product(self._work.ptr, weight.allocation().tensor.ptr, self._y.ptr,
                          rows, in_features, n, exact=getattr(self, '_exact_multirow', False),
                          runtime=self.runtime, stream=stream)
            f32_to_bf16(self._y.ptr, out_ptr, rows * n, runtime=self.runtime, stream=stream)

    def execution_path(self):
        return 'muse_fractional_q4_int8_bf16_kv'


class FractionalDrafter(MuseGlimmerDFlashDrafter):
    """Use the target's packed tables, but the assistant's BF16 activation recipe."""

    def _load_weights(self, reader, allocations):
        from hipengine.loading.muse_fractional_q4 import load_assistant

        self._lookup = resolve(backend=self.backend, layer='embedding', quant='fractional_q4',
                               variant='lookup_bf16_out')
        self._product = resolve(backend=self.backend, layer='linear', quant='fractional_q4',
                                variant='wmma_bf16')
        load_assistant(reader, self.config, self.backend, self.runtime, self._weights, allocations)

    _embedding = FractionalTextSession._embedding

    def _linear(self, x, name, out, rows, inf, outf,
                f32_out=False, f32_in=False, *, verifier=None, prepared=False):
        del f32_out, f32_in, verifier, prepared
        self._product(x, self._ptr(name), out, rows, inf, outf, runtime=self.runtime)
        return False

    _inject_linear = _linear

    def _project_head(self, tokens, *, verifier=None):
        del verifier
        self._product(self.normed.ptr, self.target_weights.ptr('output.weight'), self.logits_bf16.ptr,
                      tokens, self.config.n_embd, self.vocab_size, runtime=self.runtime)


@contextmanager
def create_session(path, *, backend, max_context):
    rt = get_hip_runtime()
    loaded = materialize_text(path, backend=backend, runtime=rt)
    try:
        session = FractionalTextSession(loaded, max_context=max_context, runtime=rt)
        try:
            yield session
        finally:
            session.close()
    finally:
        loaded.free(runtime=rt)
