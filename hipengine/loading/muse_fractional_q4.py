"""Materialize the packed Muse language model without re-quantizing its grid."""
from contextlib import ExitStack

import numpy as np

from hipengine.core.dtype import DType
from hipengine.core.memory import copy_host_array_to_device, free, malloc
from hipengine.kernels.registry import resolve
from hipengine.kernels.cpu_reference.muse_glimmer import MuseGlimmerConfig
from hipengine.loading.materialize import (
    DeviceWeightMap, device_allocation_from_buffer, load_host_array_to_device,
)
from hipengine.loading.muse_glimmer_gguf import (
    MuseGlimmerDeviceWeight, MuseGlimmerLoadedWeights, MuseGlimmerWeightSpec,
)
from hipengine.loading.safetensors import load_weight_index, read_tensor_storage_bytes
from hipengine.quant.muse_fractional_q4 import FractionalQ4


def _packed_index(path, *, backend):
    from hipengine.kernels.hip_gfx1100.quant import muse_fractional_q4  # noqa: F401

    pack = resolve(backend=backend, layer='pack', quant='fractional_q4', variant='tile16')
    index = load_weight_index(path)
    quant = index.config.get('quantization_config') or {}
    if (quant.get('quant_method'), quant.get('format'), quant.get('bits'), quant.get('group_size')) != (
        'fractional_q4', 'packed', 4, 256,
    ):
        raise ValueError('expected packed fractional_q4 language weights, group size 256')
    return index, pack


def text_config(text):
    if (text.get('attention_bias') or text.get('hidden_activation', 'silu') != 'silu'
            or text['rope_parameters'].get('rope_type', 'default') != 'default'
            or text['num_key_value_heads'] <= 0 or text['num_hidden_layers'] <= 0
            or any(s not in ('sliding_attention', 'full_attention') for s in text['layer_types'])):
        raise ValueError('unsupported packed Muse attention, rotary or activation configuration')
    pattern = tuple(s == 'sliding_attention' for s in text['layer_types'])
    cfg = MuseGlimmerConfig(
        n_layers=text['num_hidden_layers'], n_embd=text['hidden_size'], n_ff=text['intermediate_size'],
        n_heads=text['num_attention_heads'], n_kv_heads=text['num_key_value_heads'],
        head_dim=text['head_dim'], vocab_size=text['vocab_size'],
        rope_freq_base=text['rope_parameters']['rope_theta'], rms_eps=text['rms_norm_eps'],
        post_norm_eps=text['post_norm_eps'], sliding_window=text['sliding_window'],
        swa_pattern=pattern, logit_scale=text['output_multiplier'],
        final_logit_softcapping=text['final_logit_softcapping'],
    )
    if cfg.head_dim != 128 or cfg.n_heads != cfg.n_kv_heads * 16:
        raise ValueError('Muse attention requires head dimension 128 and 16 queries per KV head')
    theta = [cfg.rope_freq_base if local else 0 for local in pattern]
    if text.get('layer_rope_theta', theta) != theta:
        raise ValueError('expected sliding rotary and global NoPE attention')
    return cfg


def _matrix_loader(index, pack, backend, runtime, weights, allocations):
    def matrix(name, prefix, n, k):
        weight = FractionalQ4.load(index, prefix)
        if weight.packed.shape != (n, k // 2):
            raise ValueError(f'{prefix}: expected {n} x {k} fractional Q4 weights')
        with ExitStack() as stack:
            def upload(array):
                buf = malloc(array.nbytes, runtime=runtime)
                stack.callback(free, buf, runtime=runtime)
                copy_host_array_to_device(buf, array, runtime=runtime)
                return buf.ptr

            codes, scales, offsets = map(upload, (weight.packed, weight.scale, weight.offset))
            size = weight.packed.nbytes + weight.scale.nbytes + weight.offset.nbytes
            tiles = malloc(size, runtime=runtime)
            try:
                pack(codes, scales, offsets, tiles.ptr, n, k, runtime=runtime)
                runtime.stream_synchronize(0)
                allocation = device_allocation_from_buffer(name, tiles, (size,), DType.INT8)
            except BaseException:
                free(tiles, runtime=runtime)
                raise
            allocations[name] = allocation
        weights[name] = MuseGlimmerDeviceWeight(
            MuseGlimmerWeightSpec('fractional_q4_tiles', 'fractional_q4'), backend, {'tiles': allocation})

    return matrix


def materialize_text(path, *, backend, runtime):
    index, pack = _packed_index(path, backend=backend)
    text = index.config['text_config']
    cfg = text_config(text)
    weights, allocations = {}, {}
    owner = DeviceWeightMap(tensors=allocations)
    matrix = _matrix_loader(index, pack, backend, runtime, weights, allocations)

    def norm(name, data):
        allocation = load_host_array_to_device(name, data, runtime=runtime)
        allocations[name] = allocation
        weights[name] = MuseGlimmerDeviceWeight(
            MuseGlimmerWeightSpec('dense_f32', 'f32'), backend, {'raw': allocation})

    def read_norm(key):
        info = index.tensors[key]
        if info.dtype != 'BF16' or info.shape != (cfg.n_embd,):
            raise ValueError(f'{key}: expected BF16 vector of width {cfg.n_embd}')
        bits = np.frombuffer(read_tensor_storage_bytes(info), dtype='<u2')
        return (bits.astype(np.uint32) << 16).view(np.float32)

    h, q, kv, ff = cfg.n_embd, cfg.qkv_dim, cfg.kv_dim, cfg.n_ff
    try:
        norm('output_norm.weight', read_norm('model.language_model.norm.weight'))
        matrix('token_embd.weight', 'model.language_model.embed_tokens', cfg.vocab_size, h)
        matrix('output.weight', 'lm_head', cfg.vocab_size, h)
        for layer in range(cfg.n_layers):
            dst, src = f'blk.{layer}.', f'model.language_model.layers.{layer}.'
            # HF stores layer norm deltas, but the final norm above is absolute.
            for dest, source in (('attn_norm', 'input_layernorm'),
                                 ('post_attention_norm', 'post_attention_layernorm'),
                                 ('ffn_norm', 'pre_feedforward_layernorm'),
                                 ('post_ffw_norm', 'post_feedforward_layernorm')):
                norm(dst + dest + '.weight', 1 + read_norm(src + source + '.weight'))
            norm(dst + 'attn_q_norm.weight', np.full(cfg.head_dim, text['qk_scale_factor'], np.float32))
            norm(dst + 'attn_k_norm.weight', np.ones(cfg.head_dim, np.float32))
            # HF already uses half-split rotary order. Do not apply GGUF's permutation.
            for dest, source, n, k in (
                ('attn_q', 'self_attn.q_proj', q, h), ('attn_k', 'self_attn.k_proj', kv, h),
                ('attn_v', 'self_attn.v_proj', kv, h), ('attn_gate', 'self_attn.gate_proj', q, h),
                ('attn_output', 'self_attn.o_proj', h, q), ('ffn_up', 'mlp.up_proj', ff, h),
                ('ffn_gate', 'mlp.gate_proj', ff, h), ('ffn_down', 'mlp.down_proj', h, ff),
            ):
                matrix(dst + dest + '.weight', src + source, n, k)
        return MuseGlimmerLoadedWeights(cfg, backend, weights, owner)
    except BaseException:
        owner.free(runtime=runtime)
        raise


def assistant_config(index, target):
    from hipengine.kernels.cpu_reference.muse_glimmer_dflash import (
        DFLASH2_SELECTOR_MAX_RANK, DFLASH2_SELECTOR_MAX_TOP_K, MuseGlimmerDFlashConfig,
    )

    c = index.config
    spec = c.get('dflash_config')
    if not spec or c.get('is_causal') is not False:
        raise ValueError('expected a noncausal DFlash2 assistant configuration')
    # HF indexes the output of a layer. The session taps the input of the next.
    taps = tuple(i + 1 for i in spec['target_layer_ids'])
    cfg = MuseGlimmerDFlashConfig(
        n_layers=c['num_hidden_layers'], n_embd=c['hidden_size'], n_ff=c['intermediate_size'],
        n_heads=c['num_attention_heads'], n_kv_heads=c['num_key_value_heads'],
        head_dim=c['head_dim'], block_size=spec['block_size'], sliding_window=c['sliding_window'],
        rope_freq_base=c['rope_parameters']['rope_theta'], rms_eps=c['rms_norm_eps'],
        target_layers=taps, mask_token_id=spec['mask_token_id'],
        conv_kernel_size=spec['conv_kernel_size'], conv_group_size=spec['conv_group_size'],
        selector_rank=spec['selector_rank'], selector_top_k=spec['selector_top_k'],
    )
    if (cfg.n_embd != target.n_embd or c['vocab_size'] != target.vocab_size
            or not 0 <= cfg.mask_token_id < target.vocab_size or not taps
            or min(taps) < 1 or max(taps) >= target.n_layers or len(set(taps)) != len(taps)):
        raise ValueError('assistant embedding, vocabulary or feature layers do not match target')
    if (cfg.head_dim != 128 or cfg.n_kv_heads <= 0 or cfg.n_heads % cfg.n_kv_heads
            or not 1 <= cfg.n_heads // cfg.n_kv_heads <= 16 or cfg.n_layers <= 0
            or not 2 <= cfg.block_size <= 16 or cfg.conv_kernel_size != 2
            or cfg.conv_group_size <= 0 or cfg.n_embd % cfg.conv_group_size
            or not 0 < cfg.selector_rank <= DFLASH2_SELECTOR_MAX_RANK
            or not 0 < cfg.selector_top_k <= DFLASH2_SELECTOR_MAX_TOP_K
            or cfg.sliding_window <= 0 or not c.get('use_sliding_window')
            or c.get('attention_bias') or c.get('hidden_act', 'silu') != 'silu'
            or c['rope_parameters'].get('rope_type', 'default') != 'default'
            or len(c['layer_types']) != cfg.n_layers
            or any(t != 'sliding_attention' for t in c['layer_types'])):
        raise ValueError('unsupported DFlash2 assistant attention, convolution or selector geometry')
    return cfg


def load_assistant(index_and_pack, cfg, backend, runtime, weights, allocations):
    from hipengine.loading.muse_glimmer_gguf import upload_glimmer_tensor

    index, pack = index_and_pack
    matrix = _matrix_loader(index, pack, backend, runtime, weights, allocations)
    h, d, ff = cfg.n_embd, cfg.head_dim, cfg.n_ff
    q, kv = cfg.n_heads * d, cfg.n_kv_heads * d
    rank, vocab = cfg.selector_rank, index.config['vocab_size']
    conv = cfg.conv_kernel_size

    def dense(name, src, shape, *, f32=False):
        info = index.tensors[src]
        if info.dtype != 'BF16' or info.shape != shape:
            raise ValueError(f'{src}: expected BF16 {shape}')
        data = np.frombuffer(read_tensor_storage_bytes(info), dtype='<u2').reshape(shape)
        if f32:
            data = (data.astype(np.uint32) << 16).view(np.float32)
        weights[name], bufs = upload_glimmer_tensor(
            name, data, 'F32' if f32 else 'BF16', backend=backend, runtime=runtime,
        )
        allocations[name] = bufs['raw']

    matrix('fc.weight', 'fc', h, len(cfg.target_layers) * h)
    dense('enc.output_norm.weight', 'hidden_norm.weight', (h,), f32=True)
    dense('output_norm.weight', 'norm.weight', (h,), f32=True)
    dense('selector_hidden.weight', 'candidate_selector.hidden_projection.weight', (rank, h))
    for side in ('predecessor', 'successor'):
        dense(f'selector_{side}.weight', f'candidate_selector.{side}_codebook', (vocab, rank))
    for layer in range(cfg.n_layers):
        dst, src = f'blk.{layer}.', f'layers.{layer}.'
        for dest, source, size in (
            ('attn_norm', 'input_layernorm', h), ('ffn_norm', 'post_attention_layernorm', h),
            ('attn_q_norm', 'self_attn.q_norm', d), ('attn_k_norm', 'self_attn.k_norm', d),
        ):
            dense(dst + dest + '.weight', src + source + '.weight', (size,), f32=True)
        for dest, source in (('attn', 'attention_conv'), ('ffn', 'mlp_conv')):
            dense(dst + dest + '_conv_base', src + source + '.base_kernel', (2, conv, h), f32=True)
            dense(dst + dest + '_conv_proj.weight', src + source + '.kernel_projection.weight',
                  (2 * conv * (h // cfg.conv_group_size), h))
        for dest, source, n, k in (
            ('attn_q', 'self_attn.q_proj', q, h), ('attn_k', 'self_attn.k_proj', kv, h),
            ('attn_v', 'self_attn.v_proj', kv, h), ('attn_output', 'self_attn.o_proj', h, q),
            ('ffn_up', 'mlp.up_proj', ff, h), ('ffn_gate', 'mlp.gate_proj', ff, h),
            ('ffn_down', 'mlp.down_proj', h, ff),
        ):
            matrix(dst + dest + '.weight', src + source, n, k)
