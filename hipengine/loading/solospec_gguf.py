"""SoloSpec LoRA adapters in GGUF form for Muse Glimmer targets."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from hipengine.core.memory import DeviceBuffer, copy_host_array_to_device, free, malloc
from hipengine.loading.gguf import GGUFReader
from hipengine.loading.muse_glimmer_gguf import norm_to_neox_row_permutation

_QKV = ('attn_q', 'attn_k', 'attn_v')
_OUT = 'attn_output'


@dataclass(frozen=True)
class SoloSpecLayer:
    """Device FP16 factors: A stacked over Q, K and V, one B each, and the output pair."""

    qkv_a: int
    qkv_b: tuple[int, int, int]
    out_a: int
    out_b: int


@dataclass
class SoloSpecAdapter:
    layers: tuple[SoloSpecLayer, ...]
    rank: int
    scale: float
    mask_token_id: int
    draft_width: int
    nbytes: int
    _buffers: list[DeviceBuffer]

    def close(self, *, runtime) -> None:
        while self._buffers:
            free(self._buffers.pop(), runtime=runtime)


def load_solospec_adapter(path: str | Path, config, *, runtime,
                          mask_token_id: int | None = None) -> SoloSpecAdapter:
    """Upload the adapter. Q and K rows follow the target's rotary row order."""
    reader = GGUFReader(path)
    md = reader.info.metadata
    if md.get('general.type') != 'adapter' or md.get('adapter.type') != 'lora':
        raise ValueError(f'{path} is not a LoRA adapter GGUF')

    def field(name):
        return md.get(f'adapter.solospec.{name}', md.get(f'solospec.{name}'))

    mask = field('mask_token_id')
    mask = mask_token_id if mask is None else int(mask)
    if mask is None or not 0 <= mask < config.vocab_size:
        raise ValueError(f'{path} needs a mask token within the target vocabulary, got {mask}')
    width = int(field('width') or 0)
    if width < 0:
        raise ValueError(f'{path} declares draft width {width}')
    shapes = {'attn_q': (config.n_embd, config.qkv_dim), 'attn_k': (config.n_embd, config.kv_dim),
              'attn_v': (config.n_embd, config.kv_dim), _OUT: (config.qkv_dim, config.n_embd)}
    names = {f'blk.{i}.{p}.weight.lora_{s}' for i in range(config.n_layers) for p in shapes for s in 'ab'}
    present = {t.name: t for t in reader.info.tensors}
    if names != set(present):
        extra, missing = sorted(set(present) - names), sorted(names - set(present))
        raise ValueError(f'{path} must adapt Q, K, V and output of every layer: '
                         f'missing {missing[:3]}, unsupported {extra[:3]}')
    rank = int(present['blk.0.attn_q.weight.lora_a'].shape[0])
    for name, tensor in present.items():
        inputs, outputs = shapes[name.split('.')[2]]
        want = (rank, inputs) if name.endswith('a') else (outputs, rank)
        if tuple(tensor.shape) != want or tensor.ggml_type_name not in ('F16', 'F32'):
            raise ValueError(f'{name}: expected FP16 or FP32 {want}, got {tensor.ggml_type_name} {tensor.shape}')
    buffers: list[DeviceBuffer] = []

    def read(name, perm=None):
        dtype = np.float16 if present[name].ggml_type_name == 'F16' else np.float32
        value = np.asarray(reader.tensor_data(name)).view(dtype).reshape(present[name].shape)
        value = value.astype(np.float16) if perm is None else value[perm].astype(np.float16)
        if not np.isfinite(value).all():
            raise ValueError(f'{name} is not finite in FP16')
        return np.ascontiguousarray(value)

    def upload(value):
        buffers.append(malloc(value.nbytes, runtime=runtime))
        copy_host_array_to_device(buffers[-1], value, runtime=runtime)
        return buffers[-1].ptr

    heads = {'attn_q': config.n_heads, 'attn_k': config.n_kv_heads}
    layers = []
    try:
        for i in range(config.n_layers):
            def name(proj, side):
                return f'blk.{i}.{proj}.weight.lora_{side}'

            def perm(proj):
                if proj in heads and config.swa_pattern[i]:
                    return norm_to_neox_row_permutation(heads[proj], config.head_dim)
                return None

            layers.append(SoloSpecLayer(
                qkv_a=upload(np.concatenate([read(name(p, 'a')) for p in _QKV])),
                qkv_b=tuple(upload(read(name(p, 'b'), perm(p))) for p in _QKV),
                out_a=upload(read(name(_OUT, 'a'))), out_b=upload(read(name(_OUT, 'b'))),
            ))
    except BaseException:
        for buffer in buffers:
            free(buffer, runtime=runtime)
        raise
    return SoloSpecAdapter(tuple(layers), rank, float(md.get('adapter.lora.alpha') or rank) / rank, mask, width,
                           sum(b.nbytes for b in buffers), buffers)


__all__ = ['SoloSpecAdapter', 'SoloSpecLayer', 'load_solospec_adapter']
