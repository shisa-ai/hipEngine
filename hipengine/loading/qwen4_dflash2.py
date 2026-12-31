"""Translate a Qwen4 DFlash2 GGUF into the native drafter tensor contract."""
from hipengine.loading.dflash import DFlashDraftConfig
from hipengine.loading.gguf import GGUFReader
from hipengine.quant.gguf import GGMLQuantizationType, dequantization_supported


def qwen4_dflash2_contract(info, target):
    """The drafter's configuration and the file's tensor for each of its weights, from the header.

    ``target`` is the configuration of the model it drafts for. The search beside a
    model and the loader both ask here, so a file that is found also loads. Raises
    ``ValueError`` with what is wrong.
    """
    meta = info.metadata
    expected = {
        'general.architecture': 'dflash',
        'dflash.block_size': 8, 'dflash.embedding_length': 2048,
        'dflash.feed_forward_length': 6144, 'dflash.attention.head_count': 16,
        'dflash.attention.head_count_kv': 2, 'dflash.attention.key_length': 128,
        'dflash.attention.value_length': 128, 'dflash.rope.dimension_count': 128,
        'dflash.conv_group_size': 16, 'dflash.conv_kernel_size': 2,
        'dflash.selector_rank': 256, 'dflash.selector_top_k': 16,
        'dflash.attention.causal': True,
    }
    # A draft for this target reads its mixed hyper-connections. Some files say so.
    if meta.get('dflash.target_feature', 'hc_mixed') != 'hc_mixed':
        raise ValueError(f"DFlash2 cannot read target feature {meta['dflash.target_feature']}")
    for key, value in expected.items():
        if meta.get(key) != value:
            raise ValueError(f'DFlash2 requires {key}={value}, got {meta.get(key)}')
    needed = ('dflash.target_layers', 'tokenizer.ggml.mask_token_id', 'dflash.block_count', 'dflash.rope.freq_base',
              'dflash.attention.sliding_window', 'dflash.attention.sliding_window_pattern',
              'dflash.attention.layer_norm_rms_epsilon')
    missing = [key for key in needed if meta.get(key) is None]
    if missing:
        raise ValueError(f"DFlash2 file has no {', '.join(missing)}")
    layers = tuple(meta['dflash.target_layers'])
    depth = len(target.layer_types)
    vocab = target.vocab_size
    mask = meta['tokenizer.ggml.mask_token_id']
    count = meta['dflash.block_count']
    window = meta['dflash.attention.sliding_window']
    if (target.hidden_size != 2048 or not 0 <= mask < vocab or not 1 <= len(layers) <= 5
            or len(set(layers)) != len(layers) or not all(0 <= i < depth for i in layers)
            or count < 1 or window < 1 or list(meta['dflash.attention.sliding_window_pattern']) != [True] * count):
        raise ValueError('incompatible DFlash2 target taps, mask, hidden size or attention windows')
    config = DFlashDraftConfig(
        'DFlash2DraftModel', 8, mask, layers, depth, 2048, 2048, 2048 * len(layers),
        6144, count, 16, 2, 128, meta['dflash.rope.freq_base'], vocab, 'BF16',
        ('sliding_attention',) * count, sliding_windows=(window,) * count, causal=True,
        rms_norm_eps=meta['dflash.attention.layer_norm_rms_epsilon'],
        conv_kernel_size=2, conv_group_size=16, selector_rank=256, selector_top_k=16,
    )
    tensors = {tensor.name: tensor for tensor in info.tensors}
    sources = {}

    def add(name, source, *shape):
        tensor = tensors.get(source)
        if tensor is None:
            raise ValueError(f'DFlash2 file has no tensor {source}')
        # The drafter makes copies of its own from FP32, so any format that can be unpacked will do.
        if tensor.shape != shape or not dequantization_supported(GGMLQuantizationType[tensor.ggml_type_name]):
            raise ValueError(f'incompatible DFlash2 tensor {source}: {tensor.shape} {tensor.ggml_type_name}')
        sources[name] = source

    add('fc.weight', 'fc.weight', 2048, config.target_hidden_concat_size)
    add('hidden_norm.weight', 'enc.output_norm.weight', 2048)
    add('norm.weight', 'output_norm.weight', 2048)
    add('candidate_selector.hidden_projection.weight', 'selector_hidden.weight', 256, 2048)
    for side in ('predecessor', 'successor'):
        add(f'candidate_selector.{side}_codebook', f'selector_{side}.weight', vocab, 256)
    for i in range(count):
        for name, source, shape in (
            ('input_layernorm', 'attn_norm', (2048,)), ('post_attention_layernorm', 'ffn_norm', (2048,)),
            ('self_attn.q_norm', 'attn_q_norm', (128,)), ('self_attn.k_norm', 'attn_k_norm', (128,)),
            ('self_attn.q_proj', 'attn_q', (2048, 2048)), ('self_attn.k_proj', 'attn_k', (256, 2048)),
            ('self_attn.v_proj', 'attn_v', (256, 2048)), ('self_attn.o_proj', 'attn_output', (2048, 2048)),
            ('mlp.gate_proj', 'ffn_gate', (6144, 2048)), ('mlp.up_proj', 'ffn_up', (6144, 2048)),
            ('mlp.down_proj', 'ffn_down', (2048, 6144)),
        ):
            add(f'layers.{i}.{name}.weight', f'blk.{i}.{source}.weight', *shape)
        for name, source in (('attention_conv', 'attn'), ('mlp_conv', 'ffn')):
            add(f'layers.{i}.{name}.kernel_projection.weight', f'blk.{i}.{source}_conv_proj.weight', 512, 2048)
            add(f'layers.{i}.{name}.base_kernel', f'blk.{i}.{source}_conv_base', 2, 2, 2048)
    return config, sources


def load_qwen4_dflash2(path, target):
    reader = GGUFReader(path)
    config, sources = qwen4_dflash2_contract(reader.info, target)
    return config, {name: reader.dequantize_tensor(source) for name, source in sources.items()}
