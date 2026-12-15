"""Screen compact integer Q4_K gate/up on actual Hy4 routes, without changing inference."""
import argparse
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np

from hipengine import LLM, SamplingParams
from hipengine.core.memory import DeviceMemoryArena
from hipengine.core.runtime import MemcpyKind
from hipengine.kernels.backends import hip_target_arch_environment
from hipengine.kernels.cpu_reference.hy4 import sigmoid
from hipengine.kernels.hip_gfx1100.quant import gguf_q4_k_q8_1_selected_prefill as mmq
from hipengine.quant.gguf import GGMLQuantizationType as Q
from hipengine.runtime.hy4_runner import Hy4Session
from hipengine.runtime.hy4_weights import Hy4Weights

KERNELS = {
    'mmq_k32': mmq.gguf_q4_k_selected_dual_q8_1_ds4_mmq32_prefill_compact32_bf16_bf16_out,
    'mmq_k128': mmq.gguf_q4_k_selected_dual_q8_1_ds4_mmq32x128_prefill_compact32_bf16_bf16_out,
}


def route_metadata(ids, experts):
    flat = ids.reshape(-1)
    assert 0 <= flat.min() <= flat.max() < experts
    order = np.argsort(flat, kind='stable')
    counts = np.bincount(flat, minlength=experts)
    starts = np.r_[0, np.cumsum(counts, dtype=np.int64)]
    tiles = (counts + 31) // 32
    padded_starts = np.r_[0, np.cumsum(tiles * 32, dtype=np.int64)]
    tile_experts = np.repeat(np.arange(experts, dtype=np.int64), tiles)
    sources = order.astype(np.int64, copy=False) // ids.shape[1]
    assert starts[-1] == ids.size and padded_starts[-1] == 32 * tile_experts.size
    return order, sources, starts, padded_starts, tile_experts


def activate(pair, limit):
    gate, up = pair
    gate = np.minimum(gate, limit)
    return gate * sigmoid(gate) * np.clip(up, -limit, limit)


def screen(w, first, second, x, ids, limit, original, library):
    a, shape, codec, _ = w._device[first]
    b, other_shape, other_codec, _ = w._device[second]
    experts, n, k = shape
    rows, lanes = ids.shape
    assert codec == other_codec == Q.Q4_K and shape == other_shape
    assert rows == 32 and x.shape == (rows, k) and x.dtype == np.float32 and k % 256 == n % 32 == 0
    rt = w.runtime
    opts = dict(runtime=rt, library=library)
    words = np.empty((ids.size, 2, n), dtype=np.uint16)
    sizes = (2 * rows * k, rows * (k // 128) * 144, 8 * ids.size,
             8 * (experts + 1), 8 * (experts + 1), 8 * ids.size, words.nbytes)
    arena = DeviceMemoryArena.create(sum(sizes) + len(sizes) * 4096, runtime=rt)
    try:
        xp, d4, srcp, starts_p, padded_p, tile_p, yp = (arena.allocate(size).ptr for size in sizes)

        def baseline():
            pair = original(w, first, second, x, ids)
            return pair, activate(pair, limit)

        def candidate(launch):
            order, source, starts, padded, tile_ids = route_metadata(ids, experts)
            bits = np.ascontiguousarray(x).view(np.uint32)
            bf16 = ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16).astype(np.uint16)
            for ptr, array in ((xp, bf16), (srcp, source), (starts_p, starts),
                               (padded_p, padded), (tile_p, tile_ids)):
                rt.memcpy(ptr, array.ctypes.data, array.nbytes, MemcpyKind.HOST_TO_DEVICE)
            mmq.gguf_q8_1_mmq_ds4_pack_bf16(xp, d4, rows, k, **opts)
            # Both existing kernels use one activation plane and the source
            # map references only the original (unpadded) input rows.
            launch(d4, srcp, starts_p, padded_p, tile_p, a, b, yp,
                   ids.size, k, n, n, experts, int(padded[-1]), **opts)
            rt.memcpy(words.ctypes.data, yp, words.nbytes, MemcpyKind.DEVICE_TO_HOST)
            compact = ((words.astype(np.uint32) << 16).view(np.float32)).transpose(1, 0, 2)
            restored = np.empty_like(compact, order='C')
            restored[:, order] = compact
            pair = restored.reshape(2, rows, lanes, n)
            return pair, activate(pair, limit)

        arms = {'fp32': baseline, **{arm: partial(candidate, launch) for arm, launch in KERNELS.items()}}
        ref_pair, ref_active = baseline()
        reference = tuple(v.astype(np.float64) for v in (*ref_pair, ref_active))
        norms = tuple(np.linalg.norm(v.ravel()) for v in reference)
        assert all(np.isfinite(v).all() for v in reference) and min(norms) > 0
        errors = {}
        narrow = None
        for arm in KERNELS:
            pair, active = arms[arm]()
            repeat, repeat_active = arms[arm]()
            for value, check in zip((*pair, active), (*repeat, repeat_active), strict=True):
                assert np.isfinite(value).all()
                np.testing.assert_array_equal(value.view('u4'), check.view('u4'))
            if narrow is None:
                narrow = pair
            else:
                np.testing.assert_array_equal(pair.view('u4'), narrow.view('u4'))
            errors[arm] = {}
            for name, want, norm, value in zip(('gate', 'up', 'activated'), reference, norms, (*pair, active), strict=True):
                error = value.astype(np.float64) - want
                errors[arm][name] = {'relative_l2': float(np.linalg.norm(error.ravel()) / norm),
                                     'max_abs': float(np.abs(error).max())}
        keys = tuple(arms)
        samples = {key: [] for key in keys}
        for rep in range(6):
            shift = rep % len(keys)
            order = keys[shift:] + keys[:shift]
            for arm in order if rep < len(keys) else reversed(order):
                start = perf_counter_ns()
                arms[arm]()
                samples[arm].append(perf_counter_ns() - start)
    finally:
        arena.close()
    _, _, starts, padded, _ = route_metadata(ids, experts)
    return ref_pair, dict(shape=shape, routes_shape=ids.shape, clip=limit,
                          operand_sha256=sha256(x.tobytes() + ids.tobytes()).hexdigest(),
                          active_experts=int(np.count_nonzero(np.diff(starts))), padded_routes=int(padded[-1]),
                          errors=errors, samples_ns=samples,
                          speedup={a: median(samples['fp32']) / median(samples[a]) for a in KERNELS})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('model', 'reference', 'prior_screen', 'output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    ref = json.loads(args.reference.read_bytes())
    prior = json.loads(args.prior_screen.read_bytes())
    cases = [c for c in ref['cases'] if len(c['tokens']) == 129]
    layers, offsets = {1, 21, 41}, {0, 64, 96}
    hashes = {(r['case'], r['depth'], r['layer']): r['operand_sha256'] for r in prior['rows']}
    assert len(cases) == 2 and len(hashes) == len(cases) * len(layers) * len(offsets)
    with hip_target_arch_environment('gfx1151'):
        library = mmq.build_gguf_q4_k_q8_1_selected_prefill()

    depth = None
    results = []
    control_ids = {}
    original, original_chunk = Hy4Weights.selected_pair, Hy4Session.prefill_chunk

    def chunk(session, tokens, **kw):
        nonlocal depth
        depth = session.position
        try:
            return original_chunk(session, tokens, **kw)
        finally:
            depth = None

    llm = LLM(args.model, backend='hip_gfx1151', max_sequence_length=512)
    try:
        llm.prepare()
        cfg = llm._get_text_generator().model.config
        for case in cases:
            seen = set()

            def pair(w, first, second, x, ids):
                layer = int(first.split('.')[1])
                if depth not in offsets or layer not in layers or ids.ndim != 2 or len(ids) != 32:
                    return original(w, first, second, x, ids)
                assert (depth, layer) not in seen
                seen.add((depth, layer))
                control, row = screen(w, first, second, x, ids, cfg.clamps[layer], original, library)
                assert row['operand_sha256'] == hashes[case['id'], depth, layer]
                results.append(dict(case=case['id'], depth=depth, layer=layer, **row))
                print(case['id'], depth, layer, row['speedup'], flush=True)
                return control

            with patch.object(Hy4Session, 'prefill_chunk', chunk), patch.object(Hy4Weights, 'selected_pair', pair):
                out, = llm.generate_detailed(case['tokens'], SamplingParams(max_tokens=3, temperature=0, ignore_eos=True))
            expected, = {tuple(r['output_ids'][:3]) for r in ref['rows'] if r['case'] == case['id']}
            assert out.generated_token_ids == expected and out.finish_details.sampler_mode == 'greedy_fast'
            assert seen == {(d, layer) for d in offsets for layer in layers}
            control_ids[case['id']] = expected
        args.output.write_text(json.dumps(dict(control_ids=control_ids, rows=results), indent=2) + '\n')
    finally:
        llm.close()


if __name__ == '__main__':
    main()
