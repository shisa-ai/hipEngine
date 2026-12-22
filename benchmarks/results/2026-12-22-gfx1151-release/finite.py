"""Check independent prefill logits outside the timed AR requests."""
import json
import sys
from contextlib import closing, ExitStack
from pathlib import Path

import numpy as np

from hipengine import LLM
from scripts import qwen4exp_canonical_ar_bench as canon


def prefill(g, family, ids, stack):
    if family in ('moe', 'dense', 'ud', 'ornith'):
        g.declare_serving_capacity(1)
        s, _ = stack.enter_context(g._resident_session_scope(
            shared_runner=g._get_shared_runner(), pool_name='qa', max_sequence_length=4096))
        s.reset()
        chunk = 256 if family == 'dense' else 512
        for start in range(0, len(ids), chunk):
            last = start + chunk >= len(ids)
            r, = s.prefill_batch_native([ids[start:start+chunk]], sessions=[s],
                full_prompt_lengths=[len(ids)], sample_output=last, return_logits=last,
                require_logits=last)
        return r.logits
    if family == 'paro':
        from hipengine.generation.qwen35_paro import resolve_kv_policy
        from hipengine.core.memory import copy_device_to_host
        s = g._get_session(g._get_runner(), max_sequence_length=4096, kv_policy=resolve_kv_policy('bf16'))
        s.reset()
        s.prefill_native(ids)
        row = np.empty(s.vocab_size, np.float32)
        copy_device_to_host(row.ctypes.data, s.lm_logits, row.nbytes, runtime=s.runtime)
        return row
    if family == 'muse':
        return g._ensure_session().prefill(ids)
    if family == 'nemo':
        return g._prefill(g._ensure_runner(), ids)
    if family == 'gemma':
        s = g._ensure_runner()
        s.reset()
        return s.forward(ids)
    assert family in ('q4', 'flash')
    resident = g.create_resident_model_runner(capacity=1)
    resident.prepare()
    g.runner.reset()
    return g.runner.prefill(ids).logits


def main():
    family, model, dest = sys.argv[1:]
    assert not Path(dest).exists()
    with closing(LLM(model, backend='hip_gfx1151', max_sequence_length=4096,
                     max_active_requests=1, prefix_cache='off', speculative_mtp_serving='off')) as llm, ExitStack() as stack:
        g = llm._get_text_generator()
        text, _ = canon._category_material(canon._read_prompt_rows(canon.DEFAULT_SOURCE_PROMPTS), 'code')
        if family in ('q4', 'flash'):
            ids = canon._exact_case_tokens(g.tokenizer, category_material=text, target_tokens=512)
        else:
            ids = list(g.tokenize(text))
            ids = (ids * (512 // len(ids) + 1))[:512]
        row = np.asarray(prefill(g, family, ids, stack)).reshape(-1)
        assert row.size > 10000 and np.isfinite(row).all() and row.max() > row.min()
        report = dict(prompt=canon.token_ids_sha256(ids), count=row.size, minimum=float(row.min()),
                      maximum=float(row.max()), finite=True, manifest=llm.execution_profile_manifest_sha256)
    print(report)
    Path(dest).write_text(json.dumps(report) + '\n')


if __name__ == '__main__':
    main()
