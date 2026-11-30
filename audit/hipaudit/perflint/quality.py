"""Opt-in public-route logits and ownership probes, never a timing collector.

The first adapter observes c1 greedy GGUF. It records raw ownership facts rather
than manufacturing the complete device-control telemetry required by the profile
gate. Missing state or unsupported routes are explicit, not a numerical pass.
"""
from __future__ import annotations

import copy
import json
from contextlib import AbstractContextManager, contextmanager, nullcontext
from pathlib import Path
from types import MethodType, SimpleNamespace


@contextmanager
def capture_prefill_arguments(runner, *, read, phase="prefill"):
    """Snapshot actual layer scratch arguments, not post-step session defaults."""
    name = ("_run_full_attention_prefill_layer_aotriton" if phase == "prefill"
            else "_run_full_attention_attn_only")
    records = []
    original = getattr(runner, name, None)
    if original is None:
        yield records
        return
    had, prior = name in vars(runner), vars(runner).get(name)
    def wrapped(owner, layer_id, hidden_ptr, out_ptr, scratch, *args, **kwargs):
        from .device_controls import capture_spans
        resolve = getattr(scratch, 'decode_spans_for_layer', None) if phase == 'decode' else None
        actual_spans = resolve(layer_id) if resolve is not None else getattr(scratch, f"{phase}_spans", None)
        spans = capture_spans(actual_spans, read=read)
        spans["observation_point"] = f"before_full_attention_{phase}_layer"
        spans["limitations"] = ["Layer-call scratch snapshot, not proof of every kernel argument.",
                                "Transaction, routing and neighbor-isolation contracts are separate."]
        caches = {}
        for cache_name in ('key_cache', 'value_cache'):
            cache = getattr(scratch, cache_name, None)
            caches[cache_name] = ({'ptr': int(cache.ptr), 'nbytes': int(cache.nbytes)}
                                  if cache is not None else None)
        records.append({"layer_id": int(layer_id), "cache_views": caches,
                        "rows": getattr(scratch, 'rows', None),
                        "start": getattr(scratch, 'start', None),
                        "paged_max_context_len": kwargs.get('paged_max_context_len'),
                        "position": kwargs.get('position'), "spans": spans})
        if phase == 'prefill':
            append = capture_spans(getattr(scratch, 'append_spans', None), read=read)
            append['observation_point'] = spans['observation_point']
            append['limitations'] = list(spans['limitations'])
            records[-1]['append_spans'] = append
        return original(layer_id, hidden_ptr, out_ptr, scratch, *args, **kwargs)
    setattr(runner, name, MethodType(wrapped, runner))
    try:
        yield records
    finally:
        if had:
            setattr(runner, name, prior)
        else:
            delattr(runner, name)


def capture_execution_state(owner):
    """Read containment bookkeeping at the probe boundary, not a commit oracle."""
    fields = {}
    for name in ("_execution_stepped_request_ids", "_execution_committed_request_ids",
                 "_execution_completed_prefill_request_ids"):
        value = getattr(owner, name, None)
        fields[name.removeprefix("_execution_")] = sorted(value) if value is not None else None
    fields["mutation_window"] = getattr(owner, "_execution_mutation_window", None)
    return {"observation_point": "after_owner_compute_before_outer_publication",
            "fields": fields, "complete_transaction_contract": False}


def capture_sampling_state(row):
    """Snapshot the existing sampler owner; never reconstruct draws from steps."""
    state = getattr(row, "sampling_state", None)
    result = {name: getattr(state, name, None) for name in
              ("request_id", "row_index", "seed", "step_index", "rng_draw_count")}
    result.update({name: getattr(row, name, None) for name in
                   ('native_greedy', 'native_sampled', 'native_sampler')})
    return result


def read_logits(owner, row, phase):
    import numpy as np
    from hipengine.core.memory import DeviceBuffer, copy_device_to_host, host_array_ptr
    session = row.slot.session
    vocab = int(session.runner.vocab_size)
    host = np.empty(vocab, dtype=np.float32)
    if phase == "prefill" and row.slot.native_compact_prefill:
        packed = getattr(owner, "_resident_batch_owner", None) or session
        buffer = packed._verify_logits_buf
    else:
        buffer = session._logits_buf
    if buffer is None or int(buffer.nbytes) < host.nbytes:
        raise ValueError("public quality probe has no complete c1 logits buffer")
    copy_device_to_host(host_array_ptr(host), DeviceBuffer(int(buffer.ptr), host.nbytes),
                        host.nbytes, runtime=session.runtime)
    return host


def probe_row(owner, row, phase, input_token, *, logits=None):
    """Read existing outputs only; do not change sampling or request state."""
    import numpy as np
    session = row.slot.session
    if logits is None:
        logits = read_logits(owner, row, phase)
    else:
        logits = np.asarray(logits)
        if logits.ndim != 1 or logits.size != int(session.runner.vocab_size):
            raise ValueError('observed logits do not match the session vocabulary')
        logits = logits.copy()
    state = {"logits_finite": bool(np.all(np.isfinite(logits))),
             "state_finite": None, "kv_finite": None,
             "kv_layout": session.device_kv_layout_audit(), "checkpoint": None}
    packed_owner = getattr(row.slot, 'packed_decode_owner', None)
    if phase == 'decode' and getattr(packed_owner, '_packed_decode_state_dirty', False):
        state['state_observation'] = {
            'status': 'unavailable',
            'reason': 'Live state resides in the packed owner; session checkpoint may be stale.'}
        return logits, state
    # The existing checkpoint reader owns FP32 recurrent and token-major
    # BF16/INT8 state. Do not reinterpret FP16 state or noncontiguous storage.
    from hipengine.core.dtype import DType
    from hipengine.runtime.qwen35_gguf_runner import _gguf_device_kv_contiguous_base_row
    base = _gguf_device_kv_contiguous_base_row(session)
    state["kv_base_row"] = base
    from .device_controls import capture_spans, read_integer_tensor
    state["device_spans"] = capture_spans(
        getattr(session.scratch, "prefill_spans" if phase == "prefill" else "decode_spans", None),
        read=lambda tensor: read_integer_tensor(tensor, runtime=session.runtime))
    if (not session.runner.fp16_recurrent_state
            and session.kv_storage_dtype == DType.BF16
            and state["kv_layout"]["storage_layout"] == "uniform"
            and base is not None and state["kv_layout"]["contiguous_in_backing"]):
        from dataclasses import replace
        from hipengine.runtime.qwen35_gguf_runner import _gguf_device_kv_contiguous_cache_view
        from scripts.gguf_decode_graph_g5 import _capture_checkpoint
        # The checkpoint helper expects request-relative token-major caches;
        # production scratch holds shared pool planes. A plain data object
        # avoids session descriptors backed by shared mutable storage.
        cfg = session.runner.weights.config
        row_bytes = int(cfg.head_count_kv) * int(cfg.key_length) * DType.BF16.itemsize
        def views(caches):
            return tuple(None if c is None else _gguf_device_kv_contiguous_cache_view(
                session, c, row_nbytes=row_bytes) for c in caches)
        view = SimpleNamespace(runner=session.runner, runtime=session.runtime,
            kv_storage_dtype=session.kv_storage_dtype,
            _hidden_seed_fp32_populated=getattr(session, "_hidden_seed_fp32_populated", False),
            scratch=replace(session.scratch, full_key_caches=views(session.scratch.full_key_caches),
                            full_value_caches=views(session.scratch.full_value_caches)))
        checkpoint = _capture_checkpoint(view, position=session.position,
                input_token_id=input_token, predicted_token_id=row.slot.prev_token)
        state['cache_backing'] = {
            'row_nbytes': row_bytes,
            'block_size': getattr(getattr(session, 'kv_policy', None), 'block_size', None),
            'layers': [
                {'layer': layer, 'key_cache': {'ptr': int(key.ptr), 'nbytes': int(key.nbytes)},
                 'value_cache': {'ptr': int(value.ptr), 'nbytes': int(value.nbytes)}}
                for layer, (key, value) in enumerate(zip(session.scratch.full_key_caches,
                                                        session.scratch.full_value_caches, strict=True))
                if key is not None and value is not None
            ],
        }
        state["checkpoint"] = checkpoint
        linear = checkpoint["linear_states"]
        kv = checkpoint["kv_states"]
        state["state_finite"] = all(r[k]["finite"] for r in linear for k in ("conv", "recurrent")) if linear else None
        state["kv_finite"] = all(r[k]["finite"] for r in kv for k in ("key", "value")) if kv else None
    return logits, state


class PublicQualityCapture(AbstractContextManager):
    def __init__(self, runner, *, probe=probe_row, scheduler=None):
        self.runner, self.probe = runner, probe
        self.scheduler = scheduler
        self.scheduler_events = []
        self.scheduler_original = None
        self.scheduler_append_original = None
        self.scheduler_appends = []
        self.originals, self.rows, self.logits, self.unavailable = [], [], [], []
        self.prefilled = set()
        self.publications = []
        self.commit_events = None

    def __enter__(self):
        try:
            name = 'note_execution_commit'
            commit = getattr(self.runner, name, None)
            if commit is not None:
                self.commit_events = []
                self.originals.append((name, name in vars(self.runner), vars(self.runner).get(name)))
                def committed(owner, request_id, *args, _commit=commit, **kwargs):
                    event = {'request_id': request_id, 'ordinal': len(self.commit_events),
                             'status': 'entered', 'observation_point': 'note_execution_commit'}
                    self.commit_events.append(event)
                    try:
                        result = _commit(request_id, *args, **kwargs)
                    except BaseException as error:
                        event.update(status='raised', exception_type=type(error).__name__)
                        raise
                    event['status'] = 'returned'
                    return result
                setattr(self.runner, name, MethodType(committed, self.runner))
            if self.scheduler is not None:
                name = "record_generated_events"
                original = getattr(self.scheduler, name)
                self.scheduler_original = (name, name in vars(self.scheduler), vars(self.scheduler).get(name))
                def recorded(owner, tokens, *args, _original=original, **kwargs):
                    events = _original(tokens, *args, **kwargs)
                    self.scheduler_events.extend({"request_id": event.request_id,
                        "token_id": event.token_id, "finished": event.finished,
                        "request_completed": event.completed is not None} for event in events)
                    return events
                setattr(self.scheduler, name, MethodType(recorded, self.scheduler))
                append_name = '_append_generated_token_with_stream_chunk'
                append = getattr(self.scheduler, append_name, None)
                if append is not None:
                    self.scheduler_append_original = (append_name, append_name in vars(self.scheduler),
                                                      vars(self.scheduler).get(append_name))
                    def appended(owner, token, *args, _append=append, **kwargs):
                        record = {'request_id': token.request_id, 'token_id': token.token_id,
                                  'finished': token.finished, 'status': 'entered',
                                  'observation_point': 'scheduler_token_append',
                                  'ordinal': len(self.scheduler_appends)}
                        self.scheduler_appends.append(record)
                        try:
                            result = _append(token, *args, **kwargs)
                        except BaseException as error:
                            record.update(status='raised', exception_type=type(error).__name__)
                            raise
                        record.update(status='returned', request_completed=result[0] is not None)
                        return result
                    setattr(self.scheduler, append_name, MethodType(appended, self.scheduler))
            name = "decode_batch"
            original = getattr(self.runner, name, None)
            if original is not None:
                had, prior = name in vars(self.runner), vars(self.runner).get(name)
                def published(owner, work, *args, _original=original, **kwargs):
                    submitted = {name: list(getattr(work, name)) if getattr(work, name, None) is not None else None
                                 for name in ('request_ids', 'slot_ids', 'active_mask')}
                    result = _original(work, *args, **kwargs)
                    self.publications.append({
                        "requested_ids": submitted['request_ids'],
                        "submitted_work": submitted,
                        "tokens": [{"request_id": token.request_id, "token_id": token.token_id,
                                    "finished": token.finished} for token in result],
                        "execution_manifest": copy.deepcopy(getattr(owner, '_last_execution_manifest', None)),
                        "observation_point": "decode_batch_return_before_scheduler_commit"})
                    return result
                self.originals.append((name, had, prior))
                setattr(self.runner, name, MethodType(published, self.runner))
            for name, phase in (("prefill_batch", "prefill"), ("_step_native_rows", "decode")):
                original = getattr(self.runner, name)
                had, prior = name in vars(self.runner), vars(self.runner).get(name)
                def wrapped(owner, item, *args, _original=original, _phase=phase, **kwargs):
                    rows = ([owner._row(i) for i in item.request_ids] if _phase == "prefill" else list(item))
                    inputs = [int(r.prompt_ids[-1]) if _phase == "prefill" else int(r.slot.prev_token) for r in rows]
                    model = getattr(getattr(owner, "generator", None), "_shared_runner", None)
                    from .device_controls import read_integer_tensor
                    context = (capture_prefill_arguments(model, phase=_phase, read=lambda tensor: read_integer_tensor(
                        tensor, runtime=model.runtime)) if model is not None
                        else nullcontext([]))
                    from .kv_write_probe import capture_kv_writes
                    from hipengine.runtime import qwen35_gguf_layer_attn
                    write_context = (capture_kv_writes(qwen35_gguf_layer_attn,
                        read=lambda tensor: read_integer_tensor(tensor, runtime=model.runtime))
                        if _phase == 'decode' and model is not None else nullcontext([]))
                    from .kv_transfer_probe import capture_kv_transfers
                    from hipengine.runtime.qwen35_gguf_runner import Qwen35GGUFResidentSession
                    transfer_context = (capture_kv_transfers(Qwen35GGUFResidentSession)
                                        if _phase == 'prefill' else nullcontext([]))
                    from .prefill_output_probe import capture_prefill_outputs, read_prefill_outputs
                    output_context = (capture_prefill_outputs(Qwen35GGUFResidentSession, read=read_prefill_outputs)
                                      if _phase == 'prefill' and model is not None else nullcontext([]))
                    from .decode_output_probe import capture_decode_outputs
                    decode_context = (capture_decode_outputs(Qwen35GGUFResidentSession)
                                      if _phase == 'decode' and model is not None else nullcontext([]))
                    with context as prefill_arguments, write_context as kv_writes, transfer_context as transfers, output_context as outputs, decode_context as decode_outputs:
                        result = _original(item, *args, **kwargs)
                    if len(rows) != 1:
                        if _phase == 'prefill':
                            self._record_packed_prefill(owner, rows, inputs, outputs)
                        else:
                            self._record_packed_decode(owner, rows, inputs, decode_outputs)
                        return result
                    row = rows[0]
                    if row.slot is not None and (_phase != "prefill" or row.request_id not in self.prefilled):
                        self._record(owner, row, _phase, inputs[0])
                        self.rows[-1][f"{_phase}_layer_arguments"] = prefill_arguments
                        self.rows[-1]['kv_write_calls'] = kv_writes
                        self.rows[-1]['kv_transfer_calls'] = transfers
                        if _phase == 'prefill':
                            import numpy as np
                            matched = [logits for output in outputs
                                       for session, logits in output.get('readback', [])
                                       if session is row.slot.session]
                            self.rows[-1]['prefill_output_readback'] = {
                                'observed_outputs': len(matched),
                                'last_output_matches': bool(np.array_equal(matched[-1], self.logits[-1])) if matched else None,
                                'scope': 'Slab-return logits compared with post-prefill readback for the same session.'}

                        if _phase == "prefill":
                            self.prefilled.add(row.request_id)
                    return result
                self.originals.append((name, had, prior))
                setattr(self.runner, name, MethodType(wrapped, self.runner))
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def _record_packed_decode(self, owner, rows, inputs, outputs):
        for row, input_token in zip(rows, inputs, strict=True):
            if row.slot is None:
                self.unavailable.append(f'request {row.request_id}: decode session unavailable')
                continue
            matches = [logits for output in outputs for session, logits in output.get('readback', [])
                       if session is row.slot.session]
            if len(matches) != 1:
                self.unavailable.append(f'request {row.request_id}: unique packed decode logits mapping unavailable')
                continue
            self._record(owner, row, 'decode', input_token, observed_logits=matches[0])
            self.rows[-1]['logits_observation_point'] = 'step_batch_native_return'

    def _record_packed_prefill(self, owner, rows, inputs, outputs):
        for row, input_token in zip(rows, inputs, strict=True):
            if row.slot is None or row.request_id in self.prefilled:
                continue
            matches = [logits for output in outputs for session, logits in output.get('readback', [])
                       if session is row.slot.session]
            if not matches:
                self.unavailable.append(f'request {row.request_id}: packed prefill logits mapping unavailable')
                continue
            self._record(owner, row, 'prefill', input_token, observed_logits=matches[-1])
            self.rows[-1]['logits_observation_point'] = 'packed_slab_return'
            self.prefilled.add(row.request_id)

    def _record(self, owner, row, phase, input_token, *, observed_logits=None):
        import numpy as np
        if observed_logits is None:
            logits, state = self.probe(owner, row, phase, input_token)
        else:
            logits, state = self.probe(owner, row, phase, input_token, logits=observed_logits)
        slot = row.slot
        lease_session = getattr(getattr(row, "lease", None), "session", None)
        allocation = getattr(row, "kv_allocation", None)
        resident_storage_slot = getattr(slot.session, "_resident_slot_index", None)
        physical_slot = None
        if phase == 'decode':
            group = (getattr(owner, '_last_execution_manifest', None) or {}).get('physical_group', {})
            request_ids = group.get('request_ids') or []
            slot_ids = group.get('global_slot_indices') or []
            if (len(request_ids) == len(slot_ids) and request_ids.count(row.request_id) == 1):
                observed_slot = slot_ids[request_ids.index(row.request_id)]
                if type(observed_slot) is int and observed_slot >= 0:
                    physical_slot = observed_slot
        owners = [row.request_id, slot.request_id, getattr(allocation, "request_id", None)]
        consistent = (None if None in owners or lease_session is None else
                      len(set(owners)) == 1 and lease_session is slot.session)
        self.rows.append({"phase": phase, "request_id": row.request_id,
            "slot_request_id": slot.request_id, "kv_request_id": owners[-1],
            "kv_allocation": {
                "request_id": getattr(allocation, 'request_id', None),
                "block_ids": list(allocation.block_ids) if getattr(allocation, 'block_ids', None) is not None else None,
                "chunk_start_block_id": getattr(allocation, 'chunk_start_block_id', None),
                "pool_page_capacity": getattr(allocation, 'pool_page_capacity', None),
            },
            "lease_matches_slot": lease_session is slot.session if lease_session is not None else None,
            "ownership_consistent": consistent, "input_token_id": input_token,
            "execution_state": capture_execution_state(owner),
            "sampling_state": capture_sampling_state(row),
            "position": int(slot.session.position) - 1, "context_length": int(slot.session.position),
            "slot_position": int(slot.seq_position), "physical_slot": int(physical_slot) if physical_slot is not None else None,
             "resident_storage_slot": int(resident_storage_slot) if resident_storage_slot is not None else None,
            "generated_ids": list(slot.generated_ids), "selected_token_id": int(slot.prev_token),
            "logits_argmax": int(np.argmax(logits)), "state": state,
            "execution_manifest": copy.deepcopy(getattr(owner, "_last_execution_manifest", {})) if phase == "decode" else None})
        self.logits.append(logits)

    def __exit__(self, *exc):
        if self.scheduler_append_original is not None:
            name, had, prior = self.scheduler_append_original
            if had: setattr(self.scheduler, name, prior)
            else: delattr(self.scheduler, name)
            self.scheduler_append_original = None
        if self.scheduler_original is not None:
            name, had, prior = self.scheduler_original
            if had: setattr(self.scheduler, name, prior)
            else: delattr(self.scheduler, name)
            self.scheduler_original = None
        for name, had, prior in reversed(self.originals):
            if had: setattr(self.runner, name, prior)
            else: delattr(self.runner, name)
        self.originals.clear()

    def save(self, directory, index):
        import numpy as np
        from .evidence import file_digest
        directory = Path(directory).resolve()
        directory.mkdir(parents=True, exist_ok=True)
        payload = {"schema_version": 1, "kind": "perflint_public_quality", "rows": self.rows,
                   "unavailable": self.unavailable, "logits": None,
                   "publications": self.publications,
                   "commit_events": self.commit_events,
                   "scheduler_events": self.scheduler_events if self.scheduler is not None else None,
                   "scheduler_appends": self.scheduler_appends if self.scheduler is not None else None,
                   "limitations": ["Host request/slot/KV ownership and live state readbacks, not complete device control telemetry.",
                                   "Free-running outputs: compare logits only when input-token schedules match.",
                                   "Explicit synchronization/readbacks make this unsuitable for timing."]}
        if self.logits:
            path = directory / f"sample-{index}-logits.npy"
            np.save(path, np.stack(self.logits))
            payload["logits"] = {"path": str(path), "sha256": file_digest(path)}
        path = directory / f"sample-{index}.json"
        path.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n")
        return {"path": str(path), "sha256": file_digest(path)}
