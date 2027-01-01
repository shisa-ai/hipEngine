"""Bind GGUF tensor layouts to the shared Inkling text traversal."""

import time
from contextlib import ExitStack, closing
from functools import partial
from types import SimpleNamespace

import numpy as np

from hipengine.core.hip import HipMemcpyKind, set_capture_stream
from hipengine.core.memory import free, malloc
from hipengine.core.pm4.transport import create_graph_submission
from hipengine.kernels.cpu_reference.inkling2_mini import select_expert_routes, split_expert_activation
from hipengine.kernels.hip_gfx1100.norm.inkling2_residual import launch_resident_tick
from hipengine.loading.inkling2_gguf_device import SHARED_DECODE_ROWS
from hipengine.runtime.inkling2_mini_reference import Inkling2TextReference, _rms


_PROJECTED = {
    "attn.wq_du.weight": "attn_q", "attn.wk_dv.weight": "attn_k", "attn.wv_dv.weight": "attn_v",
    "attn.wo_ud.weight": "attn_output", "attn.wr_du.weight": "attn_rel",
    "attn.attn_sink_proj.weight": "attn_sink_proj", "attn.gate_attn.weight": "attn_gate",
    "attn.k_sconv.weight_proj": "attn_k_conv_proj", "attn.v_sconv.weight_proj": "attn_v_conv_proj",
    "mlp.gate.weight": "ffn_gate_inp",
}
_COEFFICIENTS = {
    "attn_norm.weight": "attn_norm", "q_input_norm.weight": "attn_q_inp_norm",
    "k_input_norm.weight": "attn_k_inp_norm", "v_input_norm.weight": "attn_v_inp_norm",
    "mlp_norm.weight": "ffn_norm", "attn.q_l2_clip.scale": "attn_q_clip", "attn.rel_l2_clip.scale": "attn_rel_clip",
}


def _conv_tensor(x):
    return x[:, None, :]


def _dynamic_static_taps(x):
    return x[:, ::-1].T


def _local_query(x):
    return x.reshape(-1)


class _TextWeights:
    def __init__(self, source):
        self.source = source
        mapping = source.mapping
        self.names = {}
        self.views = {}
        self._coefficients = {}

        def bind(alias, tensor, view=None):
            self.names[alias] = tensor
            if view is not None:
                self.views[alias] = view

        for alias, name in (("embed", "token_embd"), ("embed_norm", "token_embd_norm"),
                            ("unembed", "output"), ("norm", "output_norm")):
            bind(alias + ".weight", mapping.root[name + ".weight"])
        bind("attn_res.output_query", mapping.root["output_res_query.weight"])
        for i, layer in enumerate(mapping.layers):
            prefix = f"layers.{i}."
            t = layer.tensors

            def add(alias, name, view=None):
                bind(prefix + alias, t[name + ".weight"], view)

            for alias, name in {**_PROJECTED, **_COEFFICIENTS}.items():
                if name + ".weight" in t:
                    add(alias, name)
            for stem in ("k", "v"):
                add(f"attn.{stem}_sconv." + ("weight" if layer.is_local else "static_w"), f"attn_{stem}_conv",
                    _conv_tensor if layer.is_local else _dynamic_static_taps)
            add("attn_sconv.weight", "attn_post_conv", _conv_tensor)
            add("mlp_sconv.weight", "ffn_post_conv", _conv_tensor)
            add("attn.rel_logits_proj.proj", "attn_rel_bias", np.transpose)
            if i:
                bind(f"attn_res.attn_queries.{i - 1}", t["attn_res_query.weight"], _local_query if layer.is_local else None)
            bind(f"attn_res.mlp_queries.{i}", t["ffn_res_query.weight"])
            for stem, ctl in zip(("attn", "k", "v", "mlp"), layer.controllers):
                for op in ("down", "forget", "gain"):
                    bind(prefix + f"controllers.{stem}.{op}_weight", getattr(ctl, op))

    def dense(self, name, selector=...):
        tensor = self.names[name]
        if selector is not ...:
            return self.source.decode(tensor, selector)
        result = self._coefficients.get(name)
        if result is not None:
            return result
        data = self.source.decode(tensor)
        if name in self.views:
            data = self.views[name](data)
        # Cache small coefficients, not any expanded projection bank.
        if data.nbytes <= 128 * 1024:
            self._coefficients[name] = data
        return data


class Inkling2GGUFText(Inkling2TextReference):
    def __init__(self, weights, *, projection=None):
        m = self.mapping = weights.mapping
        self.gguf = weights
        super().__init__({"text_config": {
            "loop_config": {"core_start": m.loop_start},
            "vocab_size": m.vocab_size, "unpadded_vocab_size": m.vocab_size,
            "hidden_size": m.hidden_size, "model_max_length": m.max_context,
            "sliding_window_size": m.sliding_window, "rel_extent": m.relative_extent,
            "rms_norm_eps": m.rms_eps, "qk_l2_clip_threshold": m.qk_clip, "rel_l2_clip_threshold": m.relative_clip,
            "sconv_kernel_size": m.conv_taps, "n_layers_per_attn_res_block": m.residual_block,
            "log_scaling_alpha": m.log_scale_alpha, "log_scaling_n_floor": m.log_scale_floor,
            "final_logit_softcapping": m.logit_cap,
        }}, _TextWeights(weights), plan=m.plan)
        self.projection = projection
        if projection is not None:
            self.project_device = self.project_block_device = self._project_device
            self.project_many_transformed = self._project_many_transformed
            self.project_groups_transformed = self._project_groups_transformed
            self.resident_controllers = (self._resident_controllers if projection.supports_resident_controllers
                                         else None)
            self.resident_attention = self._resident_attention if projection.supports_resident_attention else None
            self.resident_block = self._resident_block if projection.supports_resident_block else None
        self._graphs = {}
        self._graph_disabled = False
        self._graph_replays = 0
        self._graph_captures = 0
        self._graph_capture_seconds = 0.0
        self._query_bank_ptr = None
        self._query_rows = None
        self.decode_graph = False
        self._greedy_rows = None  # Inputs of the head whose tokens several sessions got.

    def _resident_attention(self, session, visit, inputs, messages, norm_names):
        """Attention half of one block visit on the device; only the branch output reaches the host.

        `inputs` holds the query, key and value controller inputs, one row matrix each.
        """
        return self.projection.project_attention_resident(
            self._attention_plan(session, visit, inputs, messages, norm_names))

    def _attention_plan(self, session, visit, inputs, messages, norm_names, *, sources=None, device=None, shared=None):
        """Bind one block visit's attention half to matrices and device pointers.

        Without `sources` the plan carries host rows and `project_attention_resident` owns the arena.
        A caller that owns an arena passes device `sources` and a `device` cursor instead, and keeps
        the branch output resident. ``shared`` are the sessions of the rows, if each has one of its own.
        """
        c, w, tensors = self.config, self.weights, self.weights.names
        layer = f"layers.{visit.weight_layer}"
        attn, prefix = layer + ".attn.", layer + ".controllers."
        norm_tensors = ()
        projection = self.projection
        nh, nkv, dim = self.head_shape(visit)
        conv, slot, pos = session.convolution, visit.state_slot, session.position
        undo = session._undo
        dynamic, rows, ksize = not visit.is_local, len(inputs[0]), c["sconv_kernel_size"]
        rel_width = tensors[attn + "wr_du.weight"].shape[0] // nh

        def coefficient(name, host, layout=""):
            return projection.resident_vector(tensors[attn + name].name + layout, host)

        def kv_taps(name):
            return w.dense(attn + f"{name}_sconv.weight")[:, 0, ::-1]

        def static_taps(name):
            return w.dense(attn + f"{name}_sconv.static_w").T.reshape(nkv * dim, ksize)

        def names(*suffixes):
            return tuple(tensors[attn + suffix].name for suffix in suffixes)

        query = names("wq_du.weight", "wr_du.weight", "attn_sink_proj.weight", "gate_attn.weight")
        query_none = (None,) * len(query)
        # Controllers always yield three distinct rows; without them the inputs may be shared.
        if sources is not None:
            group = (0, 1, 2) if len(sources) == 3 else (0, 0, 0)
        else:
            group = (0, 1, 2) if messages is not None or any(x is not inputs[0] for x in inputs) else (0, 0, 0)
        distinct = messages is not None if sources is None else len(sources) == 3
        convolve = None
        if dynamic:
            key, value = names("wk_dv.weight", "k_sconv.weight_proj"), names("wv_dv.weight", "v_sconv.weight_proj")
            groups = ((group[0], query, query_none), (group[1], key, (None, None)), (group[2], value, (None, None)))

            def convolve(projected):
                conv.apply_dynamic(slot, "k", static_taps("k"), nkv, (projected[4], (rows, nkv * dim)),
                                   (projected[5], (rows, nkv * ksize)), position=pos, undo=undo)
                conv.apply_dynamic(slot, "v", static_taps("v"), nkv, (projected[6], (rows, nkv * dim)),
                                   (projected[7], (rows, nkv * ksize)), position=pos, undo=undo)

            value_index = 6
        elif not distinct:
            # Without loop controllers one normalized input feeds every attention projection.
            groups = ((0, query + names("wk_dv.weight", "wv_dv.weight"), query_none + (
                partial(conv.apply_static, slot, "k", kv_taps("k"), position=pos, undo=undo),
                partial(conv.apply_static, slot, "v", kv_taps("v"), position=pos, undo=undo))),)
            value_index = 5
        else:
            groups = ((group[0], query, query_none), (group[1], names("wk_dv.weight"),
                                                       (partial(conv.apply_static, slot, "k", kv_taps("k"),
                                                                position=pos, undo=undo),)),
                      (group[2], names("wv_dv.weight"),
                       (partial(conv.apply_static, slot, "v", kv_taps("v"), position=pos, undo=undo),)))
            value_index = 5
        if sources is not None:
            # The caller already normalized or blended its rows and keeps them resident.
            controllers, norm_weights = None, ()
        elif messages is None:
            # Without loop controllers each input is normalized on the host before its projection group.
            alike = all(x is inputs[0] for x in inputs)
            sources = tuple(_rms(x, c["rms_norm_eps"]) * w.dense(layer + "." + name + ".weight")
                            for x, name in zip(inputs[:1] if alike else inputs, norm_names))
            controllers, norm_weights = None, ()
        else:
            sources = inputs
            controllers = tuple(((tensors[prefix + name + ".down_weight"].name,
                                  tensors[prefix + name + ".forget_weight"].name,
                                  tensors[prefix + name + ".gain_weight"].name), x, messages[:, i])
                                for i, (name, x) in enumerate(zip(("attn", "k", "v"), inputs, strict=True)))
            norm_weights = tuple(w.dense(layer + "." + name + ".weight") for name in norm_names)
            norm_tensors = tuple(tensors[layer + "." + name + ".weight"].name for name in norm_names)
        table = coefficient("rel_logits_proj.proj", w.dense(attn + "rel_logits_proj.proj").T, ":lag")

        def attend_to(session, rows, undo=None):
            def attend(q, k, v, rel, sink, gate, out, *, prepare_kv=None):
                session.attention.step_block_resident(slot, session.position, q, k, v, rel, sink, gate, out, table,
                                                      rel_width, rows, undo=undo, prepare_kv=prepare_kv)
            return attend

        decode_inputs = own_rows = None
        if device is not None and (shared or (rows == 1 and self._uses_decode_kv(session))):
            taps = static_taps if dynamic else kv_taps
            owners = [owner.convolution.decode_kv_inputs(slot, taps('k'), taps('v'), dynamic=dynamic)
                      for owner in shared or (session,)]
            decode_inputs = owners[0]
            if shared:
                own_rows = [SimpleNamespace(position=owner.position, decode_inputs=found, convolve=convolve,
                                            attend=attend_to(owner, 1)) for owner, found in zip(shared, owners, strict=True)]

        post_taps = w.dense(layer + '.attn_sconv.weight')[:, 0, ::-1]
        post_inputs = (partial(conv.static_inputs, slot, 'attn_sconv', post_taps)
                       if rows == 1 and device is not None and undo is None and ksize <= 16 else None)

        def convolve_output(ptr, shape):
            if not shared:
                return conv.apply_static(slot, "attn_sconv", post_taps, ptr, shape, position=pos, undo=undo)
            for i, owner in enumerate(shared):
                owner.convolution.apply_static(slot, "attn_sconv", post_taps, ptr + i * shape[1] * 4, shape[1:])

        return SimpleNamespace(
            rows=rows, hidden=inputs[0].shape[1], position=pos, eps=c["rms_norm_eps"], sources=sources,
            controllers=controllers, norm_weights=norm_weights, norm_names=norm_tensors, groups=groups,
            convolve=convolve, attend=attend_to(session, rows, undo), decode_inputs=decode_inputs, shared=own_rows,
            prepare=SimpleNamespace(
                nh=nh, nkv=nkv, dim=dim, rel_width=rel_width, eps=c["rms_norm_eps"],
                clip=coefficient("q_l2_clip.scale", w.dense(attn + "q_l2_clip.scale")),
                threshold=c["qk_l2_clip_threshold"],
                rel_scale=coefficient("rel_l2_clip.scale", w.dense(attn + "rel_l2_clip.scale")),
                rel_threshold=c["rel_l2_clip_threshold"],
                logscale=None if visit.is_local else (c["log_scaling_alpha"], c["log_scaling_n_floor"]),
                query=0, relative=1, sink=2, gate=3, key=4, value=value_index),
            post_inputs=post_inputs,
            output=(*names("wo_ud.weight"), convolve_output),
            device=device)

    def _resident_controllers(self, controllers, *, norm_weights, eps):
        # Blend and normalize loop controllers on the device; strict and unnamed profiles keep the host expression.
        tensors = self.weights.names
        return tuple(self.projection.project_controllers_normed(
            (((tensors[stem + "down_weight"].name, tensors[stem + "forget_weight"].name,
               tensors[stem + "gain_weight"].name), x, message) for stem, x, message in controllers),
            norm_weights=norm_weights, eps=eps))

    def _resident_block(self, session, h, *, limit=None):
        """Advance one prefill block with the hidden rows and residual stack resident.

        Every read, normalization, residual add, the attention half and the expert chain run inside
        one arena. Only the router logits per visit and the final rows cross the host.
        """
        if limit is None and h.shape[0] == 1 and getattr(self, "decode_graph", False):
            handled = self._graph_step(session, h)
            if handled is not None:
                return handled
        return self._resident_body(session, h, limit=limit, recording=None)

    def _uses_decode_kv(self, session):
        # Only fused KV preparation reads the live position for query and relative scaling.
        return (self.config['sconv_kernel_size'] <= 16 and session._undo is None
                and self.projection._prepare_decode_kv is not None and session.attention.decode_table is not None)

    def _drop_graph_state(self):
        """Release all remaining session graphs before closing shared storage."""
        while self._graphs:
            _, state = self._graphs.popitem()
            self._discard_capture(state, state['session'])

    def _graph_step(self, session, h, *, boundaries=(), captured=None, resident_taps=None, greedy=False):
        # Graphs retain their session's KV pointers and counter. A neighbor's prefill
        # can replace shared projection scratch, invalidating previously captured addresses.
        attention = getattr(session, 'attention', None)
        can_record = bool(getattr(attention, 'geometry', None)) and (
            session.position + 1 <= self.config['log_scaling_n_floor'] or self._uses_decode_kv(session))
        state = self._graphs.get(id(session))
        if state is not None:
            if (can_record and state.get('boundaries', ()) == boundaries
                    and state['next_position'] == session.position
                    and state['scratch_generation'] == self.projection.scratch_generation):
                if resident_taps is not None:
                    resident_taps.append(state['base'] + state['offsets']['taps'])
                    captured = None
                result = self._replay_graph(session, h, state, captured=captured, greedy=greedy)
                state['next_position'] += 1
                return result
            self.release_session(session)
        if not can_record or getattr(self, "_graph_disabled", False):
            return None
        return self._capture_graph(session, h, boundaries=boundaries, captured=captured)

    def release_session(self, session):
        """Let go of a decode graph recorded against a session that is closing.

        The graph holds a registered host page. Left to the collector, that page is unmapped
        while the runtime still lists it as pinned, and a later allocation on the same addresses
        is read through the stale mapping.
        """
        state = self._graphs.pop(id(session), None)
        if state is not None:
            self._discard_capture(state, session)

    def _capture_graph(self, session, h, *, boundaries=(), captured=None):
        """Record the whole decode step; the current step itself runs eagerly.

        The recording pass executes nothing, so every lazily uploaded weight must
        already be resident. The eager pass below does that (and produces this
        step's result); the recorded graph serves subsequent steps.
        """
        eager = self._resident_body(session, h, limit=None, recording=None, boundaries=boundaries, captured=captured)
        state = None
        try:
            started = time.perf_counter()
            state = self._record_graph(session, h, boundaries)
            self._graph_capture_seconds += time.perf_counter() - started
            self._graph_captures += 1
        except Exception as exc:
            print(f"inkling2: decode graph capture failed ({exc!r}); continuing eager", flush=True)
            import traceback
            traceback.print_exc()
            self._graph_disabled = True
            self._discard_capture(state, session)
            return eager
        state.update(next_position=session.position + 1, scratch_generation=self.projection.scratch_generation)
        self._graphs[id(session)] = state
        return eager

    def _discard_capture(self, state, session):
        attention = getattr(session, "attention", None)
        if attention is not None:
            attention.capture_headers = None
        if not state:
            return
        rt = state.get("runtime")
        submission = state.pop("submission", None)
        if submission is not None:
            try:
                submission.close()
            except Exception:
                pass
        graph = state.pop("graph_object", None)
        if graph and rt is not None:
            try:
                rt.graph_destroy(graph)
            except Exception:
                pass
        # A graph instantiated in place of a submission transport owns its executable.
        executable = state.pop("graph", None)
        if executable and rt is not None:
            try:
                rt.graph_exec_destroy(executable)
            except Exception:
                pass
        for key in ("stream", "counter", "headers", "caps"):
            resource = state.pop(key, None)
            if resource is None or rt is None:
                continue
            try:
                if key == "stream":
                    rt.stream_destroy(resource)
                else:
                    free(resource, runtime=rt)
            except Exception:
                pass
        pin = state.pop("pin", None)
        pin_ptr = state.pop("pin_ptr", None)
        if pin is not None:
            if pin_ptr is not None and rt is not None:
                try:
                    rt.host_unregister(pin_ptr)
                except Exception:
                    pass
            try:
                pin.close()
            except Exception:
                pass

    def _record_graph(self, session, h, boundaries):
        import ctypes as _ctypes
        import mmap

        rt = self.projection._runtime
        attention = getattr(session, "attention", None)
        if attention is None:
            raise RuntimeError("decode graph requires session attention state")
        state = {"session": session, "runtime": rt, "boundaries": boundaries}
        visits = self.plan.visits
        slots = 1 + max(v.state_slot for v in visits)
        geometry = attention.geometry
        counter = malloc(4, runtime=rt)
        headers = malloc(2 * 4 * slots, runtime=rt)
        caps = malloc(4 * slots, runtime=rt)
        state.update(counter=counter, headers=headers, caps=caps)
        caps_host = np.zeros(slots, np.int32)
        for slot in range(slots):
            caps_host[slot] = geometry[slot][0]
        rt.memcpy(caps.ptr, caps_host.ctypes.data, caps_host.nbytes, HipMemcpyKind.HOST_TO_DEVICE)
        # This step already ran eagerly; the first replay serves the next position.
        start = np.array([session.position + 1], dtype=np.int32)
        rt.memcpy(counter.ptr, start.ctypes.data, start.nbytes, HipMemcpyKind.HOST_TO_DEVICE)
        page = mmap.PAGESIZE
        pin_nbytes = (h.nbytes + page - 1) // page * page
        pin = mmap.mmap(-1, pin_nbytes)
        pin_ptr = _ctypes.addressof(_ctypes.c_char.from_buffer(pin))
        _ctypes.memmove(pin_ptr, h.ctypes.data, h.nbytes)
        try:
            rt.host_register(pin_ptr, pin_nbytes)
        except BaseException:
            pin.close()
            raise
        state["pin"] = pin
        state["pin_ptr"] = pin_ptr
        state["stream"] = rt.stream_create(nonblocking=True)
        attention.capture_headers = [headers.ptr + slot * 8 for slot in range(slots)]
        try:
            self._resident_body(session, h, limit=None, recording=state, boundaries=boundaries)
        except BaseException:
            set_capture_stream(None)
            try:
                rt.stream_end_capture(state["stream"])
            except Exception:
                pass
            self._discard_capture(state, session)
            raise
        finally:
            # Replay owns the recorded pointers. Eager blocks need fresh position headers.
            attention.capture_headers = None
        set_capture_stream(None)
        graph = rt.stream_end_capture(state["stream"])
        if not graph:
            self._discard_capture(state, session)
            raise RuntimeError("decode graph capture returned no graph")
        self._graph_submission(state, graph)
        return state

    def _graph_submission(self, state, graph):
        """Instantiate the recorded graph through the selected submission transport.

        `HIPENGINE_SUBMISSION_TRANSPORT` selects it: the HIP graph by default, or the in-tree
        `aql` and `pm4` transports on gfx1100.
        """
        state["submission"] = create_graph_submission(
            backend=self.projection.backend, gfx_arch=self.projection.target_arch,
            runtime=state["runtime"], graph=graph, stream=state["stream"])
        state["graph_object"] = graph
        return state["submission"]

    def _replay_graph(self, session, h, state, *, captured=None, greedy=False):
        import ctypes as _ctypes

        rt = state["runtime"]
        _ctypes.memmove(state["pin_ptr"], h.ctypes.data, h.nbytes)
        state["submission"].launch(state["stream"])
        rt.stream_synchronize(state["stream"])
        self._graph_replays += 1
        attention = session.attention
        for visit in list(attention.positions):
            attention.positions[visit] = session.position + 1

        def at(name):
            return state["base"] + state["offsets"][name]

        hidden = h.shape[1]
        if (greedy and state['count'] < min(8, session._residual_capacity)
                and np.float32(self.config['rms_norm_eps']) == np.float32(1e-6)):
            update = self.projection.optional_residual_kernel('update_norm')
            if update is not None:
                # The last partial row uses epsilon 1e-6 in the host output read.
                # Borrow the graph's spare stack row and dead normalization buffer.
                if not hasattr(self, '_output_vectors'):
                    w = self.weights
                    self._output_vectors = (
                        self.projection.resident_vector('attn_res.output_query', w.dense('attn_res.output_query')),
                        self.projection.resident_vector(w.names['norm.weight'].name, w.dense('norm.weight')))
                query, norm = self._output_vectors
                count = state['count']
                update(at('h'), None, None, at('stack'), at('stack') + count * h.nbytes, query,
                       0, 1, count, 1, hidden, 1e-6, norm_out=at('normalized'), norm_weights=[norm])
                return self.projection.greedy_head_device(at('normalized'), hidden, self.config['final_logit_softcapping'])
        if captured is not None:
            visits = [i for i in state['boundaries'] if i < len(self.plan.visits)]
            if visits:
                taps = np.empty((len(visits), hidden), np.float32)
                self.projection.download(at('taps'), taps)
                captured.update(zip(visits, taps))
        result = np.empty((1, hidden), np.float32)
        self.projection.download(at("h"), result)
        count = state["count"]
        blocks = np.empty((count, 1, hidden), np.float32)
        self.projection.download(at("stack"), blocks)
        return result, [np.ascontiguousarray(block) for block in blocks]

    def _query_bank(self):
        """Device copy of every visit's residual-read queries, and the row count each one has.

        These are model weights, so they live in the projection's residency for its lifetime. They
        used to be uploaded into the step arena, which is shared scratch: the next request's prompt
        blocks wrote over it, and every request after the first read clobbered queries. Rows 0-3 of
        a slot hold attention read queries, 4-7 loop-message queries and row 8 the mlp read query.
        """
        if self._query_bank_ptr is not None:
            return self._query_bank_ptr
        hidden = self.config["hidden_size"]
        slots = 1 + max(v.state_slot for v in self.plan.visits)

        def query(layer, stem):
            return np.ascontiguousarray(self.weights.dense(f"attn_res.{stem}.{layer}"), dtype=np.float32)

        bank = np.zeros((slots, 16, hidden), np.float32)
        rows = {}

        def put(slot, part, row, array):
            array = np.ascontiguousarray(array, dtype=np.float32).reshape(-1, hidden)
            if array.shape[0] > 4:
                raise RuntimeError(f"residual-read query block of {array.shape[0]} rows exceeds its slot")
            bank[slot, row:row + array.shape[0]] = array
            rows[(slot, part)] = array.shape[0]

        for visit in self.plan.visits:
            layer = visit.weight_layer
            if layer:
                put(visit.state_slot, "attn", 0, query(layer - 1, "attn_queries"))
            if visit.message_pass is not None:
                put(visit.state_slot, "msg", 4, self.loop_queries(visit))
            put(visit.state_slot, "mlp", 8, query(layer, "mlp_queries"))
        self._query_bank_ptr = self.projection.resident_vector("attn_res.residual_read_queries", bank)
        self._query_rows = rows
        return self._query_bank_ptr

    def _resident_body(self, session, h, *, limit, recording, boundaries=(), captured=None, shared=None):
        """Run the visits on the rows ``h`` of ``session``, or of the sessions ``shared``, one row each."""
        c, w, tensors = self.config, self.weights, self.weights.names
        projection, eps = self.projection, c["rms_norm_eps"]
        rows, hidden = h.shape
        item = np.dtype(np.float32).itemsize
        row = rows * hidden * item
        stride = c["n_layers_per_attn_res_block"]
        loop_start = c["loop_config"]["core_start"]
        capacity = session._residual_capacity
        visits = self.plan.visits if limit is None else self.plan.visits[:limit]
        row_rms = projection.residual_kernel("row_rms")
        row_norm_mul = projection.residual_kernel("row_norm_mul")
        row_add = projection.residual_kernel("row_add")
        residual_read = projection.residual_kernel("residual_read")
        # One launch for add, the stack row and the read when the backend has it; else the three kernels.
        residual_update = projection.optional_residual_kernel("update")
        # One launch for the input norms when the backend has it.
        norm_group = projection.optional_residual_kernel("norm_group")
        update_norm = projection.optional_residual_kernel("update_norm") if rows == 1 else None
        blank = np.empty((rows, hidden), np.float32)

        def norm_names(visit):
            return (("attn_norm",) * 3 if visit.is_local
                    else ("q_input_norm", "k_input_norm", "v_input_norm"))

        def weight(layer, name):
            return projection.resident_vector(tensors[f"layers.{layer}.{name}.weight"].name,
                                              w.dense(f"layers.{layer}.{name}.weight"))

        # One probe per distinct visit shape sizes the arena the attention half needs.
        attention_bytes, seen = 0, set()
        for visit in visits:
            shape = (visit.is_local, visit.message_pass is not None)
            if shape in seen:
                continue
            seen.add(shape)
            names = norm_names(visit)
            if visit.message_pass is not None:
                probe = self._attention_plan(session, visit, (blank,) * 3, np.empty((rows, 4, hidden), np.float32),
                                             names)
            else:
                probe = self._attention_plan(session, visit, (blank,) * (1 if visit.is_local else 3), None, names,
                                             sources=(0,) * (1 if visit.is_local else 3))
            attention_bytes = max(attention_bytes, sum(projection.attention_resident_extent(probe)))
        queries = self._query_bank()
        query_stride = 16 * hidden * item
        regions = (("h", row), ("branch", row), ("m", row), ("normalized", 3 * row),
                   ("read", 4 * row), ("messages", 4 * row),
                   ("stack", capacity * row), ("previous", capacity * row), ("snapshot", capacity * row),
                   ("saved_h", row), ("previous_h", row), ("attention", attention_bytes))
        if recording is not None and boundaries:
            regions += (('taps', row * len(boundaries)),)
        offsets, extent = {}, 0
        for name, nbytes in regions:
            extent = (extent + 255) // 256 * 256
            offsets[name] = extent
            extent += nbytes
        with projection.resident(extent) as base:
            def at(name):
                return base + offsets[name]

            def qslot(visit, row):
                return queries + visit.state_slot * query_stride + row * hidden * item

            if recording is not None:
                rt = recording["runtime"]
                stream = recording["stream"]
                rt.stream_begin_capture(stream, 2)  # relaxed capture
                set_capture_stream(stream)
                rt.memcpy_async(at("h"), recording["pin_ptr"], h.nbytes, HipMemcpyKind.HOST_TO_DEVICE, stream)
                launch_resident_tick(recording["headers"].ptr, recording["caps"].ptr, recording["counter"].ptr,
                                     1 + max(v.state_slot for v in visits), stream=stream)
            else:
                projection.upload(at("h"), h)
            count, working, saved, previous = 0, "stack", None, None
            for boundary, visit in enumerate(visits):
                layer = visit.weight_layer
                if layer == loop_start:
                    if saved is None:
                        saved = count
                        projection.copy_device(at("snapshot"), at(working), count * row)
                        projection.copy_device(at("saved_h"), at("h"), row)
                    else:
                        # The abandoned pass keeps its stack; the entry block is restored for the next one.
                        previous = (working, saved + 1, count - saved - 1)
                        projection.copy_device(at("previous_h"), at("h"), row)
                        projection.copy_device(at("h"), at("saved_h"), row)
                        working = "previous" if working == "stack" else "stack"
                        projection.copy_device(at(working), at("snapshot"), saved * row)
                        count = saved
                # DSpark reads visit inputs after any prelude restore, not visit outputs.
                if boundary in boundaries:
                    if recording is not None:
                        projection.copy_device(at('taps') + boundaries.index(boundary) * row, at('h'), row)
                    else:
                        captured[boundary] = np.empty(hidden if rows == 1 else (rows, hidden), np.float32)
                        projection.download(at('h'), captured[boundary])
                stack, names = at(working), norm_names(visit)
                norms = 1 if all(name == names[0] for name in names) else 3
                fused_input = False
                if layer:
                    qrows = self._query_rows[(visit.state_slot, "attn")]
                    if (update_norm is not None and norm_group is not None and visit.message_pass is None
                            and count < 8 and qrows == norms):
                        update_norm(at("h"), None, None, stack, stack + count * row, qslot(visit, 0),
                                    0, rows, count, qrows, hidden, eps, norm_out=at("normalized"),
                                    norm_weights=[weight(layer, names[i]) for i in range(norms)])
                        fused_input = True
                    elif residual_update is not None:
                        residual_update(at("h"), None, None, stack, stack + count * row, qslot(visit, 0),
                                        at("read"), rows, count, qrows, hidden, eps)
                    else:
                        row_rms(at("h"), stack + count * row, rows, hidden, eps)
                        residual_read(qslot(visit, 0), stack, at("read"), rows, count + 1, qrows, hidden)
                    inputs = [at("read") + i * row for i in range(qrows)]
                else:
                    inputs = [at("h")]
                if visit.message_pass is not None:
                    region, start, blocks = previous
                    qrows = self._query_rows[(visit.state_slot, "msg")]
                    if residual_update is not None:
                        residual_update(at("previous_h"), None, None, at(region) + start * row,
                                        at(region) + (start + blocks) * row, qslot(visit, 4), at("messages"),
                                        rows, blocks, qrows, hidden, eps)
                    else:
                        row_rms(at("previous_h"), at(region) + (start + blocks) * row, rows, hidden, eps)
                        residual_read(qslot(visit, 4), at(region) + start * row, at("messages"), rows, blocks + 1,
                                      qrows, hidden)
                    cursor = at("attention")
                    messages = [at("messages") + i * row for i in range(3)]
                    if projection.controller_rows_in_place:
                        # The controller kernels read the input and message rows where they are.
                        device = SimpleNamespace(cursor=cursor, result=at("branch"),
                                                 inputs=[inputs[min(i, len(inputs) - 1)] for i in range(3)],
                                                 messages=messages, norm_weights=[
                                                     projection.resident_vector(tensors[f"layers.{layer}.{name}.weight"].name,
                                                                                w.dense(f"layers.{layer}.{name}.weight"))
                                                     for name in names])
                    else:
                        for i in range(3):
                            projection.copy_device(cursor + i * row,
                                                   inputs[0] if len(inputs) == 1 else inputs[i], row)
                            projection.copy_device(cursor + 3 * row + i * row, messages[i], row)
                        device = SimpleNamespace(cursor=cursor, result=at("branch"))
                    plan = self._attention_plan(session, visit, (blank,) * 3, np.empty((rows, 4, hidden), np.float32),
                                                names, device=device, shared=shared)
                else:
                    sources = []
                    if norm_group is not None:
                        # A local visit normalizes one input for all three projections; a global visit three.
                        if not fused_input:
                            norm_group(inputs[:norms], [weight(layer, names[i]) for i in range(norms)],
                                       at("normalized"), rows, hidden, eps, norms)
                        sources = [at("normalized") + (i * row if norms == 3 else 0) for i in range(3)]
                    else:
                        for i, source in enumerate(inputs):
                            row_norm_mul(source, weight(layer, names[i]), at("normalized") + i * row, rows,
                                         hidden, eps)
                            sources.append(at("normalized") + i * row)
                    plan = self._attention_plan(session, visit, (blank,) * len(inputs), None, names,
                                                sources=sources, shared=shared,
                                                device=SimpleNamespace(cursor=at("attention"), result=at("branch"),
                                                                       sources=sources))
                projection.project_attention_resident(plan)
                if layer % stride == 0:
                    if not layer:
                        # The entry visit reads nothing, so its stack row is written here instead.
                        row_rms(at("h"), stack, rows, hidden, eps)
                    count += 1
                    a, added = at("branch"), None
                else:
                    a, added = at("h"), at("branch")
                fused_mlp = update_norm is not None and visit.message_pass is None and count < 8
                if fused_mlp:
                    update_norm(a, added, at("h") if added else None, stack, stack + count * row,
                                qslot(visit, 8), 0, rows, count, 1, hidden, eps, norm_out=at("normalized"),
                                norm_weights=[weight(layer, "mlp_norm")])
                elif residual_update is not None:
                    residual_update(a, added, at("h") if added else None, stack, stack + count * row,
                                    qslot(visit, 8), at("read"), rows, count, 1, hidden, eps)
                else:
                    if added:
                        row_add(at("h"), at("branch"), at("h"), rows, hidden)
                    row_rms(a, stack + count * row, rows, hidden, eps)
                    residual_read(qslot(visit, 8), stack, at("read"), rows, count + 1, 1, hidden)
                if visit.message_pass is None:
                    if not fused_mlp:
                        row_norm_mul(at("read"), weight(layer, "mlp_norm"), at("normalized"), rows, hidden, eps)
                    normalized = at("normalized")
                else:
                    chain = tuple(tensors[f"layers.{layer}.controllers.mlp.{op}_weight"].name
                                  for op in ("down", "forget", "gain"))
                    normalized = projection.blend_controllers_resident(
                        at("attention"), (chain,), ((tensors[f"layers.{layer}.mlp_norm.weight"].name,
                                                     w.dense(f"layers.{layer}.mlp_norm.weight")),), eps,
                        [at("read")], [at("messages") + 3 * row], rows=rows, width=hidden)
                taps = w.dense(f"layers.{layer}.mlp_sconv.weight")[:, 0, ::-1]
                # One row: the output convolution takes the step's residual add in its launch and
                # writes h itself; the input at `ptr` is left as it was.
                convolution = session.convolution
                conv_residual = ((rows == 1 or shared) and getattr(convolution, "launch_residual", None) is not None)
                if conv_residual:
                    def transform(ptr, shape, slot=visit.state_slot, taps=taps, residual=a, out=at("h")):
                        for i, owner in enumerate(shared or (session,)):
                            step = i * shape[-1] * item
                            owner.convolution.apply_static_residual(
                                slot, "mlp_sconv", taps, ptr + step, shape[-1:], residual=residual + step, out=out + step,
                                position=owner.position, undo=owner._undo)
                else:
                    transform = partial(convolution.apply_static, visit.state_slot, "mlp_sconv", taps,
                                        position=session.position, undo=session._undo)
                # Short blocks build their expert tiles without a host exchange.
                if (1 <= rows <= 8 and getattr(projection, "device_routes_supported", lambda v: False)(visit)):
                    logits_ptr, _ = projection.project_router_logits_ptr(
                        tensors[f"layers.{layer}.mlp.gate.weight"].name, rows, normalized)
                    route = projection.device_routes(visit, logits_ptr, rows)
                    projection.project_experts_device_routes(
                        visit, hidden_ptr=normalized, out_ptr=at("m"), route=route,
                        transform_output=transform)
                elif getattr(projection, "block_device_routes_supported", lambda v, r: False)(visit, rows):
                    # A prompt block on the grouped projection: its routes and schedule are built on
                    # the device from the resident rows.
                    projection.project_experts_block_device_routes(
                        visit, rows=rows, router=tensors[f"layers.{layer}.mlp.gate.weight"].name,
                        hidden_ptr=normalized, out_ptr=at("m"), transform_output=transform)
                else:
                    # No device-route kernel for this bank: stage the normalized rows on the host,
                    # take the ordinary routed path, and upload the branch output back into the arena.
                    normed = np.empty((rows, hidden), np.float32)
                    projection.download(normalized, normed)
                    routed = self.feed_forward(visit, normed[0] if rows == 1 else normed,
                                               transform_output=transform)
                    projection.upload(at("m"), np.ascontiguousarray(routed, dtype=np.float32))
                if not conv_residual:
                    row_add(a, at("m"), at("h"), rows, hidden)
            if recording is not None:
                recording["count"] = count
                recording["base"] = base
                recording["offsets"] = dict(offsets)
                return None
            result = np.empty((rows, hidden), np.float32)
            projection.download(at("h"), result)
            blocks = np.empty((count, rows, hidden), np.float32)
            projection.download(stack, blocks)
        return result, [np.ascontiguousarray(block) for block in blocks]

    def verify_with_taps(self, session, tokens, boundaries, captured):
        """Score provisional rows without recording a graph or committing rejected state."""
        if session._undo is None:
            raise RuntimeError('Resident verification requires a provisional session')
        if (not getattr(self, 'resident_decode', False) or not self.resident_block
                or session.convolution.launch_commit is None
                or not 2 <= len(tokens) <= 8 or any(len(tokens) > g[0] for g in session.attention.geometry)):
            return None
        h = np.ascontiguousarray(session._embed_block(tokens), dtype=np.float32)
        rows, blocks = self._resident_body(session, h, limit=None, recording=None,
                                           boundaries=boundaries, captured=captured)
        session.position += len(rows)
        hidden = session._output_hidden(rows, blocks)
        final = len(self.plan.visits)
        if final in boundaries:
            captured[final] = hidden
        return self.cap_logits(self.project_logits(hidden))

    def prefill_with_taps(self, session, tokens, boundaries, captured, *, logits):
        """Collect prompt features for DSpark while scoring only the final row."""
        if session._undo is not None:
            raise RuntimeError('Resident draft capture requires a committed session')
        h = np.ascontiguousarray(session._embed_block(tokens), dtype=np.float32)
        rows, blocks = self._resident_body(session, h, limit=None, recording=None,
                                           boundaries=boundaries, captured=captured)
        session.position += len(rows)
        captured[len(self.plan.visits)] = session._output_hidden(rows, blocks)
        if not logits:
            return None
        # Match ordinary prefill's single-row reduction, not the batched draft features.
        hidden = session._output_hidden(rows[-1], [block[-1] for block in blocks])
        return self.cap_logits(self.project_logits(hidden))

    def decode_with_taps(self, session, token, boundaries, captured, *, consume=None):
        """Advance a committed serial target row and collect the draft's features."""
        if session._undo is not None:
            raise RuntimeError('Resident draft capture requires a committed session')
        h = np.ascontiguousarray(session._embed_step(token, None)[None, :], dtype=np.float32)
        resident = [] if consume is not None and len(boundaries) > 1 else None
        result = None
        if getattr(self, 'decode_graph', False):
            result = self._graph_step(session, h, boundaries=tuple(sorted(boundaries)), captured=captured,
                                      resident_taps=resident)
        if result is None:
            result = self._resident_body(session, h, limit=None, recording=None, boundaries=boundaries, captured=captured)
        rows, blocks = result
        session.position += 1
        hidden = session._output_hidden(rows[0], [block[0] for block in blocks])
        if resident:
            # Borrow only until the next replay or graph release. Eager capture uses host taps.
            consume(resident[0], hidden)
        else:
            captured[len(self.plan.visits)] = hidden
        return self.cap_logits(self.project_logits(hidden))

    def _decode_hidden(self, session, token):
        h = session._embed_step(token, None)
        rows, blocks = self.resident_block(session, np.ascontiguousarray(h[None, :], dtype=np.float32))
        session.position += 1
        return session._output_hidden(rows[0], [block[0] for block in blocks])

    def decode_greedy(self, session, token):
        """Advance one committed resident row; return a token or capped host scores."""
        if (not getattr(self, 'resident_decode', False) or not self.resident_block
                or self.projection.optional_residual_kernel('greedy') is None or session._undo is not None):
            return session.step(token)
        if getattr(self, 'decode_graph', False):
            h = np.ascontiguousarray(session._embed_step(token, None)[None, :], dtype=np.float32)
            result = self._graph_step(session, h, greedy=True)
            if result is None:
                result = self._resident_body(session, h, limit=None, recording=None)
            session.position += 1
            if not isinstance(result, tuple):
                return result if isinstance(result, int) else self.cap_logits(result)
            rows, blocks = result
            hidden = session._output_hidden(rows[0], [block[0] for block in blocks])
        else:
            hidden = self._decode_hidden(session, token)
        result = self.projection.greedy_head(hidden, self.config['final_logit_softcapping'])
        return result if isinstance(result, int) else self.cap_logits(result)

    def greedy_scores(self, row=0):
        """The capped scores of a row that ``decode_rows`` has just found a token for."""
        if self._greedy_rows is not None:
            return self.cap_logits(self.projection.project_decode_head(self._greedy_rows[row:row + 1])[0])
        return self.cap_logits(self.projection.greedy_head_scores())

    def _can_share(self, sessions):
        """Whether one pass can take a row of each of these sessions."""
        return all(getattr(session, 'attention', None) is not None and session._undo is None
                   and self._uses_decode_kv(session) and session.convolution.launch_residual is not None
                   for session in sessions)

    def _shared_hidden(self, rows):
        """Advance up to ``SHARED_DECODE_ROWS`` sessions by one token each in one pass."""
        sessions = [session for session, _ in rows]
        h = np.ascontiguousarray([session._embed_step(token, None) for session, token in rows], dtype=np.float32)
        out, blocks = self._resident_body(sessions[0], h, limit=None, recording=None, shared=sessions)
        for session in sessions:
            session.position += 1
        return [session._output_hidden(out[i], [block[i] for block in blocks]) for i, session in enumerate(sessions)]

    def decode_rows(self, rows, *, greedy=False):
        """Advance independent sessions. Returns the scores of each, or with ``greedy`` its token where that is known."""
        self._greedy_rows = None
        if greedy and len(rows) == 1 and self.projection is not None:
            return (self.decode_greedy(*rows[0]),)
        if len(rows) <= 1 or self.projection is None:
            return tuple(session.step(token) for session, token in rows)
        if (self.decode_graph and self.resident_decode and self.resident_block
                and all(session._undo is None for session, _ in rows)):
            if not self.projection.supports_shared_head:
                return tuple(session.step(token) for session, token in rows)
            parts = [rows[at:at + SHARED_DECODE_ROWS] for at in range(0, len(rows), SHARED_DECODE_ROWS)]
            # Without a shared pass each replay finishes before the next borrows scratch.
            hidden = np.stack([row for part in parts for row in (
                self._shared_hidden(part) if len(part) > 1 and self._can_share([s for s, _ in part])
                else [self._decode_hidden(session, token) for session, token in part])])
            if greedy:
                found = [token for at in range(0, len(hidden), SHARED_DECODE_ROWS)
                         for token in self.projection.greedy_heads(hidden[at:at + SHARED_DECODE_ROWS])]
                if None not in found:
                    self._greedy_rows = hidden
                    return tuple(found)
            return tuple(self.cap_logits(row) for row in self.projection.project_decode_head(hidden))
        with ExitStack() as owned:
            cursors = [owned.enter_context(closing(session.stage_decode(token))) for session, token in rows]
            pending = [next(cursor) for cursor in cursors]
            for visit in self.plan.visits:
                while True:
                    kind = pending[0][1]
                    inputs = []
                    for actual, actual_kind, item in pending:
                        if actual != visit or actual_kind != kind:
                            raise RuntimeError("Inkling GGUF decode stages are out of step")
                        inputs.append(item)
                    if kind == "controllers":
                        outputs = self._project_decode_controllers(inputs)
                    elif kind == "attention_inputs":
                        outputs = self._project_decode_attention(inputs)
                    elif kind == "attention_output":
                        outputs = self._project_decode_attention_output(inputs)
                    elif kind == "experts":
                        outputs = self._feed_forward_decode_rows(visit, inputs)
                    else:
                        raise RuntimeError(f"Inkling GGUF unknown decode stage: {kind}")
                    pending = [cursor.send(out) for cursor, out in zip(cursors, outputs, strict=True)]
                    if kind == "experts":
                        break
            hidden = np.stack(pending)
        return tuple(self.cap_logits(row) for row in self.projection.project_decode_head(hidden))

    def _project_decode_controllers(self, inputs):
        if 2 <= len(inputs) <= 4 and self.projection.supports_shared_decode(
                self.weights.names[name].name for down, pair, _ in inputs[0] for name in (down, *pair)):
            # All cursors are on the same visit. Stack each controller independently.
            chains = [(group[0][0], group[0][1], np.stack([x for _, _, x in group]))
                      for group in zip(*inputs, strict=True)]
            controls = self.project_chains(chains)
            return [tuple((forget[i], gain[i]) for forget, gain in controls) for i in range(len(inputs))]
        outputs = iter(self.project_chains(chain for chains in inputs for chain in chains))
        return [tuple(next(outputs) for _ in chains) for chains in inputs]

    def _project_decode_attention(self, inputs):
        tensors = self.weights.names
        return self.projection.project_shared_attention_rows([
            (tuple((tuple(tensors[name].name for name in names), x) for names, x in groups), transforms)
            for groups, transforms in inputs])

    def _project_decode_attention_output(self, inputs):
        name, _, width, _ = inputs[0]
        if any(other != name or n != width for other, _, n, _ in inputs):
            raise ValueError("Inkling GGUF attention output projection geometry differs across rows")
        return self.projection.project_resident_attention_rows(self.weights.names[name].name, width,
                                                               [(ptr, consume) for _, ptr, _, consume in inputs])

    def head_shape(self, visit):
        layer = self.mapping.layers[visit.weight_layer]
        return layer.heads, layer.kv_heads, layer.head_dim

    def loop_queries(self, visit):
        return self.gguf.loop_queries(visit)

    def project(self, name, hidden, *, limit=None, transform_output=None):
        if self.projection is None:
            return super().project(name, hidden, limit=limit)
        return self.projection.project(self.weights.names[name].name, hidden, limit=limit,
                                       transform_output=transform_output, pinned=True)

    def _project_device(self, name, width, *, rows=None, transform_output=None):
        return self.projection.project_device(self.weights.names[name].name, width, rows=rows,
                                              transform_output=transform_output)

    def _project_many_transformed(self, names, hidden, transforms):
        tensors = self.weights.names
        return self.projection.project_many(tuple(tensors[name].name for name in names), hidden,
                                            pinned=True, transform_outputs=transforms)

    def _project_groups_transformed(self, groups, transforms):
        tensors = self.weights.names
        return self.projection.project_groups(((tuple(tensors[name].name for name in names), x) for names, x in groups),
                                              pinned=True, transform_groups=transforms)

    def project_many(self, names, hidden):
        return self.project_groups(((names, hidden),))[0]

    def project_groups(self, groups):
        return self.project_chains((None, names, x) for names, x in groups)

    def project_chains(self, chains):
        if self.projection is None:
            return super().project_chains(chains)
        tensors = self.weights.names
        return self.projection.project_chains(((None if first is None else tensors[first].name,
                                                tuple(tensors[name].name for name in names), x)
                                               for first, names, x in chains), pinned=True)

    def route(self, visit, hidden):
        logits = self.project(f"layers.{visit.weight_layer}.mlp.gate.weight", hidden)
        return self._select_routes(visit, logits)

    def _select_routes(self, visit, logits):
        layer = self.mapping.layers[visit.weight_layer]
        bias = layer.tensors.get("exp_probs_b.bias")
        return select_expert_routes(logits, None if bias is None else self.gguf.decode(bias),
                                    top_k=layer.top_k, route_scale=self.mapping.route_scale)

    def _feed_forward_decode_rows(self, visit, inputs):
        name = f"layers.{visit.weight_layer}.mlp.gate.weight"
        if 2 <= len(inputs) <= 4 and self.projection.supports_shared_decode((self.weights.names[name].name,)):
            hidden_rows = np.stack([hidden for hidden, _ in inputs])
            scores = ((row,) for row in self.project(name, hidden_rows))
        else:
            scores = self.project_groups((((name,), hidden) for hidden, _ in inputs))
        jobs = [(*self._select_routes(visit, logits), hidden, transform)
                for (hidden, transform), (logits,) in zip(inputs, scores, strict=True)]
        if self.projection.supports_device_activation:
            return self.projection.project_experts_mixed_rows(visit, jobs)
        return [self._feed_forward_routes(visit, hidden, ids, mix, transform_output=transform)
                for ids, mix, hidden, transform in jobs]

    def _cpu_selected(self, visit, projection, ids, inputs):
        return np.stack([self.gguf.project_expert(visit, projection, e, x)
                         for e, x in zip(ids, inputs, strict=True)])

    @property
    def ffn_device_output(self):
        return self.projection is not None and self.projection.supports_device_mix

    def feed_forward(self, visit, normalized, *, transform_output=None):
        projection = self.projection
        if (projection is not None and normalized.ndim == 1
                and getattr(projection, "device_routes_supported", lambda v: False)(visit)):
            return self._feed_forward_device_routes(visit, normalized, transform_output=transform_output)
        ids, mix = self.route(visit, normalized)
        return self._feed_forward_routes(visit, normalized, ids, mix, transform_output=transform_output)

    def _feed_forward_device_routes(self, visit, normalized, *, transform_output=None):
        projection = self.projection
        hidden = np.ascontiguousarray(normalized, dtype=np.float32)
        name = self.weights.names[f"layers.{visit.weight_layer}.mlp.gate.weight"].name
        inp = projection.upload_scratch("_device_route_hidden", hidden)
        logits_ptr, _ = projection.project_router_logits_ptr(name, 1, inp)
        route = projection.device_routes(visit, logits_ptr, 1)
        out_ptr = projection.project_experts_device_routes(
            visit, hidden_ptr=inp, route=route, transform_output=transform_output)
        result = np.empty(normalized.shape, dtype=np.float32)
        projection.download(out_ptr, result)
        return result

    def _feed_forward_routes(self, visit, normalized, ids, mix, *, transform_output):
        if self.projection is not None and self.projection.supports_device_activation:
            return self.projection.project_experts_mixed(visit, ids, mix, normalized, transform_output=transform_output)
        k = ids.shape[-1]
        project = (self._cpu_selected if self.projection is None else
                   partial(self.projection.project_selected, single_token=normalized.ndim == 1))
        run = partial(project, visit)
        inputs = np.atleast_2d(normalized)
        if self.projection is None:
            paired = run("gate_up", ids.ravel(), np.repeat(inputs, k, axis=0))
        else:
            paired = run("gate_up", ids.ravel(), inputs, routes_per_input=k)
        gate, up = np.split(paired, 2, axis=-1)
        activated = split_expert_activation(gate, up, self.mapping.gate_cap, self.mapping.up_cap)
        if self.ffn_device_output:
            return self.projection.project_down_mixed(visit, ids, mix, activated, transform_output=transform_output)
        down = run("down", ids.ravel(), activated).reshape(*ids.shape, normalized.shape[-1])
        result = np.zeros_like(normalized)
        for i in range(k):
            result += mix[..., i, None] * down[..., i, :]
        return result
