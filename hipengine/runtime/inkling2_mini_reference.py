"""Single-sequence FP32 reference for the original Inkling 2 Mini target.

Uses decoded expert weights; does not simulate quantized activations.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import partial
from math import sqrt

import numpy as np

from hipengine.kernels.cpu_reference.inkling2_mini import _sigmoid, routed_feed_forward
from hipengine.loading.inkling2_mini import Inkling2TextWeights
from hipengine.models.inkling2_mini import Inkling2Visit, Inkling2VisitPlan
from hipengine.runtime.inkling2_undo import Inkling2UndoJournal
from hipengine.speculative.transaction import provisional_prefix


def _rms(x, eps=1e-6):
    return x / np.sqrt((x * x).mean(axis=-1, keepdims=True) + eps)


def _softmax(x):
    p = np.exp(x - x.max(axis=-1, keepdims=True))
    return p / p.sum(axis=-1, keepdims=True)


def _blend_controller(x, message, forget, gain):
    if (x.ndim != 2 or not x.shape == message.shape == forget.shape == gain.shape
            or not x.dtype == message.dtype == forget.dtype == gain.dtype == np.float32):
        return (1 - np.tanh(forget)) * x + np.tanh(gain) * message
    # Reuse the two fresh tanh results without mutating the controller inputs.
    a, b = np.tanh(forget), np.tanh(gain)
    np.subtract(1, a, out=a)
    np.multiply(a, x, out=a)
    np.multiply(b, message, out=b)
    np.add(a, b, out=a)
    return a


def _mix_residual_rows(query, values):
    divisor = sqrt(values.shape[-1])
    if values.ndim == 2:
        return _softmax((query @ values.T) / divisor) @ values
    if query.ndim == 1:
        scores = values @ query / divisor
        return np.einsum("bp,bpd->bd", _softmax(scores), values)
    scores = query @ values.swapaxes(-1, -2) / divisor
    return _softmax(scores) @ values


def _read_blocks(query, normalized_blocks, partial):
    values = np.stack((*normalized_blocks, _rms(np.ascontiguousarray(partial))), axis=-2)
    return _mix_residual_rows(query, values)


class _ResidualRows:
    """Reuse immutable normalized rows within one depth traversal."""

    def __init__(self, hidden, capacity):
        self._matrix = np.empty((*hidden.shape[:-1], capacity, hidden.shape[-1]), dtype=hidden.dtype)
        self._sources = []

    def read(self, query, blocks, partial):
        matrix, sources = self._matrix, self._sources
        if partial.dtype != matrix.dtype:
            return _read_blocks(query, blocks, partial)
        for i, row in enumerate(blocks):
            if i >= len(sources) or sources[i] is not row:
                if row.dtype != matrix.dtype:
                    sources.clear()
                    return _read_blocks(query, blocks, partial)
                matrix[..., i, :] = row
        sources[:] = blocks
        matrix[..., len(blocks), :] = _rms(np.ascontiguousarray(partial))
        return _mix_residual_rows(query, matrix[..., :len(blocks) + 1, :])


def _clip(x, limit):
    return x * np.minimum(1, limit / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-6))


@dataclass(slots=True)
class _VisitState:
    keys: np.ndarray
    values: np.ndarray
    conv: dict[str, np.ndarray] = field(default_factory=dict)

    def convolve(self, name, x, taps, *, dynamic=False):
        n = taps.shape[-1]
        history = self.conv.setdefault(name, np.zeros(taps.shape, dtype=np.float32))
        # All taps are in current-to-oldest order at this call boundary.
        history[:, 1:] = history[:, :-1]
        history[:, 0] = x
        return (x + np.sum(history * taps, axis=-1)) / sqrt((2 if dynamic else 1) * n + 1)


class Inkling2TextReference:
    def __init__(self, config, weights: Inkling2TextWeights, *, plan=None):
        self.config = config["text_config"]
        self.weights = weights
        self.plan = Inkling2VisitPlan.from_config(config) if plan is None else plan
        self.project_expert = None
        self.project_experts_group = None
        self.feed_experts_group = None
        self.convolution_factory = None
        self.attention_factory = None
        self.project_device = None
        self.project_block_device = None
        self.project_many_transformed = None
        self.project_groups_transformed = None
        self.resident_controllers = None
        self.resident_attention = None

    def project(self, name, hidden, *, limit=None):
        weight = self.weights.dense(name) if limit is None else self.weights.dense(name, slice(limit))
        return hidden @ weight.T

    def project_logits(self, hidden):
        return self.project("unembed.weight", hidden, limit=self.config["unpadded_vocab_size"])

    def cap_logits(self, raw):
        cap = self.config["final_logit_softcapping"]
        return cap * np.tanh(raw / cap) if cap else raw

    def project_many(self, names, hidden):
        return tuple(self.project(name, hidden) for name in names)

    def project_groups(self, groups):
        return tuple(self.project_many(names, hidden) for names, hidden in groups)

    def project_chains(self, chains):
        return tuple(self.project_many(names, self.project(first, hidden)) for first, names, hidden in chains)

    def session(self, capacity: int) -> Inkling2TextSession:
        return Inkling2TextSession(self, capacity)

    def head_shape(self, visit: Inkling2Visit):
        prefix = "swa_" if visit.is_local else ""
        return tuple(self.config[prefix + k] for k in ("num_attention_heads", "num_key_value_heads", "head_dim"))

    def loop_queries(self, visit):
        i = 2 * (visit.weight_layer - self.config["loop_config"]["core_start"])
        q, mlp = self.weights.dense("middle_cycle_cross_pass_queries", slice(i, i + 2))
        k, v = self.weights.dense("middle_cycle_cross_pass_kv_queries", slice(i, i + 2))
        return np.stack((q, k, v, mlp))

    @property
    def ffn_device_output(self):
        return self.feed_experts_group is not None

    def feed_forward(self, visit, normalized, *, transform_output=None):
        c = self.config
        feed_group = self.feed_experts_group
        if transform_output is not None:
            feed_group = partial(feed_group, transform_output=transform_output)

        def feed(x):
            return routed_feed_forward(self.weights, visit.weight_layer, x, top_k=c["num_experts_per_tok"],
                                       route_scale=c["route_scale"], gate_cap=c["mlp_gate_softcap"],
                                       up_cap=c["mlp_up_softcap"], project=self.project_expert,
                                       project_dense=self.project, project_group=self.project_experts_group,
                                       feed_group=feed_group)

        if normalized.ndim == 1 or feed_group is not None:
            return feed(normalized)
        return np.stack([feed(row) for row in normalized])


class Inkling2TextSession:
    def __init__(self, model: Inkling2TextReference, capacity: int):
        if not 0 < capacity <= model.config.get("model_max_length", capacity):
            raise ValueError(f"invalid Inkling 2 session capacity: {capacity}")
        self.model = model
        self.capacity = capacity
        self.position = 0
        self._undo = None
        stride = model.config["n_layers_per_attn_res_block"]
        self._residual_capacity = 1 + sum(v.weight_layer % stride == 0 for v in model.plan.visits)
        self.attention = model.attention_factory(capacity) if model.attention_factory is not None else None
        try:
            self.states = tuple(self._new_state(v) for v in sorted(model.plan.visits, key=lambda v: v.state_slot))
            self.convolution = model.convolution_factory() if model.convolution_factory is not None else None
        except BaseException:
            if self.attention is not None:
                self.attention.close()
            raise

    def close(self):
        try:
            if self.convolution is not None:
                self.convolution.close()
        finally:
            try:
                # Anything the model recorded against this session (a decode graph) goes first,
                # while the session's attention state still exists.
                release = getattr(self.model, "release_session", None)
                if release is not None:
                    release(self)
            finally:
                if self.attention is not None:
                    self.attention.close()

    def _convolve(self, visit, name, x, taps, *, dynamic=False, offset=0):
        position = self.position + offset
        if self.convolution is not None:
            return self.convolution.step(visit.state_slot, name, x, taps, dynamic=dynamic,
                                         position=position, undo=self._undo)
        state = self.states[visit.state_slot]
        if self._undo is not None:
            history = state.conv.get(name)
            if history is None:
                self._undo.before(position, state.conv.pop, name, None)
            else:
                self._undo.host(position, history)
        return state.convolve(name, x, taps, dynamic=dynamic)

    def _new_state(self, visit):
        if self.attention is not None:
            return _VisitState(None, None)
        _, nkv, dim = self.model.head_shape(visit)
        cap = min(self.capacity, self.model.config["sliding_window_size"]) if visit.is_local else self.capacity
        return _VisitState(np.empty((cap, nkv, dim), np.float32), np.empty((cap, nkv, dim), np.float32))

    def step(self, token: int, *, embedding: np.ndarray | None = None, logits: bool = True,
             capture=None) -> np.ndarray | None:
        return self._forward(self._embed_step(token, embedding), 1, logits=logits, capture=capture)

    def stage_decode(self, token: int):
        """Yield per-visit controller and expert work, then the final normalized row."""
        if self._undo is not None:
            raise RuntimeError("Inkling 2 staged decode requires a committed session")
        h, blocks, read_blocks = yield from self._traverse(self._embed_step(token, None), None, stage_experts=True)
        self.position += 1
        yield self._output_hidden(h, blocks, read_blocks=read_blocks)

    def _embed_step(self, token, embedding):
        if self.position >= self.capacity:
            raise ValueError("Inkling 2 session capacity exceeded")
        if embedding is not None:
            return np.asarray(embedding, dtype=np.float32)
        c, w = self.model.config, self.model.weights
        if not 0 <= token < c["vocab_size"]:
            raise ValueError(f"Inkling 2 token out of range: {token}")
        return _rms(w.dense("embed.weight", token), c["rms_norm_eps"]) * w.dense("embed_norm.weight")

    def step_block(self, tokens, *, capture=None):
        """Append a nonempty token block and project every row for verification."""
        return self._step_block(tokens, logits=True, capture=capture, last_only=False)

    def prefill_block(self, tokens, *, logits=True, capture=None):
        """Commit a prompt block, projecting only the last row if requested."""
        return self._step_block(tokens, logits=logits, capture=capture, last_only=True)

    def _step_block(self, tokens, *, logits, capture, last_only):
        h = self._embed_block(tokens)
        return self._forward(h, len(h), logits=logits, capture=capture, last_only=last_only)

    def _embed_block(self, tokens):
        tokens = tuple(tokens)
        if not tokens or self.position + len(tokens) > self.capacity:
            raise ValueError("Inkling 2 block exceeds session capacity or is empty")
        c, w = self.model.config, self.model.weights
        if any(not 0 <= token < c["vocab_size"] for token in tokens):
            raise ValueError("Inkling 2 block contains an out-of-range token")
        return _rms(w.dense("embed.weight", list(tokens)), c["rms_norm_eps"]) * w.dense("embed_norm.weight")

    @contextmanager
    def provisional_block(self, tokens, *, capture=None, boundaries=(), captured=None):
        """Stage a block and commit only the prefix selected by the verifier."""
        if self._undo is not None:
            raise RuntimeError("Inkling 2 already has a provisional block")
        tokens = tuple(tokens)
        journal = Inkling2UndoJournal()

        def finish(first_rejected):
            try:
                journal.finish(first_rejected)
            finally:
                self._undo = None
                self.position = first_rejected

        with provisional_prefix(self.position, len(tokens), finish) as keep:
            self._undo = journal
            verify = getattr(self.model, 'verify_with_taps', None)
            if captured is not None:
                if capture is not None:
                    raise ValueError('Choose either a capture callback or selected boundaries')
                if verify is not None:
                    scores = verify(self, tokens, boundaries, captured)
                    if scores is not None:
                        yield scores, keep
                        return

                def capture(boundary, hidden):
                    if boundary in boundaries:
                        captured[boundary] = hidden
            yield self.step_block(tokens, capture=capture), keep

    def _traverse(self, h, capture, *, stage_experts=False):
        blocks = []
        read_blocks = _ResidualRows(h, self._residual_capacity).read
        loop_start = self.model.config["loop_config"]["core_start"]
        for boundary, visit in enumerate(self.model.plan.visits):
            layer = visit.weight_layer
            if layer == loop_start:
                if visit.restart_from_prelude:
                    # Drop the common entry block: messages read only residuals of the previous core pass.
                    previous, previous_partial = blocks[len(prelude_blocks) + 1:], h
                    h, blocks = prelude_hidden, prelude_blocks.copy()
                else:
                    prelude_hidden, prelude_blocks = h, blocks.copy()
            if capture is not None:
                capture(boundary, h)
            messages = None
            if visit.message_pass is not None:
                messages = read_blocks(self.model.loop_queries(visit), previous, previous_partial)
            a, normalized, transform, finish = yield from self._prepare_layer(
                visit, h, blocks, messages, stage_controllers=stage_experts, read_blocks=read_blocks)
            if stage_experts:
                m = yield visit, "experts", (normalized, transform)
            else:
                m = self.model.feed_forward(visit, normalized, transform_output=transform)
            h = a + (m if finish is None else finish(m))
        return h, blocks, read_blocks

    def _output_hidden(self, h, blocks, *, read_blocks=_read_blocks):
        c, w = self.model.config, self.model.weights
        return _rms(read_blocks(w.dense("attn_res.output_query"), blocks, h), c["rms_norm_eps"]) * w.dense("norm.weight")

    def _forward(self, h, width, *, logits, capture, last_only=False):
        committed = capture is None and self._undo is None
        resident_block = getattr(self.model, "resident_block", None) if committed else None
        # One token follows the decode route when the model routes it. A committed prompt block
        # that projects only its last row, or nothing, runs the traversal too: every visit stays on
        # the device except the expert rows, which the traversal stages per visit.
        resident = resident_block is not None and (
            (width == 1 and getattr(self.model, "resident_decode", False))
            or (width > 1 and last_only)
        )
        if resident:
            rows = h[None, :] if h.ndim == 1 else h
            h_rows, block_rows = resident_block(self, np.ascontiguousarray(rows, dtype=np.float32))
            self.position += width
            if not logits:
                return None
            if width == 1:
                hidden = self._output_hidden(h_rows[0], [block[0] for block in block_rows])
            else:
                hidden = self._output_hidden(h_rows[-1], [block[-1] for block in block_rows])
            return self.model.cap_logits(self.model.project_logits(hidden))
        try:
            next(self._traverse(h, capture))
        except StopIteration as done:
            h, blocks, read_blocks = done.value
        else:
            raise RuntimeError("Inkling 2 scalar traversal unexpectedly staged work")
        self.position += width
        if not logits and capture is None:
            return None
        if last_only:
            if capture is not None:
                capture(len(self.model.plan.visits), self._output_hidden(h, blocks))
            if not logits:
                return None
            # The first sampled score must use the same reduction with or without tap capture.
            h = self._output_hidden(h[-1], [block[-1] for block in blocks])
        else:
            h = self._output_hidden(h, blocks, read_blocks=read_blocks)
            if capture is not None:
                capture(len(self.model.plan.visits), h)
        if not logits:
            return None
        return self.model.cap_logits(self.model.project_logits(h))

    def _prepare_layer(self, visit, h, blocks, messages, *, stage_controllers, read_blocks):
        c, w = self.model.config, self.model.weights
        layer = visit.weight_layer
        prefix = f"layers.{layer}."
        eps = c["rms_norm_eps"]

        def get(name):
            return w.dense(prefix + name)

        def project(name, x):
            return self.model.project(prefix + name, x)

        def controller_input(x, message):
            return np.concatenate((_rms(x, eps), _rms(message, eps)), axis=-1)

        def merge_controllers(inputs, names, incoming, norm_names):
            resident = (None if stage_controllers or self._undo is not None
                        else getattr(self.model, "resident_controllers", None))
            if resident is not None and not all(x.ndim == 2 for x in inputs):
                resident = None
            if resident is not None:
                return resident(tuple((f"{prefix}controllers.{name}.", x, message)
                                      for name, x, message in zip(names, inputs, incoming, strict=True)),
                                norm_weights=tuple(get(name + ".weight") for name in norm_names), eps=eps)
            chains = []
            for x, name, message in zip(inputs, names, incoming, strict=True):
                ctl = f"{prefix}controllers.{name}."
                chains.append((ctl + "down_weight", (ctl + "forget_weight", ctl + "gain_weight"),
                               controller_input(x, message)))
            if stage_controllers:
                controls = yield visit, "controllers", tuple(chains)
            else:
                controls = self.model.project_chains(chains)
            return tuple(norm(_blend_controller(x, message, forget, gain), name)
                         for x, message, (forget, gain), name in zip(inputs, incoming, controls, norm_names,
                                                                    strict=True))

        def norm(x, name):
            return _rms(x, eps) * get(name + ".weight")

        def static_conv(name, x):
            taps = get(name + ".weight")[:, 0, ::-1]
            return self._conv_rows(visit, name, x, taps)

        def device_conv(name):
            taps = get(name + ".weight")[:, 0, ::-1]
            return partial(self.convolution.apply_static, visit.state_slot, name, taps,
                           position=self.position, undo=self._undo)

        a = read_blocks(w.dense(f"attn_res.attn_queries.{layer - 1}"), blocks, h) if layer else h
        inputs = (a, a, a) if a.ndim == h.ndim else np.moveaxis(a, -2, 0)
        norm_names = ("attn_norm",) * 3 if visit.is_local else ("q_input_norm", "k_input_norm", "v_input_norm")
        resident = getattr(self.model, "resident_attention", None)
        if (resident is not None and inputs[0].ndim == 2 and not stage_controllers and self._undo is None
                and self.attention is not None and getattr(self.attention, "block_table", None) is not None
                and self.convolution is not None):
            # Controllers through the output projection stay on the device; the host sees the branch rows.
            a = resident(self, visit, inputs, messages, norm_names)
        else:
            if messages is None:
                if visit.is_local:
                    q = k = v = norm(a, "attn_norm")
                else:
                    q, k, v = (norm(x, name) for x, name in zip(inputs, norm_names, strict=True))
            else:
                q, k, v = yield from merge_controllers(
                    inputs, ("attn", "k", "v"), tuple(messages[..., i, :] for i in range(3)), norm_names)

            attention_project = attention_output = None
            if self.attention is not None and self.convolution is not None:
                if stage_controllers and q.ndim == 1 and self.model.project_device is not None:
                    attention_output = prefix + "attn.wo_ud.weight", device_conv("attn_sconv")
                elif q.ndim == 1 and self.model.project_device is not None:
                    def attention_project(pos, q, k, v, bias, sink, gate):
                        gain = _sigmoid(gate)
                        with self.model.project_device(prefix + "attn.wo_ud.weight", gate.size,
                                                       transform_output=device_conv("attn_sconv")) as projection:
                            return self.attention.step(visit.state_slot, pos, q, k, v, bias, sink,
                                                       undo=self._undo, gain=gain, projection=projection)
                elif (q.ndim == 2 and self.model.project_block_device is not None
                      and self.attention.block is not None and self._undo is None):
                    def attention_project(pos, q, k, v, bias, sink, gate):
                        gate_kwargs = ({"gate_logits": gate} if self.attention.block_sigmoid is not None
                                       else {"gain": _sigmoid(gate)})
                        with self.model.project_block_device(prefix + "attn.wo_ud.weight", gate.shape[-1], rows=len(q),
                                                             transform_output=device_conv("attn_sconv")) as projection:
                            return self.attention.step_block(visit.state_slot, pos, q, k, v, bias, sink,
                                                           projection=projection, **gate_kwargs)

            a = yield from self._attention(visit, self.states[visit.state_slot], get, q, k, v,
                                           attention_project=attention_project, attention_output=attention_output,
                                           stage_projections=stage_controllers)
            if attention_project is None and attention_output is None:
                if self.convolution is None:
                    a = static_conv("attn_sconv", project("attn.wo_ud.weight", a))
                else:
                    a = self.model.project(prefix + "attn.wo_ud.weight", a, transform_output=device_conv("attn_sconv"))
        if layer % c["n_layers_per_attn_res_block"] == 0:
            blocks.append(_rms(np.ascontiguousarray(h)))
        else:
            a = h + a
        m = read_blocks(w.dense(f"attn_res.mlp_queries.{layer}"), blocks, a)
        if messages is not None:
            normalized, = yield from merge_controllers((m,), ("mlp",), (messages[..., 3, :],), ("mlp_norm",))
        else:
            normalized = norm(m, "mlp_norm")

        if self.model.ffn_device_output and self.convolution is not None:
            return a, normalized, device_conv("mlp_sconv"), None
        return a, normalized, None, partial(static_conv, "mlp_sconv")

    def _conv_rows(self, visit, name, x, taps, *, dynamic=False):
        if x.ndim == 1:
            return self._convolve(visit, name, x, taps, dynamic=dynamic)
        if not dynamic and self.convolution is not None and self._undo is None:
            return self.convolution.step_static_block(visit.state_slot, name, x, taps, position=self.position)
        return np.stack([self._convolve(visit, name, row, taps[i] if dynamic else taps, dynamic=dynamic, offset=i)
                         for i, row in enumerate(x)])

    def _attention(self, visit, s, get, qi, ki, vi, *, attention_project=None, attention_output=None,
                   stage_projections=False):
        c = self.model.config
        nh, nkv, dim = self.model.head_shape(visit)
        ksize = c["sconv_kernel_size"]
        pos = self.position
        batch = qi.ndim == 2
        leading = (len(qi),) if batch else ()

        def weight(name):
            return get("attn." + name)

        attn_prefix = f"layers.{visit.weight_layer}.attn."

        def names_in_layer(names):
            return tuple(attn_prefix + name for name in names)

        def static_taps(name):
            return weight(f"{name}_sconv.static_w").T.reshape(nkv * dim, ksize)

        def kv_taps(name, dynamic=None):
            if dynamic is None:
                return weight(f"{name}_sconv.weight")[:, 0, ::-1]
            dynamic = dynamic.reshape(*leading, nkv, 1, ksize)
            return (static_taps(name).reshape(nkv, dim, ksize) + dynamic).reshape(*leading, -1, ksize)

        query_names = ("wq_du.weight", "wr_du.weight", "attn_sink_proj.weight", "gate_attn.weight")
        key_names, value_names = ("wk_dv.weight",), ("wv_dv.weight",)
        dynamic = not visit.is_local
        projected_conv = False
        if visit.is_local and qi is ki and qi is vi:
            names = names_in_layer((*query_names, *key_names, *value_names))
            kt, vt = kv_taps("k"), kv_taps("v")
            if self.convolution is not None and self.model.project_many_transformed is not None and self._undo is None:
                slot = visit.state_slot
                transforms = (None,) * len(query_names) + (
                    partial(self.convolution.apply_static, slot, "k", kt, position=pos),
                    partial(self.convolution.apply_static, slot, "v", vt, position=pos),
                )
                if stage_projections:
                    def consume_local(*outputs):
                        for transform, output in zip(transforms, outputs, strict=True):
                            if transform is not None:
                                transform(*output)

                    result = yield visit, "attention_inputs", (((names, qi),), (consume_local,))
                    (q, rel, sink, gate, k, v), = result
                else:
                    q, rel, sink, gate, k, v = self.model.project_many_transformed(names, qi, transforms)
                projected_conv = True
            elif stage_projections:
                result = yield visit, "attention_inputs", (((names, qi),), None)
                (q, rel, sink, gate, k, v), = result
            else:
                q, rel, sink, gate, k, v = self.model.project_many(names, qi)
        else:
            if dynamic:
                key_names += ("k_sconv.weight_proj",)
                value_names += ("v_sconv.weight_proj",)
            groups = ((names_in_layer(query_names), qi), (names_in_layer(key_names), ki), (names_in_layer(value_names), vi))
            if (self.convolution is not None and self.model.project_groups_transformed is not None and self._undo is None
                    and (not dynamic or self.convolution.launch_dynamic is not None)):
                slot = visit.state_slot
                if dynamic:
                    transforms = (None, partial(self.convolution.apply_dynamic, slot, "k", static_taps("k"), nkv),
                                  partial(self.convolution.apply_dynamic, slot, "v", static_taps("v"), nkv))
                else:
                    def consume_static(name, projected):
                        self.convolution.apply_static(slot, name, kv_taps(name), *projected, position=pos)

                    transforms = (None, partial(consume_static, "k"), partial(consume_static, "v"))
                if stage_projections:
                    result = yield visit, "attention_inputs", (groups, transforms)
                else:
                    result = self.model.project_groups_transformed(groups, transforms)
                (q, rel, sink, gate), keys, values = result
                k, v = keys[0], values[0]
                projected_conv = True
            else:
                if stage_projections:
                    result = yield visit, "attention_inputs", (groups, None)
                else:
                    result = self.model.project_groups(groups)
                (q, rel, sink, gate), (k, *kd), (v, *vd) = result
                kt, vt = kv_taps("k", *kd), kv_taps("v", *vd)
        if self.convolution is None:
            k = self._conv_rows(visit, "k", k, kt, dynamic=dynamic)
            v = self._conv_rows(visit, "v", v, vt, dynamic=dynamic)
        elif not projected_conv:
            k, v = self.convolution.step_kv(visit.state_slot, k, v, kt, vt,
                                            dynamic=dynamic, position=pos, undo=self._undo)
        q = q.reshape(*leading, nh, dim)
        q = _clip(q * weight("q_l2_clip.scale"), c["qk_l2_clip_threshold"])
        key = _clip(k.reshape(*leading, nkv, dim), c["qk_l2_clip_threshold"])
        value = _rms(v.reshape(*leading, nkv, dim), c["rms_norm_eps"])
        rel = rel.reshape(*leading, nh, -1)
        rel = _clip(rel * weight("rel_l2_clip.scale"), c["rel_l2_clip_threshold"])
        if not visit.is_local:
            positions = pos + 1 + np.arange(len(qi)) if batch else pos + 1
            scale = 1 + c["log_scaling_alpha"] * np.log(np.maximum(1, positions / c["log_scaling_n_floor"]))
            if batch:
                scale = scale[:, None, None]
            q *= scale
            rel *= scale

        extent = c["sliding_window_size"] if visit.is_local else c["rel_extent"]
        bias = (rel @ weight("rel_logits_proj.proj"))[..., :extent]
        if attention_output is not None:
            name, consume = attention_output
            with self.attention.resident_step(visit.state_slot, pos, q, key, value, bias, sink, gain=_sigmoid(gate)) as ptr:
                return (yield visit, "attention_output", (name, ptr, gate.size, consume))
        if attention_project is not None:
            return attention_project(pos, q, key, value, bias, sink, gate)
        gain = _sigmoid(gate)
        if batch and self.attention is not None:
            y = self.attention.step_block(visit.state_slot, pos, q, key, value, bias, sink, undo=self._undo)
            y = y.reshape(len(q), -1)
        elif batch:
            y = np.stack([self._attend(visit, s, pos + i, *args)
                          for i, args in enumerate(zip(q, key, value, bias, sink))])
        else:
            y = self._attend(visit, s, pos, q, key, value, bias, sink)
        return y * gain

    def _attend(self, visit, s, pos, q, key, value, bias, sink):
        if self.attention is not None:
            return self.attention.step(visit.state_slot, pos, q, key, value, bias, sink, undo=self._undo).reshape(-1)
        nh, nkv, dim = self.model.head_shape(visit)
        extent = bias.shape[-1]
        capacity = len(s.keys)
        slot = pos % capacity
        if self._undo is not None and pos >= capacity:
            self._undo.host(pos, s.keys[slot])
            self._undo.host(pos, s.values[slot])
        s.keys[slot], s.values[slot] = key, value
        distances = (slot - np.arange(min(pos + 1, capacity))) % capacity
        used = distances.size
        groups = nh // nkv
        scores = np.einsum("kgd,tkd->kgt", q.reshape(nkv, groups, dim), s.keys[:used]).reshape(nh, used) / sqrt(dim)
        near = distances < extent
        scores[:, near] += bias[:, distances[near]]
        p = _softmax(np.concatenate((scores, sink[:, None]), axis=-1))[:, :used]
        return np.einsum("kgt,tkd->kgd", p.reshape(nkv, groups, used), s.values[:used]).reshape(-1)
