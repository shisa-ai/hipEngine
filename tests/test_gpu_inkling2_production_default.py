"""An omitted Inkling GGUF profile runs the production plan where that plan is registered.

The generator reads its route flags when it is built, so each case opens the model again. These
tests need ROCm and the GGUF of `HIPENGINE_INKLING2_MINI_GGUF`.
"""

from __future__ import annotations

import ctypes
import os
from contextlib import closing
from pathlib import Path

import pytest

from hipengine import LLM, SamplingParams
from hipengine.generation.inkling2_gguf import PRODUCTION_BACKENDS, ROUTE_DEVICE, ROUTE_DECODE_GRAPH, ROUTE_RESIDENT_DECODE
from hipengine.quant.gguf import GGMLQuantizationType as Q

ROUTE_FLAGS = (ROUTE_DEVICE, ROUTE_RESIDENT_DECODE, ROUTE_DECODE_GRAPH)
PROMPT = "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|><|message_user|><|content_text|>" \
         "Name three primary colors.<|end_message|><|message_model|><|content_text|>"


def _skip_unless_runnable() -> str:
    try:
        ctypes.CDLL("libamdhip64.so")
    except OSError:
        pytest.skip("ROCm runtime is not available")
    model = os.environ.get("HIPENGINE_INKLING2_MINI_GGUF", "")
    if not model or not Path(model).is_file():
        pytest.skip("HIPENGINE_INKLING2_MINI_GGUF must point at the Inkling 2 GGUF model")
    return model


@pytest.fixture
def route_environment(monkeypatch):
    for name in ROUTE_FLAGS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv("HIPENGINE_EXECUTION_PROFILE", raising=False)


def _routes(llm) -> dict[str, bool]:
    generator = llm._get_text_generator()
    model = generator.model
    projection = model.projection
    return {
        "device_routes": bool(projection.device_routes_enabled()),
        "resident_decode": bool(model.resident_decode),
        "decode_graph": bool(model.decode_graph),
        "q8_dot_experts": projection._q8_dot is not None,
        "wide_dense": projection.wide_dense,
        "controller_project": projection.controller_project,
    }


def _open(model, **kwargs):
    kwargs = {"model": model, "prefix_cache": "off", "speculative_mtp_serving": "off", "max_sequence_length": 512, **kwargs}
    llm = LLM(**kwargs)
    llm._get_text_generator()
    return llm


def _generate(llm, tokens=16) -> tuple[int, ...]:
    ids = llm.tokenize(PROMPT)
    output, = llm.generate_detailed(ids, SamplingParams(temperature=0, max_tokens=tokens))
    return tuple(output.generated_token_ids)


def _shipped(llm) -> bool:
    return llm.resolved_backend in PRODUCTION_BACKENDS


def test_long_decode_uses_flash_on_public_route(route_environment, monkeypatch):
    with closing(_open(_skip_unless_runnable(), max_sequence_length=2048)) as llm:
        if not _shipped(llm):
            pytest.skip('requires the shipped production profile')
        model = llm._get_text_generator().model
        factory = model.attention_factory
        calls = []

        def observe(cap):
            owner = factory(cap)
            launch = owner.decode_flash

            def chunk(*args, **kwargs):
                calls.append((getattr(owner, 'capture_headers', None) is not None, kwargs['partial'],
                              args[6].max_live_count))
                return launch(*args, **kwargs)

            owner.decode_flash = chunk
            return owner

        monkeypatch.setattr(model, 'attention_factory', observe)
        prompt = llm.tokenize(PROMPT) * 128
        for depth in (47, 575, 1537):
            calls.clear()
            assert len(prompt) >= depth
            llm.generate(prompt[:depth], SamplingParams(temperature=0, max_tokens=8, ignore_eos=True))
            if depth == 47:
                assert not calls
            else:
                assert {recording for recording, _, _ in calls} == {False, True}
                assert all(ptr for _, ptr, _ in calls)
                assert any(cap > 1024 for _, _, cap in calls) == (depth > 1024)


def test_short_prompt_device_route_boundary(route_environment, monkeypatch):
    with closing(_open(_skip_unless_runnable())) as llm:
        if not _shipped(llm):
            pytest.skip('requires the shipped production profile')
        owner = llm._get_text_generator().model.projection
        route = owner.device_routes
        tiled = owner._shared_tiled_launches[Q.NVFP4]
        schedule = owner._device_schedule
        seen, grouped, scheduled = [], [], []

        def observe_schedule(routes):
            scheduled.append(routes['routes'] // routes['top_k'])
            return schedule(routes)

        def observe_tiles(*args, **kwargs):
            grouped.append(args[6] // kwargs['routes_per_input'])
            return tiled(*args, **kwargs)

        def observe(visit, logits_ptr, rows=1):
            seen.append(rows)
            return route(visit, logits_ptr, rows)

        monkeypatch.setattr(owner, 'device_routes', observe)
        monkeypatch.setitem(owner._shared_tiled_launches, Q.NVFP4, observe_tiles)
        monkeypatch.setattr(owner, '_device_schedule', observe_schedule)
        for width in (*range(1, 10), 16):
            seen.clear()
            grouped.clear()
            scheduled.clear()
            prompt = (llm.tokenize(PROMPT) * 2)[:width]
            assert len(prompt) == width
            llm.generate(prompt, SamplingParams(temperature=0, max_tokens=1))
            assert width in seen
            assert (width in grouped) == (1 < width <= 8)
            assert (width in scheduled) == (width >= 9)


def test_omitted_profile_runs_the_production_plan(route_environment):
    model = _skip_unless_runnable()
    llm = _open(model)
    try:
        shipped = _shipped(llm)
        assert llm.resolved_execution_profile == ("production" if shipped else None)
        assert not llm.execution_profile_fell_back_to_strict
        routes = _routes(llm)
        assert routes == {
            "device_routes": shipped, "resident_decode": shipped, "decode_graph": shipped, "q8_dot_experts": False,
            "wide_dense": "dense_wide64x128_residual_f32_f32_out" if shipped else None,
            "controller_project": "project_direct" if shipped else None,
        }
        if shipped:
            # The plan names the resident single-token graph and keeps F32 experts on every path.
            manifest = llm.execution_profile_manifest
            assert manifest["graph_policy"] == "resident_single_token_whole_token_graph"
            selected = {(item["layer"], item["scope"]): item["selected_variant"] for item in manifest["selections"]}
            assert not any("q8_dot" in variant for (layer, _), variant in selected.items() if layer == "moe_linear")
        # Long enough for the first eager step, the capture and replays.
        assert len(_generate(llm)) == 16
    finally:
        llm.close()


@pytest.mark.parametrize("flag", [None, ROUTE_RESIDENT_DECODE, ROUTE_DECODE_GRAPH, ROUTE_DEVICE])
def test_explicit_production_and_its_levers(route_environment, flag):
    model = _skip_unless_runnable()
    reference = None
    if flag is None:
        first = _open(model)
        try:
            reference = _generate(first)
        finally:
            first.close()
    if flag is not None:
        os.environ[flag] = "0"
    try:
        llm = _open(model, execution_profile="production")
        try:
            assert llm.resolved_execution_profile == "production" and not llm.execution_profile_fell_back_to_strict
            assert _routes(llm)["q8_dot_experts"] is False
            routes = _routes(llm)
            assert routes["wide_dense"] == "dense_wide64x128_residual_f32_f32_out"
            ids = _generate(llm)
            assert len(ids) == 16
            if flag is None:
                # Naming the plan and omitting the profile are the same route.
                assert ids == reference
            else:
                assert routes[{ROUTE_RESIDENT_DECODE: "resident_decode", ROUTE_DECODE_GRAPH: "decode_graph",
                               ROUTE_DEVICE: "device_routes"}[flag]] is False
                if flag == ROUTE_RESIDENT_DECODE:
                    # Nothing records a graph for a step that does not run resident.
                    assert routes["decode_graph"] is True
        finally:
            llm.close()
    finally:
        if flag is not None:
            os.environ.pop(flag, None)


def test_strict_stays_the_reference(route_environment):
    model = _skip_unless_runnable()
    llm = _open(model, execution_profile="strict")
    try:
        assert llm.resolved_execution_profile == "strict" and not llm.execution_profile_fell_back_to_strict
        assert _routes(llm) == {
            "device_routes": False, "resident_decode": False, "decode_graph": False, "q8_dot_experts": False,
            "wide_dense": None, "controller_project": None,
        }
        assert llm.execution_profile_manifest["graph_policy"] == "eager"
        assert len(_generate(llm)) == 16
    finally:
        llm.close()


def test_the_production_decode_runs_the_controllers_through_the_fused_projections(route_environment):
    """The selected launch is the one the decode steps take: no controller matrix reaches the GEMV."""
    model = _skip_unless_runnable()
    llm = _open(model)
    try:
        if not _shipped(llm):
            pytest.skip("the fused controller projections are selected on gfx1100 and gfx1151")
        projection = llm._get_text_generator().model.projection
        fused, gemv = projection._controller_project, projection._blas.sgemv_rowmajor_nt
        assert fused is not None
        launches, products = [], []
        projection._controller_project = lambda *a, **k: (launches.append(1), fused(*a, **k))[1]
        projection._blas.sgemv_rowmajor_nt = lambda *a, **k: (products.append(a[1]), gemv(*a, **k))[1]
        assert len(_generate(llm, tokens=8)) == 8
        # A decode token merges three controllers and one, over twelve visits of two passes.
        assert len(launches) >= 2 * 24
        # The controller matrices are the file's `loop_*_ctrl_{down,forget,gain}` tensors.
        controllers = {matrix[0].ptr for (name, _, _), matrix in projection._matrices.items() if "_ctrl_" in name}
        assert controllers, "the prompt did not upload the controller matrices"
        assert not controllers.intersection(products)
    finally:
        llm.close()


def test_the_production_decode_takes_the_ffn_residual_in_the_output_convolution(route_environment):
    """Every visit of a decode step adds its FFN residual inside the output convolution's launch."""
    model = _skip_unless_runnable()
    llm = _open(model)
    try:
        if not _shipped(llm):
            pytest.skip("the convolution with its residual is selected on gfx1100 and gfx1151")
        model = llm._get_text_generator().model
        factory = model.convolution_factory
        launches = []

        def counting():
            convolution = factory()
            fused = convolution.launch_residual
            if fused is not None:
                convolution.launch_residual = lambda *a, **k: (launches.append(1), fused(*a, **k))[1]
            return convolution

        model.convolution_factory = counting
        assert len(_generate(llm, tokens=8)) == 8
        # Forty-eight visits a token; the eager steps and the capture each launch once per visit.
    finally:
        llm.close()


@pytest.mark.parametrize('top_k,mode', [(0, 'gpu_sample'), (40, 'host_logits_sample')])
def test_production_sampling_route_and_repeatability(route_environment, top_k, mode):
    with closing(_open(_skip_unless_runnable())) as llm:
        if not _shipped(llm):
            pytest.skip('test requires the Inkling production route')
        ids = llm.tokenize(PROMPT)
        params = SamplingParams(temperature=.8, top_k=top_k, top_p=.95, seed=71, max_tokens=16, ignore_eos=True)
        a, = llm.generate_detailed(ids, params)
        b, = llm.generate_detailed(ids, params)
        assert a.finish_details.sampler_mode == b.finish_details.sampler_mode == mode
        assert len(a.generated_token_ids) == 16
        assert a.generated_token_ids == b.generated_token_ids


@pytest.mark.parametrize('force_four', [False, True])
def test_production_decode_groups_q8_attention(route_environment, force_four):
    with closing(_open(_skip_unless_runnable())) as llm:
        if not _shipped(llm):
            pytest.skip("test requires the Inkling production route")
        projection = llm._get_text_generator().model.projection
        if force_four:
            projection._five = None
        use_five = projection._five is not None
        grouped = projection._five if use_five else projection._q8_group
        calls = []

        def count(projections, width):
            calls.append(len(projections))
            return grouped(projections, width)

        if use_five:
            projection._five = count
        else:
            projection._q8_group = count
        assert len(_generate(llm, tokens=8)) == 8
        assert set(calls) == {5 if use_five else 4}


def test_production_down_mix_matches_unfused_decode(route_environment, monkeypatch):
    with closing(_open(_skip_unless_runnable())) as llm:
        if not _shipped(llm):
            pytest.skip('requires production device routes')
        model = llm._get_text_generator().model
        launches = model.projection._down_mix_launches
        fused = launches[Q.NVFP4]
        calls = []

        def observe(*args):
            calls.append(args[-1])
            return fused(*args)

        monkeypatch.setitem(launches, Q.NVFP4, observe)
        params = SamplingParams(temperature=0, max_tokens=8, ignore_eos=True)
        actual = llm.generate(llm.tokenize(PROMPT), params)
        assert calls and model._graph_replays > 0
        monkeypatch.delitem(launches, Q.NVFP4)
        assert actual == llm.generate(llm.tokenize(PROMPT), params)


def test_production_decode_fuses_nvfp4_gate_up_and_situ(route_environment):
    with closing(_open(_skip_unless_runnable())) as llm:
        if not _shipped(llm):
            pytest.skip("test requires the Inkling production route")
        projection = llm._get_text_generator().model.projection
        fused = projection._shared_situ_launches[Q.NVFP4]
        calls = []

        def count(*args, **kwargs):
            calls.append(kwargs["routes_per_input"])
            return fused(*args, **kwargs)

        projection._shared_situ_launches[Q.NVFP4] = count
        assert len(_generate(llm, tokens=8)) == 8
        assert calls
        assert set(calls) <= {layer.top_k for layer in projection._weights.mapping.layers
                              if layer.gate_up.weight.ggml_type == Q.NVFP4}


def test_greedy_tokens_from_the_sketch_are_those_of_the_whole_head(route_environment, monkeypatch):
    model, params = _skip_unless_runnable(), SamplingParams(max_tokens=24, temperature=0)
    with closing(_open(model, execution_profile="strict")) as llm:
        assert not llm._get_text_generator().model.projection.screened_head
    with closing(_open(model)) as llm:
        projection = llm._get_text_generator().model.projection
        answer = lambda: llm.generate_detailed([PROMPT], params)[0].generated_token_ids  # noqa: E731
        projection.screened_head = False
        whole = answer()
        assert projection._screen is None
        projection.screened_head = True
        assert answer() == whole
        screen, launched = projection._screen, []
        assert screen is not None and projection.head_sketch is screen.sketch
        # Where the sketch cannot tell, the whole head decides.
        with monkeypatch.context() as patch:
            patch.setattr(screen, "tokens", lambda rows: launched.append(rows))
            assert answer() == whole and launched


def test_a_forbidden_token_costs_all_scores_only_where_it_is_the_likeliest(route_environment, monkeypatch):
    model = _skip_unless_runnable()
    with closing(_open(model)) as llm:
        projection, looked = llm._get_text_generator().model.projection, []
        scores = projection.greedy_head_scores
        monkeypatch.setattr(projection, "greedy_head_scores", lambda: looked.append(1) or scores())

        def answer(**how):
            looked.clear()
            params = SamplingParams(max_tokens=24, temperature=0, ignore_eos=True, **how)
            return llm.generate_detailed([PROMPT], params)[0].generated_token_ids

        plain = answer()
        unused = next(token for token in range(1000, 2000) if token not in plain)
        assert answer(suppress_token_ids=(unused,)) == plain and not looked
        forbidden = (plain[3], plain[8])
        found = answer(suppress_token_ids=forbidden)
        assert looked and not set(forbidden) & set(found) and found[:3] == plain[:3]
        # A bias on a token that never wins needs all scores at every step.
        with_bias = answer(suppress_token_ids=forbidden, logit_bias=((unused, -1.0),))
        assert with_bias == found and not looked
