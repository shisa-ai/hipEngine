"""Explicit DSpark GGUF sidecar attachment for Inkling text generation."""

from contextlib import ExitStack
from functools import partial
from types import MappingProxyType

from hipengine.generation.speculative_controls import ControlSupport
from hipengine.models.inkling2_mini import INKLING2_GGUF
from hipengine.runtime.inkling2_dspark_gguf import open_inkling2_dspark_gguf
from hipengine.speculative.registry import SpeculativeProviderKey, register_speculative_provider


class Inkling2DSparkProvider:
    provider_name = "dspark"
    # Every verified row is drawn by the target's own ``select_token`` call. The
    # target's request check also refuses the controls missing here.
    controls = ControlSupport((
        "temperature", "top_k", "top_p", "min_p", "seed", "row_seeds",
        "logit_bias", "repetition_penalty", "presence_penalty", "frequency_penalty",
        "suppress_token_ids", "ignore_eos", "stop_token_ids", "stop_token_sequences",
        "min_tokens", "eos_token_id",
    ), processed=True)

    def __init__(self, target, draft, owner):
        self._target = target
        self._draft = draft
        self._owner = owner

    def generate_detailed(self, request):
        self.controls.require(request, provider="Inkling DSpark")
        return list(self._target._generate_batch(request, drafter=self._draft))

    def stream_detailed(self, request):
        raise NotImplementedError("Inkling GGUF DSpark does not stream verified tokens incrementally")

    def capabilities(self):
        return {"provider": self.provider_name, "candidate_budget": self._draft.cfg["block_size"] - 1,
                "verification": "serial_target", "streaming": False,
                **self.controls.as_capabilities(),
                "compatibility_guard": "target_distribution_c1",
                "sampling_algorithm": "target_draw_match_deterministic_draft"}

    def close(self):
        self._owner.close()


def _build_provider(*, target_generator, config, backend):
    target = target_generator.model
    projection = target.projection
    with ExitStack() as owner:
        draft = owner.enter_context(open_inkling2_dspark_gguf(
            target, config.draft_model, backend=backend, runtime=projection._runtime, blas=projection._blas,
            resident=target_generator.combine_draft_head,
        ))
        draft.combine_draft_head = target_generator.combine_draft_head
        if draft.combine_draft_head and projection.optional_residual_kernel('greedy') is not None:
            draft.greedy_head = projection.greedy_head
        max_candidates = draft.cfg["block_size"] - 1
        if config.candidate_budget > max_candidates:
            raise ValueError(f"Inkling DSpark candidate budget {config.candidate_budget} exceeds sidecar limit {max_candidates}")
        draft.cfg = MappingProxyType(dict(draft.cfg, block_size=config.candidate_budget + 1))
        return Inkling2DSparkProvider(target_generator, draft, owner.pop_all())


for _backend in ("hip_gfx1100", "hip_gfx1151"):
    register_speculative_provider(
        SpeculativeProviderKey("dspark", INKLING2_GGUF.name, _backend, INKLING2_GGUF.default_quant),
        partial(_build_provider, backend=_backend), candidate_budget=1,
    )
