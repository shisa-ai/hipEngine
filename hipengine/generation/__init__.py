"""Generation registries and built-in torch-free generation paths."""

from hipengine.generation.batch_scheduler import (
    BatchGenerateRequest,
    CompactPromptBucket,
    CompactPromptSlab,
    CompletedRequest,
    GeneratedToken,
    GeneratedTokenEvent,
    GRAPH_KERNEL_TIME_HISTOGRAM_BUCKETS,
    GraphBucketCache,
    GraphBucketStats,
    PerRowSamplingParams,
    RequestObservability,
    ResidentBatchScheduler,
    SamplerParamsBlock,
    SPECULATIVE_TARGET_COMPATIBLE_SAMPLING_MODES,
    SPECULATIVE_TARGET_SAMPLING_POLICY,
    SpeculativeCommitPlan,
    SpeculativeStateCommitPlan,
    SpeculativeVerifyBufferPlan,
    SpeculativeVerifyPlan,
    SpeculativeVerifyWork,
)
from hipengine.generation.concurrency2 import (
    BlockingOutputCollector,
    ChildPhase,
    ChildRequest,
    CollectedOutput,
    EngineOutput,
    OutputCollector,
    OutputKind,
    ParentRequest,
    StreamingOutputCollector,
)
from hipengine.generation.constraints import (
    ForcedTokenQueue,
    JsonObjectConstraintState,
    ThinkingBudgetState,
    TokenSequenceDFAState,
    ToolCallConstraintSpec,
    ToolCallConstraintState,
    normalize_token_sequences,
    token_sequence_state_for_tokens,
)
from hipengine.generation.deadline import (
    GenerationCancellationToken,
    GenerationCancelled,
    GenerationDeadlineExceeded,
    generation_deadline_expired,
    generation_deadline_remaining,
    raise_if_generation_cancelled,
    raise_if_generation_deadline_expired,
)
from hipengine.generation.engine_service import (
    EngineService,
    EngineCommandTimeout,
    EngineServiceClosed,
    EngineServiceHandle,
)
from hipengine.generation.engine_loop import (
    PREFILL_DECODE_POLICIES,
    EngineLoopConfig,
    EngineLoopEvent,
    ExecutionFailure,
    GenerationAdmissionRejected,
    GenerationExecutionFailed,
    EngineLoopRunner,
    GenerationSubmission,
    ResidentEngineLoop,
    SubmissionReclaimFailed,
    SubmitPollTextGenerator,
    add_engine_loop_config_args,
    engine_loop_config_from_args,
    engine_loop_config_from_env,
)
from hipengine.dispatch.execution_planner import (
    ExecutionCompatibilityKey,
    ExecutionPlan,
    PlannedExecutionGroup,
    TokenBudgetSLO,
    plan_execution_groups,
)
from hipengine.generation.load_harness import (
    LoadArrival,
    LoadScenarioResult,
    poisson_arrivals,
    run_load_scenario,
)
from hipengine.generation.registry import (
    DecodePhase,
    DecodeState,
    DuplicateGeneratorError,
    FinishDetails,
    GenerationTelemetry,
    GenerationKey,
    GenerationOutput,
    GenerationRequest,
    GenerationStreamChunk,
    MissingGeneratorError,
    PreparedPromptInput,
    PromptInput,
    TextGenerator,
    TokenLogprob,
    register_text_generator,
    registered_text_generators,
    resolve_text_generator,
)
from hipengine.generation.sampling import (
    NATIVE_GPU_SAMPLER_UNSUPPORTED_CAPABILITIES,
    RowSamplingState,
    SampleResult,
    SamplerPlan,
    SamplingMode,
    SPECULATIVE_MTP_INCOMPATIBLE_CONDITIONS,
    SPECULATIVE_MTP_INCOMPATIBLE_FIELDS,
    active_processor_names,
    clone_thinking_budget_state,
    derive_row_seed,
    normalize_logit_bias_pairs,
    plan_sampler,
    row_seed_for_index,
    sampler_fast_path_blockers,
    select_token,
    speculative_mtp_sampling_blockers,
    thinking_budget_active,
    thinking_budget_state_from_params,
    supports_native_gpu_sampling,
    supports_sampled_speculative_mtp,
    supports_speculative_mtp_sampling,
    speculative_serving_sampling_mode,
    relax_thinking_budget_for_mtp,
    validate_sampling_params,
)

_BUILTINS_REGISTERED = False


def register_builtin_generators() -> None:
    """Register built-in generation paths lazily.

    Importing ``hipengine`` must remain light and torch-free, so model-specific runtime
    generation modules are imported only when the public API needs generation.
    """

    global _BUILTINS_REGISTERED
    if not _BUILTINS_REGISTERED:
        from hipengine.generation import gemma4_gguf as _gemma4_gguf  # noqa: F401
        from hipengine.generation import hy4_flash as _hy4_flash  # noqa: F401
        from hipengine.generation import hy4_gguf as _hy4_gguf  # noqa: F401
        from hipengine.generation import inkling2_gguf as _inkling2_gguf  # noqa: F401
        from hipengine.generation import inkling2_mini as _inkling2_mini  # noqa: F401
        from hipengine.generation import inkling2_mini_gfx1100 as _inkling2_mini_gfx1100  # noqa: F401
        from hipengine.generation import laguna_gguf as _laguna_gguf  # noqa: F401
        from hipengine.generation import llama_dense as _llama_dense  # noqa: F401
        from hipengine.generation import maple as _maple  # noqa: F401
        from hipengine.generation import muse_glimmer_gguf as _muse_glimmer_gguf  # noqa: F401
        from hipengine.generation import muse_fractional_q4 as _muse_fractional_q4  # noqa: F401
        from hipengine.generation import nemochonk as _nemochonk  # noqa: F401
        from hipengine.generation import qwen35_gguf as _qwen35_gguf  # noqa: F401
        from hipengine.generation import qwen4_exp_gguf as _qwen4_exp_gguf  # noqa: F401
        from hipengine.generation import qwen35_paro as _qwen35_paro  # noqa: F401
        from hipengine.generation import surya as _surya  # noqa: F401
        from hipengine.generation import surya_gpu as _surya_gpu  # noqa: F401
        from hipengine.generation import vibevoice_asr as _vibevoice_asr  # noqa: F401
        from hipengine.generation import vibevoice_tts as _vibevoice_tts  # noqa: F401
        from hipengine.generation import yue2_song as _yue2_song  # noqa: F401

        _BUILTINS_REGISTERED = True

    # Runtime-profile registries are deliberately reset between tests. Refresh
    # these idempotent plans even after the model modules have been imported so
    # a prior LLM lifecycle test cannot make later profile resolution depend on
    # collection order.
    from hipengine.generation.gemma4_profiles import register_gemma4_gguf_profiles
    from hipengine.generation.hy4_flash import register_hy4_flash_profiles
    from hipengine.generation.hy4_gguf import register_hy4_profiles
    from hipengine.generation.inkling2_gguf import register_inkling2_gguf_profiles
    from hipengine.generation.inkling2_mini_gfx1100 import register_inkling2_gfx1100_profiles
    from hipengine.generation.llama_dense_profiles import register_llama_dense_profiles
    from hipengine.generation.muse_glimmer_gguf import register_muse_glimmer_profiles
    from hipengine.generation.qwen35_dense_gfx1100_profiles import (
        register_qwen36_dense_gguf_gfx1100_profiles,
    )
    from hipengine.generation.qwen35_dense_gfx1151_profiles import (
        register_qwen38_gguf_gfx1151_profiles,
    )
    from hipengine.generation.qwen35_moe_gfx1100_profiles import (
        register_qwen36_moe_gguf_gfx1100_profiles,
    )
    from hipengine.generation.qwen35_moe_gfx1151_profiles import (
        register_qwen36_gguf_gfx1151_profiles,
    )
    from hipengine.generation.qwen4_exp_profiles import (
        register_qwen4_exp_gfx1100_profiles,
        register_qwen4_exp_gfx1151_profiles,
    )

    register_gemma4_gguf_profiles()
    register_hy4_flash_profiles()
    register_hy4_profiles()
    register_inkling2_gfx1100_profiles()
    register_inkling2_gguf_profiles()
    register_llama_dense_profiles()
    register_muse_glimmer_profiles()
    register_qwen36_dense_gguf_gfx1100_profiles()
    register_qwen36_moe_gguf_gfx1100_profiles()
    register_qwen36_gguf_gfx1151_profiles()
    register_qwen38_gguf_gfx1151_profiles()
    register_qwen4_exp_gfx1100_profiles()
    register_qwen4_exp_gfx1151_profiles()


__all__ = [
    "BatchGenerateRequest",
    "BlockingOutputCollector",
    "CompactPromptBucket",
    "CompactPromptSlab",
    "CompletedRequest",
    "ChildPhase",
    "ChildRequest",
    "CollectedOutput",
    "DecodePhase",
    "DecodeState",
    "DuplicateGeneratorError",
    "EngineLoopConfig",
    "EngineLoopEvent",
    "EngineLoopRunner",
    "EngineOutput",
    "EngineService",
    "EngineCommandTimeout",
    "EngineServiceClosed",
    "EngineServiceHandle",
    "ExecutionCompatibilityKey",
    "ExecutionPlan",
    "ExecutionFailure",
    "GenerationAdmissionRejected",
    "GenerationExecutionFailed",
    "GenerationSubmission",
    "FinishDetails",
    "ForcedTokenQueue",
    "GenerationCancellationToken",
    "GenerationCancelled",
    "GenerationDeadlineExceeded",
    "GenerationTelemetry",
    "GeneratedToken",
    "GeneratedTokenEvent",
    "GenerationKey",
    "GenerationOutput",
    "GRAPH_KERNEL_TIME_HISTOGRAM_BUCKETS",
    "GraphBucketCache",
    "GraphBucketStats",
    "GenerationRequest",
    "GenerationStreamChunk",
    "JsonObjectConstraintState",
    "LoadArrival",
    "LoadScenarioResult",
    "MissingGeneratorError",
    "NATIVE_GPU_SAMPLER_UNSUPPORTED_CAPABILITIES",
    "OutputCollector",
    "OutputKind",
    "PREFILL_DECODE_POLICIES",
    "ParentRequest",
    "PreparedPromptInput",
    "PromptInput",
    "PerRowSamplingParams",
    "PlannedExecutionGroup",
    "RequestObservability",
    "ResidentBatchScheduler",
    "RowSamplingState",
    "SampleResult",
    "SamplerParamsBlock",
    "SamplerPlan",
    "SamplingMode",
    "SPECULATIVE_MTP_INCOMPATIBLE_CONDITIONS",
    "SPECULATIVE_MTP_INCOMPATIBLE_FIELDS",
    "SPECULATIVE_TARGET_COMPATIBLE_SAMPLING_MODES",
    "SPECULATIVE_TARGET_SAMPLING_POLICY",
    "ResidentEngineLoop",
    "SubmissionReclaimFailed",
    "SubmitPollTextGenerator",
    "StreamingOutputCollector",
    "SpeculativeCommitPlan",
    "SpeculativeStateCommitPlan",
    "SpeculativeVerifyBufferPlan",
    "SpeculativeVerifyPlan",
    "SpeculativeVerifyWork",
    "TextGenerator",
    "ThinkingBudgetState",
    "TokenSequenceDFAState",
    "ToolCallConstraintSpec",
    "ToolCallConstraintState",
    "TokenBudgetSLO",
    "TokenLogprob",
    "active_processor_names",
    "add_engine_loop_config_args",
    "clone_thinking_budget_state",
    "derive_row_seed",
    "engine_loop_config_from_args",
    "engine_loop_config_from_env",
    "generation_deadline_expired",
    "generation_deadline_remaining",
    "normalize_token_sequences",
    "normalize_logit_bias_pairs",
    "plan_execution_groups",
    "plan_sampler",
    "poisson_arrivals",
    "register_builtin_generators",
    "register_text_generator",
    "registered_text_generators",
    "resolve_text_generator",
    "raise_if_generation_cancelled",
    "raise_if_generation_deadline_expired",
    "row_seed_for_index",
    "run_load_scenario",
    "sampler_fast_path_blockers",
    "select_token",
    "speculative_mtp_sampling_blockers",
    "supports_native_gpu_sampling",
    "supports_sampled_speculative_mtp",
    "supports_speculative_mtp_sampling",
    "speculative_serving_sampling_mode",
    "thinking_budget_active",
    "thinking_budget_state_from_params",
    "relax_thinking_budget_for_mtp",
    "token_sequence_state_for_tokens",
    "validate_sampling_params",
]
