"""Qwen3.8-Flash-Next qwen4exp GGUF model plugin metadata."""

from __future__ import annotations

from dataclasses import dataclass

from hipengine.models.registry import register_model
from hipengine.speculative.serving import (
    SpeculativeMTPServingDecision,
    SpeculativeMTPServingImplementation,
    SpeculativeMTPServingKey,
    resolve_speculative_mtp_serving_plan,
    unsupported_contract,
)

_MTP_BACKENDS = (("hip_gfx1151", "gfx1151"),)

# Artifact quant keys. Each names one storage layout the execution-profile
# plans are registered for; a header is matched to one by its tensor inventory.
QWEN4_EXP_UD_Q4_K_XL = "gguf_ud_q4_k_xl"
QWEN4_35B_A3B_UD_Q4_K_XL = "gguf_qwen4_35b_a3b_ud_q4_k_xl"


@dataclass(frozen=True)
class Qwen4ExpGGUFModel:
    """Frozen architecture contract for the Qwen3.8-Flash-Next text target.

    Qwen4-35B-A3B shares the architecture at a second declared geometry; see
    ``declared_geometries``.
    """

    name: str = "qwen4_exp_gguf"
    architectures: tuple[str, ...] = ("qwen4exp",)
    default_quant: str = "gguf_q4_k_m"
    default_backend: str = "auto"
    block_count: int = 48
    hidden_size: int = 2560
    residual_branch_count: int = 4
    residual_width: int = 10240
    #: The largest native context among the declared geometries. An artifact's
    #: own header decides its context; this only bounds it.
    native_context_length: int = 1048576
    #: The geometries ``hipengine.loading.qwen4_exp_gguf`` declares for this
    #: architecture. The dimension fields above describe the first; an
    #: artifact's own header is the runtime source for every dimension.
    declared_geometries: tuple[str, ...] = ("qwen3_8_flash_next", "qwen4_35b_a3b")
    qsa_dense_equivalent_max_tokens: int = 2051
    ple_device_resident: bool = False
    vision_supported: bool = True
    vision_scope: str = "one_32x32_rgb_image_to_one_token"
    mtp_supported: bool = True
    speculative_mtp_provider: str = "qwen4_exp_mtp"
    # The MTP sidecar drafts with its own NextN block and verifies the chain in
    # one prefill-shaped target pass on a request-owned c1 runner, so a
    # speculative request is always physically one row. These declarations are
    # the whole admission scope: no artifact hash or model-name axis. Greedy and
    # processed-argmax requests are automatic-eligible because MTP is faster
    # than plain decoding for a request that runs alone (1.26x served, single
    # request, gfx1151); the resident runner returns an automatic MTP request to
    # the batched decode path when other requests arrive. Sampled requests run
    # MTP when they ask for it, but are not selected automatically.
    speculative_mtp_serving_implementations: tuple[
        SpeculativeMTPServingImplementation, ...
    ] = (
        SpeculativeMTPServingImplementation(
            name="gguf_qwen4exp_mtp_bf16_c1_chain",
            kv_storage="bf16",
            backends=_MTP_BACKENDS,
            max_candidate_count=4,
            max_group_rows=1,
            group_rejection_reason="qwen4exp_mtp_group_above_one_row",
            sampling_modes=("greedy_fast", "processed_argmax"),
            automatic_eligible=True,
        ),
        SpeculativeMTPServingImplementation(
            name="gguf_qwen4exp_mtp_bf16_c1_sampled_chain",
            kv_storage="bf16",
            backends=_MTP_BACKENDS,
            max_candidate_count=4,
            max_group_rows=1,
            group_rejection_reason="qwen4exp_mtp_group_above_one_row",
            sampling_modes=("sampled",),
            automatic_eligible=False,
        ),
    )
    weight_name_templates: tuple[str, ...] = (
        "token_embd.weight",
        "output.weight",
        "output_hc_norm.weight",
        "output_hc_down.weight",
        "output_hc_up.weight",
        "per_layer_token_embd.weight",
        "blk.{layer}.hc_attn_norm.weight",
        "blk.{layer}.hc_attn_down.weight",
        "blk.{layer}.hc_attn_up.weight",
        "blk.{layer}.hc_attn_inject.weight",
        "blk.{layer}.hc_ffn_norm.weight",
        "blk.{layer}.hc_ffn_down.weight",
        "blk.{layer}.hc_ffn_up.weight",
        "blk.{layer}.hc_ffn_inject.weight",
        "blk.{layer}.attn_q.weight",
        "blk.{layer}.attn_q_norm.weight",
        "blk.{layer}.attn_k.weight",
        "blk.{layer}.attn_k_norm.weight",
        "blk.{layer}.attn_v.weight",
        "blk.{layer}.attn_output.weight",
        "blk.{layer}.indexer.q_proj.weight",
        "blk.{layer}.indexer.k_proj.weight",
        "blk.{layer}.indexer.q_norm.weight",
        "blk.{layer}.indexer.k_norm.weight",
        "blk.{layer}.attn_qkv.weight",
        "blk.{layer}.attn_gate.weight",
        "blk.{layer}.ssm_a",
        "blk.{layer}.ssm_conv1d.weight",
        "blk.{layer}.ssm_dt.bias",
        "blk.{layer}.ssm_norm.weight",
        "blk.{layer}.ssm_beta.weight",
        "blk.{layer}.ssm_alpha.weight",
        "blk.{layer}.ssm_out.weight",
        "blk.{layer}.ffn_gate_inp.weight",
        "blk.{layer}.ffn_gate_inp_shexp.weight",
        "blk.{layer}.ffn_gate_exps.weight",
        "blk.{layer}.ffn_up_exps.weight",
        "blk.{layer}.ffn_down_exps.weight",
        "blk.{layer}.ffn_gate_shexp.weight",
        "blk.{layer}.ffn_up_shexp.weight",
        "blk.{layer}.ffn_down_shexp.weight",
        "blk.{layer}.ple_key.weight",
        "blk.{layer}.ple_value.weight",
        "blk.{layer}.ple_norm_key.weight",
        "blk.{layer}.ple_norm_query.weight",
        "blk.{layer}.ple_norm_conv.weight",
        "blk.{layer}.ple_conv1d.weight",
    )

    def resolve_default_quant(self, weight_index, *, model_path: str) -> str:
        """Identify a known storage layout, never infer it from a vendor filename.

        The Unsloth UD artifacts also declare MOSTLY_Q4_K_M and can have a
        metadata-only first shard. Scan the complete runtime file set without
        reading weights. This fingerprint identifies representation, not weight
        identity or quality. Unrecognized layouts require an explicit quant
        rather than a guessed plan.
        """
        import hashlib
        import json

        from hipengine.loading import discover_gguf_files, load_gguf_index

        rows = []
        for path in discover_gguf_files(model_path):
            info = weight_index if path == weight_index.path else load_gguf_index(path)
            if info.architecture not in (None, "qwen4exp"):
                raise ValueError("Mixed GGUF architectures; pass an explicit quant after checking the artifact")
            rows.extend((t.name, t.ggml_type, list(t.shape)) for t in info.tensors)
        digest = hashlib.sha256(
            json.dumps(sorted(rows), separators=(",", ":")).encode()
        ).hexdigest()
        # Tensor names/types/shapes of the supported Unsloth UD layouts.
        # Fixtures: tests/fixtures/qwen4exp_ud_q4_k_xl_inventory.json (all
        # 1,224 of Qwen3.8-Flash-Next) and
        # tests/fixtures/qwen4_35b_a3b_ud_q4_k_xl_inventory.json (all 912 of
        # Qwen4-35B-A3B, merged tensors and its in-file MTP block included).
        if digest == "9e8483de46161c4cf75b9805c6a072b7c12fa98e12c0598be37323916eb6cacf":
            return QWEN4_EXP_UD_Q4_K_XL
        if digest == "95b54202f8707f541fae21c1935949729f20cd9b6e2f74bd2042269c0358c818":
            return QWEN4_35B_A3B_UD_Q4_K_XL
        raise ValueError(
            "Unrecognized qwen4exp GGUF storage layout " + digest
            + "; pass an explicit quant after checking the artifact and execution-profile qualification"
        )

    def resolve_speculative_mtp_serving_plan(
        self,
        *,
        key: SpeculativeMTPServingKey,
        request_mode: str = "automatic",
    ) -> SpeculativeMTPServingDecision:
        """Resolve the MTP serving scope from the implementation declarations.

        The declaration covering the key's KV storage and sampling mode decides;
        a storage match with another sampling mode still answers so the refusal
        names the real axis. Missing measurements never withhold the route.
        """

        candidates = [
            implementation
            for implementation in self.speculative_mtp_serving_implementations
            if implementation.kv_storage == key.kv_storage
        ]
        for implementation in candidates:
            if key.sampling_mode in implementation.sampling_modes:
                return implementation.resolve(key, request_mode=request_mode)
        if candidates:
            return candidates[0].resolve(key, request_mode=request_mode)
        return unsupported_contract(
            resolve_speculative_mtp_serving_plan((), key=key, request_mode=request_mode)
        )

    @staticmethod
    def resolve_speculative_mtp_draft_model(model_path: str):
        """Find the MTP head GGUF shipped beside this target artifact.

        The target GGUF carries no NextN block, so the head is a sidecar file;
        it is found by location and admitted by its own GGUF contract.
        """

        from hipengine.loading.qwen4_exp_mtp_gguf import discover_qwen4_exp_mtp_sidecar

        return discover_qwen4_exp_mtp_sidecar(model_path)

    def layer_sequence(self) -> tuple[str, ...]:
        """Return representative GDN/PLE and QSA paths for fusion planning."""

        return (
            "embed",
            "widen_residual_4",
            *self.decode_layer_sequence(attention_kind="gdn", include_ple=True),
            *self.decode_layer_sequence(attention_kind="qsa", include_ple=False),
            "gr_head_read",
            "lm_head",
        )

    def attention_kind_for_layer(self, layer_id: int) -> str:
        """Return the frozen three-GDN/one-QSA layer pattern."""

        self._validate_layer_id(layer_id)
        return "qsa" if layer_id % 4 == 3 else "gdn"

    def has_ple(self, layer_id: int) -> bool:
        """Return whether the zero-based decoder layer owns PLE injection."""

        self._validate_layer_id(layer_id)
        return layer_id == 1

    def decode_layer_sequence(
        self,
        *,
        attention_kind: str,
        include_ple: bool,
    ) -> tuple[str, ...]:
        """Return one Qwen4Exp decode layer's primitive ownership sequence."""

        ple = ("ple_sparse_gather", "ple_inject") if include_ple else ()
        if attention_kind == "gdn":
            mixer = (
                "gdn_qkvz_proj",
                "gdn_conv_decode",
                "gdn_recurrence_fp32",
                "gdn_sigmoid_gate_norm",
                "gdn_o_proj",
            )
        elif attention_kind == "qsa":
            mixer = (
                "qsa_qkv_proj",
                "qsa_index_write",
                "qsa_index_select",
                "kv_live_spans",
                "paged_kv_write",
                "sparse_paged_attention_decode",
                "qsa_o_proj",
            )
        else:
            raise ValueError("attention_kind must be 'gdn' or 'qsa'")
        return (
            *ple,
            "gr_attn_read",
            *mixer,
            "gr_attn_write",
            "gr_ffn_read",
            "router_top10_shared",
            "selected_expert_swiglu",
            "moe_top10_shared",
            "gr_ffn_write",
            "residual_state_commit",
        )

    def _validate_layer_id(self, layer_id: int) -> None:
        if not 0 <= layer_id < self.block_count:
            raise ValueError(f"layer_id must be in [0, {self.block_count}), got {layer_id}")


QWEN4_EXP_GGUF = register_model(Qwen4ExpGGUFModel())


__all__ = ["QWEN4_35B_A3B_UD_Q4_K_XL", "QWEN4_EXP_UD_Q4_K_XL", "QWEN4_EXP_GGUF", "Qwen4ExpGGUFModel"]
