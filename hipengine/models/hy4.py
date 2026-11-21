"""Tencent Hy4 Flash GGUF model registration."""
from dataclasses import dataclass

from hipengine.models.registry import register_model


@dataclass(frozen=True)
class Hy4GGUFModel:
    name: str = "hy4_gguf"
    architectures: tuple[str, ...] = ("hy_v4_flash",)
    default_backend: str = "auto"
    default_quant: str = "gguf_q4_k_m"
    weight_name_templates: tuple[str, ...] = ("token_embd.weight", "output.weight", "per_layer_token_embd.weight")

    def layer_sequence(self) -> tuple[str, ...]:
        return ("embed", "engram", "hc_pre", "mla", "hc_post", "hc_pre", "latent_moe", "hc_post", "final_rmsnorm", "lm_head")


HY4_GGUF = register_model(Hy4GGUFModel())
