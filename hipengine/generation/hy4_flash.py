"""Hy4.1 Flash text generation from the native INT4 group-128 checkpoint.

The geometry, tokenizer and request handling are those of ``Hy4GGUFGenerator``.
Only the weight source, the Engram tables and the routed-expert kernels differ.
"""
from __future__ import annotations

from dataclasses import replace

from hipengine.generation.hy4_gguf import Hy4GGUFGenerator, register_hy4_profiles
from hipengine.generation.registry import register_text_generator
from hipengine.loading.hy4_safetensors import build_hy4_checkpoint
from hipengine.quant.gguf import GGMLQuantizationType as Q
from hipengine.quant.int4_g128 import INT4_G128
from hipengine.runtime.hy4_weights import RoutedDecode
from hipengine.tokenization.gguf import Hy4GGUFTokenizer

_IDENTITY = dict(model="hy4_flash", backend="hip_gfx1151", quant=INT4_G128.name)
_STRICT = "selected_gemv_f32_f32_out"
_PREFILL = "grouped_fp16_wmma_prefill_f32"
_GATE_UP = "grouped_fp16_wmma_swiglu_f32"
_DECODE = "selected_dot4_decode_f32"
_SHARED = "selected_dot4_shared_rows_f32"


class Hy4FlashGenerator(Hy4GGUFGenerator):
    @staticmethod
    def _open_model(model_path, weight_index):
        return build_hy4_checkpoint(weight_index), Hy4GGUFTokenizer.from_pretrained_files(model_path)

    def _open_engram(self):
        return self.model.open_engram()

    def _bind_expert_prefill(self, weights):
        from hipengine.kernels.registry import resolve

        weights._g128_gemm = resolve(backend=self.backend, layer="linear", quant=INT4_G128.name, variant=_PREFILL)
        weights._g128_gate_up = resolve(backend=self.backend, layer="moe_gate_up", quant=INT4_G128.name, variant=_GATE_UP)

    def _bind_expert_decode(self, weights):
        from hipengine.kernels.registry import resolve

        weights._decode_dot4[INT4_G128.name] = RoutedDecode(
            resolve(backend=self.backend, layer="linear", quant=INT4_G128.name, variant=_DECODE),
            weights._libraries[INT4_G128.name], lambda k: k % 512 == 0,
            resolve(backend=self.backend, layer="linear", quant=INT4_G128.name, variant=_SHARED))

    def _bind_dense_decode(self, weights):
        from hipengine.kernels.registry import resolve

        weights._decode_heads = resolve(backend=self.backend, layer="linear", quant="gguf_q8_0",
                                        variant="head_panel_dot4_rows_decode_f32")
        weights._decode_rows = {
            codec: resolve(backend=self.backend, layer="linear", quant=quant, variant=variant)
            for codec, quant, variant in ((Q.Q8_0, "gguf_q8_0", "dense_panel_dot4_rows_decode_f32"),
                                          (Q.BF16, "bf16", "dense_shared_rows_f32"))}

    # Draft with the checkpoint's own drafter; ``speculative_mtp_serving="off"`` turns it off.
    drafting = True

    def configure_engine_loop(self, config):
        super().configure_engine_loop(config)
        self.drafting = config.speculative_mtp_serving != "off"

    def _device_session(self, needed, prompt_length):
        # The strict profile is the one-token-at-a-time reference.
        if self.model.dfly is None or not self.drafting or not self._fast_routes:
            return super()._device_session(needed, prompt_length)
        from hipengine.runtime.hy4_dfly import Hy4DflySession

        return Hy4DflySession(self.model.config, self.weights, self.engram, needed, prompt_length=prompt_length,
                              drafter=self.model.dfly)

    # Images: the chat template renders placeholders from typed parts, and requests sample as text chat does.
    vision_media_input = "items"
    vision_uses_chat_template = True
    vision_chat_media_parts = True
    _vision = None

    @property
    def supports_vision(self):
        return self.model.vision is not None

    @property
    def vision_max_pixels(self):
        return self.model.vision.config.max_pixels if self.supports_vision else None

    def _image_prompt(self, prompt, media):
        from hipengine.loading.hy4_vision import preprocess_image
        from hipengine.runtime.hy4_multimodal import expand_image_tokens, media_images

        if not self.supports_vision:
            raise NotImplementedError("this Hy4 checkpoint has no vision tower")
        c = self.model.vision.config
        images = tuple(preprocess_image(image, c) for image in media_images(media))
        ids = self.tokenize(prompt)
        if c.image_token not in ids:  # Plain text: one user turn with the images first.
            ids = self.tokenize(self.render_chat_prompt([{"role": "user", "content": [
                *({"type": "image"} for _ in images), {"type": "text", "text": prompt}]}]))
        return images, *expand_image_tokens(ids, images, c)

    def count_multimodal_tokens(self, prompt, image):
        return len(self._image_prompt(prompt, image)[1])

    def _encode_images(self, images, check):
        if not self._fast_prefill:  # Strict: the FP32 reference forward.
            from hipengine.kernels.cpu_reference.hy4_vision import forward

            return [forward(self.model.vision, image) for image in images]
        if self._vision is None:
            from hipengine.runtime.hy4_vision import Hy4VisionRunner

            self._vision = Hy4VisionRunner(self.model.vision, self.backend)
        return [self._vision.encode(image, check=check) for image in images]

    def generate_multimodal_detailed(self, prompt, image, request):
        from hipengine.generation.deadline import raise_if_generation_deadline_expired
        from hipengine.runtime.hy4_multimodal import Hy4Media, rope_positions

        self.validate_request(request)
        if request.eos_token_id is None:
            request = replace(request, eos_token_id=self.tokenizer.eos_token_id)
        images, ids, starts = self._image_prompt(prompt, image)
        if len(ids) + max(0, request.max_tokens - 1) > self.max_sequence_length:
            raise ValueError(f"Hy4 image prompt of {len(ids)} tokens plus the output exceeds the context of "
                             f"{self.max_sequence_length}")
        c = self.model.vision.config
        with self._lock:
            self.prepare()
            features = self._encode_images(images, lambda: raise_if_generation_deadline_expired(request))
            media = Hy4Media(tuple(zip(starts, features, strict=True)),
                             rope_positions(len(ids), starts, images, c), c.rope_section)
            return self._row(replace(request, prompts=(ids,)), 0, media)

    def reasoning_control_spec(self):
        from hipengine.chat.reasoning import ReasoningControlSpec

        # The 4.1 template validates no_think and high only.
        return ReasoningControlSpec(native_levels=("high",), supports_off=True, default_level="high",
                                    off_value="no_think")

    def close(self):
        with self._lock:
            super().close()
            if self._vision is not None:
                self._vision.close()
                self._vision = None
            self.model.files.close()


def make_hy4_flash_gfx1151(*, model_path, weight_index, model_plugin, max_sequence_length=None):
    return Hy4FlashGenerator(model_path=model_path, weight_index=weight_index, backend=_IDENTITY["backend"],
                             max_sequence_length=max_sequence_length)


register_text_generator(**_IDENTITY, factory=make_hy4_flash_gfx1151)


def register_hy4_flash_profiles():
    register_hy4_profiles(_IDENTITY, factory=make_hy4_flash_gfx1151,
                          experts=(INT4_G128.name, (("linear", _PREFILL, _STRICT),)), routes=(_DECODE, _STRICT))
