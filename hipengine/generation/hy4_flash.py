"""Hy4.1 Flash text generation from the native INT4 group-128 checkpoint.

The geometry, tokenizer and request handling are those of ``Hy4GGUFGenerator``.
Only the weight source, the Engram tables and the routed-expert kernels differ.
"""
from __future__ import annotations

from dataclasses import replace

from hipengine.generation.hy4_gguf import Hy4GGUFGenerator, register_hy4_profiles
from hipengine.generation.prompt_images import ImageRows, PromptImage, RecentImages, prompt_images
from hipengine.generation.registry import PreparedPromptInput, register_text_generator
from hipengine.loading.hy4_safetensors import build_hy4_checkpoint
from hipengine.quant.gguf import GGMLQuantizationType as Q
from hipengine.quant.int4_g128 import INT4_G128
from hipengine.runtime.hy4_multimodal import Hy4Media, expand_image_tokens, media_images, rope_positions
from hipengine.runtime.hy4_weights import RoutedDecode
from hipengine.tokenization.gguf import Hy4GGUFTokenizer

_IDENTITY = dict(model="hy4_flash", backend="hip_gfx1151", quant=INT4_G128.name)
_STRICT = "selected_gemv_f32_f32_out"
_PREFILL = "grouped_fp16_wmma_prefill_f32"
_GATE_UP = "grouped_fp16_wmma_swiglu_f32"
_DECODE = "selected_dot4_decode_f32"
_SHARED = "selected_dot4_shared_rows_f32"
# Tokens that share one pass over the experts. A chunk of 512 reads nearly all of
# their 76.6 GB for about 16 rows each, which memory bandwidth alone holds to 0.7 ms per token.
_CHUNK = 2048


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
        weights.prefill_rows = _CHUNK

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
                              rows=self._chunk_rows(prompt_length), drafter=self.model.dfly, make_room=self._make_room)

    # Images: the chat template renders a placeholder for each typed part.
    _vision = _recent_images = None

    @property
    def supports_vision(self):
        return self.model.vision is not None

    @property
    def vision_max_pixels(self):
        return self.model.vision.config.max_pixels if self.supports_vision else None

    def expand_prompt_images(self, ids, images):
        """The IDs with each image placeholder repeated for its rows, and where the images sit."""
        return expand_image_tokens(ids, images, self.model.vision.config)

    def _image_prompt(self, prompt, media):
        from hipengine.loading.gemma4_image import gemma4_vision_image_array

        if not self.supports_vision:
            raise NotImplementedError("this Hy4 checkpoint has no vision tower")
        images = tuple(PromptImage(gemma4_vision_image_array(image)) for image in media_images(media))
        ids = self.tokenize(prompt)
        if self.model.vision.config.image_token not in ids:  # Plain text: one user turn with the images first.
            ids = self.tokenize(self.render_chat_prompt([{"role": "user", "content": [
                *({"type": "image"} for _ in images), {"type": "text", "text": prompt}]}]))
        ids, placed = self.expand_prompt_images(ids, images)
        return PreparedPromptInput(prompt, ids, media=placed)

    def count_multimodal_tokens(self, prompt, image):
        return len(self._image_prompt(prompt, image))

    def generate_multimodal_detailed(self, prompt, image, request):
        return self.generate_detailed(replace(request, prompts=(self._image_prompt(prompt, image),)))[0]

    def _encode_image(self, image, check):
        from hipengine.loading.hy4_vision import preprocess_image

        patches = preprocess_image(image.pixels, self.model.vision.config)
        if not self._fast_prefill:  # Strict: the FP32 reference forward.
            from hipengine.kernels.cpu_reference.hy4_vision import forward

            return forward(self.model.vision, patches)
        if self._vision is None:
            from hipengine.runtime.hy4_vision import Hy4VisionRunner

            self._vision = Hy4VisionRunner(self.model.vision, self.backend)
        return self._vision.encode(patches, check=check)

    def _media(self, prompt, check):
        images = prompt_images(prompt)
        if images is None or not self.supports_vision:
            return super()._media(prompt, check)
        c = self.model.vision.config
        if self._recent_images is None:
            self._recent_images = RecentImages()
        rows = ImageRows(images, lambda image: self._encode_image(image, check), c.out_hidden, self._recent_images)
        return Hy4Media(rows, rope_positions(images, c), c.rope_section)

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
