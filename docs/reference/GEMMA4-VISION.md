---
status: current
owns: Gemma 4 GGUF image input, vision sidecar contract, public usage, and implementation limits.
---
# Gemma 4 image input

Gemma 4 GGUF image generation uses a separate `mmproj` GGUF containing the vision
encoder and its projection into the text model. Pass it as `vision_model` to
`hipengine.LLM`, or as `--vision-model` to `hipengine serve`. The vision kernels
are registered for `hip_gfx1100` and `hip_gfx1151`. The first version was
validated on gfx1100. Since 2026-12-31 the encoder uses packed FP16 operands and
images are part of ordinary chat requests; that was validated on gfx1151 and gfx1100.

## Python

```python
import numpy as np
from PIL import Image
from hipengine import LLM, SamplingParams

llm = LLM(
    model="/path/to/gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf",
    vision_model="/path/to/mmproj-F16.gguf",
    backend="hip_gfx1100",
    max_sequence_length=4096,
)
try:
    with Image.open("picture.png") as image:
        pixels = np.asarray(image.convert("RGB"))
    result = llm.generate_multimodal_detailed(
        "Describe this image.", pixels, SamplingParams(max_tokens=256, temperature=0),
    )
    print(result.text)
finally:
    llm.close()
```

Plain text is rendered through the GGUF chat template. A preformatted Gemma
conversation is preserved, including its thinking policy. Without an image
marker, images are inserted before the text. To place images between text
segments, use one `<|image|>` marker per image, in input order. The server's
ordered image-item mapping supports multiple images; video and audio are not
implemented by this encoder.

## Server

```bash
hipengine serve --model /path/to/gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf \
  --vision-model /path/to/mmproj-F16.gguf --backend hip_gfx1100 \
  --max-context-tokens 4096 --served-model-name gemma4
```

[Images can be part of any message](../API.md#images-in-a-conversation), also in
tool results, with streaming, tools, sampling, `n` and structured output. The response's prompt-token count
includes the expanded image tokens. When no output limit is supplied, the
server budgets from that expanded prompt length. An explicit output limit is
kept as requested and checked against the model's context capacity.

## Encoder and text integration

- RGB images are resized to a patch grid divisible by the spatial pooling
  factor. The default budget is 280 pooled tokens per image, with dimensions
  derived from aspect ratio. Pillow supplies bicubic resizing; it is not
  bit-identical to the Transformers antialias implementation.
- The loader reads dimensions and tensor shapes from the artifact. It accepts
  the `clip` / `gemma4v` vision contract, without model-name or artifact-hash
  admission lists. The projection width must match the text embedding width.
- Products and attention of the tower run on operands packed as FP16, with the
  kernels that Hy4.1, NemoChonk and Qwen4 share. Its rows are within 0.7% of the
  FP32 path, which uses rocBLAS and remains for backends without those kernels. A
  768x768 picture (2,304 patches) takes 85 ms on the Radeon PRO W7900 (`gfx1100`) and 221 ms on the Radeon 8060S (`gfx1151`).
- The tower uses learned X/Y positions,
  per-head Q/K norms, scale-free V normalization, two-axis rotary embeddings,
  unscaled attention scores, gated GELU blocks, spatial pooling and projection.
- Projected image rows replace text embeddings **after** text embedding
  scaling. They are not scaled a second time. Sliding-window text layers allow
  bidirectional attention within each image span; global layers remain causal.
  Images do not attend to other images in the vision tower.
- Image spans cannot be split across prefill blocks. When the server reads a
  prompt in pieces, a piece that ends inside an image waits for the rest of it. A span larger than the
  runner's prefill block is rejected with a capacity error. Total text plus
  image tokens and requested generation must fit the configured context.
- Image prefill requires BF16 KV storage. The INT8 attention consumer cannot
  execute the bidirectional image mask and is refused before vision encoding.
- Decoding uses the ordinary Gemma sampler, including sampling controls,
  stop sequences and log probabilities. The assistant head drafts for prompts
  with images as for others.
- The HIP tower implements equal query/KV head counts and unclipped linear
  layers. Sidecars requiring grouped-query vision attention or clipped
  linears fail with a named capability error. The NumPy oracle also models
  those arithmetic contracts.
- Vision weights are loaded lazily and remain resident until `LLM.close()`.
  Attention scratch belongs to one image forward and is freed on success or
  failure. No torch import is required.

This is image support, not a general multimodal checkpoint loader: Safetensors
vision weights, audio and video are outside this interface.
