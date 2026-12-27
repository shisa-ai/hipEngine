#!/usr/bin/env python3
"""Probe the shisa-de-1 decision readout on a llama.cpp GGUF.

The model's serving contract is not generation: it renders one state and one
question, then reads the next-token distribution at the answer boundary
restricted to the option letters. This script renders that scaffold from the
GGUF's own chat template, sends it to a llama.cpp OpenAI-compatible
``/v1/completions`` endpoint with ``max_tokens=1``, and prints the option-letter
logprobs.

The published reference for the bundled example is
``A = -0.0056, B = -6.1306, C = -7.5056, D = -7.3806`` at BF16. Reproducing it
validates the architecture contract (final-logit softcap, dual RoPE, K=V on full
attention layers, the weightless V-norm, the MoE norms, layer_scalar, and
embedding scaling) in one shot. Comparing a quantized GGUF against it measures
quantization drift on the quantity the model actually reports.

Usage:
    python3 scripts/shisa_de1_readout_probe.py --gguf <path.gguf> [--port 8080]
    python3 scripts/shisa_de1_readout_probe.py --gguf <path.gguf> --prompt-only
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

SYSTEM = (
    "Apply the supplied criterion to the supplied evidence. Choose exactly one "
    "listed option. Respond with only its uppercase letter, with no explanation "
    "or reasoning."
)

EXAMPLE_EVIDENCE = (
    "From: billing@acme-support.example\n"
    "Subject: Your invoice is overdue\n"
    "\n"
    "We could not charge your card. Reply with your full card number, expiry, "
    "and CVV so we can release the pending refund."
)

EXAMPLE_CRITERION = "What is this message trying to obtain?"

EXAMPLE_OPTIONS = (
    {"letter": "A", "description": "payment card details"},
    {"letter": "B", "description": "a support callback"},
    {"letter": "C", "description": "nothing; it is a routine notice"},
)

# Published BF16 reference for the example above, from the shisa-de-1 model card.
PUBLISHED_REFERENCE = {"A": -0.0056, "B": -6.1306, "C": -7.5056, "D": -7.3806}


def _read_gguf_string_field(path: Path, field: str) -> str:
    """Read one string field out of a GGUF without loading any tensors."""
    try:
        import gguf  # type: ignore[import-not-found]
    except ImportError:
        sys.exit(
            "reading the chat template needs the `gguf` package; install it with "
            "`pip install -e <llama.cpp>/gguf-py`, or pass --prompt-file"
        )
    reader = gguf.GGUFReader(str(path))
    if field not in reader.fields:
        sys.exit(f"{path}: no {field!r} field; pass --prompt-file instead")
    contents = reader.fields[field].contents()
    return contents.decode("utf-8") if isinstance(contents, (bytes, bytearray)) else str(contents)


def render_scaffold(gguf_path: Path | None, template: str | None) -> str:
    """Render the system+user scaffold with the model's own chat template."""
    try:
        import jinja2
    except ImportError:
        sys.exit("rendering the scaffold needs jinja2 (`pip install jinja2`)")

    if template is None:
        assert gguf_path is not None
        template = _read_gguf_string_field(gguf_path, "tokenizer.chat_template")

    payload = {
        "evidence": EXAMPLE_EVIDENCE,
        "criterion": EXAMPLE_CRITERION,
        "options": list(EXAMPLE_OPTIONS),
    }
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
    ]
    # enable_thinking=False is what makes the generation prompt end in
    # `<|channel>thought\n<channel|>`, matching the published scaffold.
    return jinja2.Environment().from_string(template).render(
        messages=messages, add_generation_prompt=True, enable_thinking=False
    )


def start_server(
    gguf_path: Path,
    port: int,
    n_gpu_layers: int,
    log: Path,
    server_bin: str,
) -> subprocess.Popen:
    cmd = [
        server_bin,
        "--model", str(gguf_path),
        "--port", str(port),
        "--host", "127.0.0.1",
        "--n-gpu-layers", str(n_gpu_layers),
        "--ctx-size", "2048",
        "--jinja",
    ]
    print(f"starting: {' '.join(cmd)}", file=sys.stderr)
    handle = open(log, "w")
    return subprocess.Popen(cmd, stdout=handle, stderr=subprocess.STDOUT)


def wait_ready(port: int, proc: subprocess.Popen, timeout_s: float = 900.0) -> None:
    deadline = time.time() + timeout_s
    url = f"http://127.0.0.1:{port}/health"
    while time.time() < deadline:
        if proc.poll() is not None:
            sys.exit(f"llama-server exited early with code {proc.returncode}")
        try:
            with urllib.request.urlopen(url, timeout=2) as response:
                if response.status == 200:
                    return
        except (urllib.error.URLError, OSError):
            pass
        time.sleep(2)
    sys.exit(f"llama-server was not ready within {timeout_s:.0f}s")


def read_letters(port: int, prompt: str, model_name: str, top_logprobs: int = 20) -> dict:
    body = json.dumps(
        {
            "model": model_name,
            "prompt": prompt,
            "max_tokens": 1,
            "temperature": 0,
            "logprobs": top_logprobs,
        }
    ).encode()
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        return json.loads(response.read())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gguf", type=Path, required=True, help="GGUF to probe")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--n-gpu-layers", type=int, default=999)
    parser.add_argument("--model-name", default="shisa-de-1")
    parser.add_argument("--prompt-file", type=Path, help="pre-rendered prompt, skip templating")
    parser.add_argument("--prompt-only", action="store_true", help="render and exit")
    parser.add_argument("--llama-server", default="llama-server", help="llama-server binary")
    parser.add_argument("--log", type=Path, default=Path("/tmp/shisa-de1-llama-server.log"))
    args = parser.parse_args()

    prompt = (
        args.prompt_file.read_text(encoding="utf-8")
        if args.prompt_file
        else render_scaffold(args.gguf, None)
    )

    if args.prompt_only:
        print(prompt)
        return 0

    print("=== rendered scaffold ===", file=sys.stderr)
    print(prompt, file=sys.stderr)
    print("=== end scaffold ===", file=sys.stderr)

    proc = start_server(args.gguf, args.port, args.n_gpu_layers, args.log, args.llama_server)
    try:
        wait_ready(args.port, proc)
        result = read_letters(args.port, prompt, args.model_name)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()

    choice = result["choices"][0]
    entries = (choice.get("logprobs") or {}).get("top_logprobs") or [{}]
    top = entries[0] if isinstance(entries, list) else entries

    print(json.dumps(result, indent=2))
    print()
    print(f"usage: {result.get('usage')}")
    print(f"sampled token (debug only): {choice.get('text')!r}")
    print()

    letters = {k: v for k, v in top.items() if k in PUBLISHED_REFERENCE}
    if not letters:
        print("no option letters in top_logprobs; raise --logprobs or append the letter to the prompt")
        return 1

    option_letters = {o["letter"] for o in EXAMPLE_OPTIONS}
    valid = {k: v for k, v in letters.items() if k in option_letters}
    total = sum(2.718281828459045**v for v in valid.values()) if valid else 0.0

    print(f"{'letter':<7} {'logprob':>10} {'probability':>13} {'published':>11} {'delta':>9}")
    for letter in sorted(letters):
        value = letters[letter]
        probability = (2.718281828459045**value / total) if total else float("nan")
        published = PUBLISHED_REFERENCE.get(letter)
        delta = value - published if published is not None else float("nan")
        print(f"{letter:<7} {value:>10.4f} {probability:>13.4f} {published:>11.4f} {delta:>+9.4f}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
