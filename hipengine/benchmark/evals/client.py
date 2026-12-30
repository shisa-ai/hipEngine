"""One blocking ``/v1/chat/completions`` request over the standard library."""

from __future__ import annotations

from collections.abc import Mapping
import json
import time
from typing import Any
from urllib import error, parse, request

from hipengine.benchmark.evals.types import EvalError, Reply, ToolCall


class RequestFailed(RuntimeError):
    """The server broke or was unreachable. The item can be tried again."""


class RequestRefused(RuntimeError):
    """The server will not serve this request. Trying again changes nothing."""


class ChatClient:
    """Any OpenAI-compatible server: hipEngine, llama.cpp, Gufo."""

    def __init__(self, base_url: str, *, api_key: str | None = None, timeout_s: float = 1800.0):
        self.root = base_url.rstrip("/").removesuffix("/v1")
        self._headers = {"Content-Type": "application/json"}
        if api_key:
            self._headers["Authorization"] = f"Bearer {api_key}"
        self._timeout_s = timeout_s

    @property
    def is_local(self) -> bool:
        return parse.urlsplit(self.root).hostname in ("127.0.0.1", "localhost", "::1")

    def _open(self, path: str, body: Mapping[str, Any] | None = None) -> Any:
        data = None if body is None else json.dumps(body).encode()
        with request.urlopen(request.Request(self.root + path, data=data, headers=self._headers),
                             timeout=self._timeout_s) as response:
            return json.loads(response.read())

    def chat(self, body: Mapping[str, Any]) -> Reply:
        started = time.perf_counter()
        try:
            payload = self._open("/v1/chat/completions", body)
            return _reply(payload, time.perf_counter() - started)
        except error.HTTPError as exc:
            text = exc.read().decode(errors="replace")[:1000]
            if 400 <= exc.code < 500 and exc.code not in (408, 429):
                raise RequestRefused(f"HTTP {exc.code}: {text}") from exc
            raise RequestFailed(f"HTTP {exc.code}: {text}") from exc
        except (OSError, ValueError, LookupError, TypeError, AttributeError) as exc:
            raise RequestFailed(f"{type(exc).__name__}: {exc}") from exc

    def identity(self) -> dict[str, Any]:
        """What the server says it is running, as far as it says so."""

        for path, keys in (("/v1/hipengine/capabilities", ("model", "context", "cache", "effective_env")),
                           ("/props", ("model_path", "build_info", "total_slots")),
                           ("/v1/models", ("data",))):
            try:
                payload = self._open(path)
            except (error.HTTPError, ValueError):
                continue
            except OSError as exc:
                raise EvalError(f"cannot reach {self.root}: {exc}") from exc
            if isinstance(payload, dict):
                return {"source": path, **{key: payload[key] for key in keys if key in payload}}
        return {"source": None}


def _reply(payload: Mapping[str, Any], seconds: float) -> Reply:
    choice = payload["choices"][0]
    message = choice["message"]
    usage = payload.get("usage") or {}
    prompt, completion = (usage.get(f"{name}_tokens_details") or {} for name in ("prompt", "completion"))
    calls = tuple(ToolCall(call["function"]["name"], call["function"]["arguments"])
                  for call in message.get("tool_calls") or ())
    return Reply(content=message.get("content") or "", reasoning=message.get("reasoning_content") or "",
                 tool_calls=calls, finish_reason=choice.get("finish_reason") or "",
                 prompt_tokens=int(usage.get("prompt_tokens", 0)),
                 cached_tokens=int(prompt.get("cached_tokens") or 0),
                 completion_tokens=int(usage.get("completion_tokens", 0)),
                 accepted_draft_tokens=int(completion.get("accepted_prediction_tokens") or 0), seconds=seconds)
