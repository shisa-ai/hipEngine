"""How a request is refused: as an HTTP error, or as a typed refusal of speculation.

Depends only on the standard library so any server module can refuse a request.
"""

from __future__ import annotations

from collections.abc import Mapping
from enum import Enum
from typing import Any


class OpenAIHTTPError(Exception):
    """Exception converted to an OpenAI-style error JSON body."""

    def __init__(
        self,
        status_code: int,
        message: str,
        *,
        error_type: str = "invalid_request_error",
        code: str | None = None,
        param: str | None = None,
        finish_details: Mapping[str, Any] | None = None,
        extra: Mapping[str, Any] | None = None,
        headers: Mapping[str, str] | None = None,
    ):
        self.status_code = status_code
        self.message = message
        self.error_type = error_type
        self.code = code
        self.param = param
        self.finish_details = None if finish_details is None else dict(finish_details)
        self.extra = {} if extra is None else dict(extra)
        self.headers = {} if headers is None else dict(headers)
        super().__init__(message)


class SpeculationRefusal(str, Enum):
    # No plan, provider or model here can do it.
    UNSUPPORTED = "unsupported"
    # The planner turned down this many rows. Fewer may still be admitted.
    WIDTH_NOT_ADMITTED = "width_not_admitted"
    # It could run, but is switched off until the server restarts.
    UNAVAILABLE = "unavailable"


class SpeculationRefused(Exception):
    """Speculation the client asked for by name cannot run.

    The server boundary turns this into an HTTP error. Code in between decides
    on ``refusal``, never on a status code.
    """

    def __init__(
        self,
        refusal: SpeculationRefusal,
        message: str,
        *,
        param: str = "speculative_mtp",
        detail: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.refusal = refusal
        self.param = param
        self.detail = None if detail is None else dict(detail)

    @property
    def fewer_rows_may_run(self) -> bool:
        return self.refusal is SpeculationRefusal.WIDTH_NOT_ADMITTED
