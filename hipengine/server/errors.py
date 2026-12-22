"""HTTP error raised by request handling and rendered as an OpenAI error body.

Depends only on the standard library so any server module can refuse a request.
"""

from __future__ import annotations

from collections.abc import Mapping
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
