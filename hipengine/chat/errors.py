"""Errors a model-owned chat renderer raises for client-correctable input."""

from __future__ import annotations


class ChatRequestError(ValueError):
    """The request cannot be rendered as given; ``param`` names the field.

    The server maps it to HTTP 400. Renderers raise it only for input the
    client can fix (an unsupported control value, a malformed transcript), not
    for their own defects.
    """

    def __init__(self, message: str, *, param: str | None = None) -> None:
        super().__init__(message)
        self.param = param
