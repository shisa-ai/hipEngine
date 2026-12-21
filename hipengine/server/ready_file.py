"""Atomic ready-file signaling for process supervisors.

A supervisor that waits for a path instead of polling HTTP needs the file to
appear only after the server has completed its required startup work, and only
once it is complete.  Publication writes a sibling temporary file, flushes it
and atomically renames it into place; a stale file from an earlier process is
removed at startup and shutdown.
"""

from __future__ import annotations

import os
from pathlib import Path
import uuid


def clear_ready_file(path: str | os.PathLike[str] | None) -> None:
    """Remove a ready file if one exists, ignoring an absent path."""

    if path is None:
        return
    try:
        os.unlink(os.fspath(path))
    except FileNotFoundError:
        return


def publish_ready_file(path: str | os.PathLike[str] | None) -> None:
    """Atomically publish ``path`` as a complete ready signal.

    The temporary file lives beside the target so ``os.replace`` is atomic on
    the same filesystem.  Parent directories are created when missing; a
    permission or I/O failure propagates so startup can fail loudly instead of
    leaving a supervisor waiting forever.
    """

    if path is None:
        return
    target = Path(path)
    if target.parent != Path(""):
        target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(
        f".{target.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
    )
    fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(b"ready\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, target)
        try:
            directory_fd = os.open(target.parent, os.O_RDONLY)
        except OSError:
            directory_fd = -1
        if directory_fd >= 0:
            try:
                os.fsync(directory_fd)
            except OSError:
                pass
            finally:
                os.close(directory_fd)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise
