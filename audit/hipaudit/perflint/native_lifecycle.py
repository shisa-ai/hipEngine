"""Scoped successful runtime-handle accounting; not driver-wide ownership."""
from contextlib import contextmanager, ExitStack
from unittest.mock import patch
import threading

_lock = threading.Lock()


@contextmanager
def observe_handles(runtime_class):
    if not _lock.acquire(blocking=False):
        raise RuntimeError('native lifecycle capture already active')
    live = {kind: set() for kind in ('stream', 'event')}
    counts = {kind: {'created': 0, 'destroyed': 0, 'unmatched_destroy': 0}
              for kind in live}
    mutex = threading.Lock()

    def snapshot():
        with mutex:
            return {kind: {**counts[kind], 'live': len(handles)} for kind, handles in live.items()}

    def wrap(original, kind, create):
        def call(self, *args, **kwargs):
            result = original(self, *args, **kwargs)
            handle = result if create else (args[0] if args else kwargs[kind])
            with mutex:
                if create:
                    counts[kind]['created'] += 1
                    live[kind].add(handle)
                else:
                    counts[kind]['destroyed'] += 1
                    if handle not in live[kind]:
                        counts[kind]['unmatched_destroy'] += 1
                    live[kind].discard(handle)
            return result
        return call

    try:
        with ExitStack() as stack:
            for kind in live:
                for action in ('create', 'destroy'):
                    name = f'{kind}_{action}'
                    stack.enter_context(patch.object(runtime_class, name,
                        wrap(getattr(runtime_class, name), kind, action == 'create')))
            yield snapshot
    finally:
        _lock.release()
