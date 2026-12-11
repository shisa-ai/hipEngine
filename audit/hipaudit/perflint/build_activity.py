"""Explicit diagnostic counters at the existing build owner's side effects.

Module-local proxies leave global subprocess/ctypes and normal inference alone.
Counts cover this owner only; attempts are not successful compiler completions.
"""
from collections import defaultdict
from contextlib import AbstractContextManager, contextmanager
from threading import local


class _Proxy:
    def __init__(self, original, name, wrapped):
        self.original, self.name, self.wrapped = original, name, wrapped

    def __getattr__(self, name):
        return self.wrapped if name == self.name else getattr(self.original, name)


class BuildActivity(AbstractContextManager):
    def __init__(self, owner):
        self.owner = owner
        self.counts = defaultdict(lambda: defaultdict(int))
        self.phase = local()
        self.originals = None

    @contextmanager
    def window(self, phase):
        previous = getattr(self.phase, 'value', None)
        self.phase.value = phase
        # Initialize explicit zero counts even when the cache avoids side effects.
        for metric in ('build.compiler_process_attempts', 'build.library_load_attempts'):
            self.counts[phase][metric] += 0
        try:
            yield
        finally:
            self.phase.value = previous

    def _count(self, metric):
        phase = getattr(self.phase, 'value', None)
        if phase is not None:
            self.counts[phase][metric] += 1

    def __enter__(self):
        if self.originals is not None:
            raise RuntimeError('build activity context already installed')
        process, ctypes = self.owner.subprocess, self.owner.ctypes
        if isinstance(process, _Proxy) or isinstance(ctypes, _Proxy):
            raise RuntimeError('build owner already instrumented')

        def run(*args, **kwargs):
            # Includes compiler-version probes: do not call this compilation count.
            self._count('build.compiler_process_attempts')
            return process.run(*args, **kwargs)

        def load(*args, **kwargs):
            self._count('build.library_load_attempts')
            return ctypes.CDLL(*args, **kwargs)

        self.originals = process, ctypes
        self.owner.subprocess = _Proxy(process, 'run', run)
        self.owner.ctypes = _Proxy(ctypes, 'CDLL', load)
        return self

    def __exit__(self, *exc):
        if self.originals is not None:
            self.owner.subprocess, self.owner.ctypes = self.originals
            self.originals = None
