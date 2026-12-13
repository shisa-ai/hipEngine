"""Undo records for provisional target KV and convolution writes."""

from contextlib import ExitStack

from hipengine.core.hip import HipMemcpyKind
from hipengine.core.memory import free, malloc


class Inkling2UndoJournal:
    def __init__(self):
        self.records = []
        self.allocations = ExitStack()

    def before(self, position, restore, *args):
        self.records.append((position, restore, args, None))

    def block(self, position, rows, restore):
        """On rejection, tell the block owner how many input rows to retain."""
        self.records.append((position + rows - 1, restore, (), position))

    def host(self, position, array):
        self.before(position, self._restore_array, array, array.copy())

    @staticmethod
    def _restore_array(array, saved):
        array[...] = saved

    def snapshot(self, runtime, dst, size):
        saved = malloc(size, runtime=runtime)
        self.allocations.callback(free, saved, runtime=runtime)
        runtime.memcpy(saved.ptr, dst, size, HipMemcpyKind.DEVICE_TO_DEVICE)
        return saved

    def device(self, position, runtime, dst, size):
        saved = self.snapshot(runtime, dst, size)
        self.before(position, runtime.memcpy, dst, saved.ptr, size, HipMemcpyKind.DEVICE_TO_DEVICE)

    def finish(self, first_rejected):
        try:
            for position, restore, args, start in reversed(self.records):
                if position >= first_rejected:
                    if start is None:
                        restore(*args)
                    else:
                        restore(max(0, first_rejected - start))
        finally:
            self.records.clear()
            self.allocations.close()
