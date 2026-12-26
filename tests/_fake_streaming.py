"""Streaming for fake tokenizers that only define ``decode``."""

from types import SimpleNamespace


class StreamsByDecode:
    def incremental_decoder(self, *, skip_special=False):
        seen, sent = [], ""

        def feed(ids, *, final=False):
            nonlocal sent
            seen.extend(ids)
            text = self.decode(seen, skip_special=skip_special)
            if not final:
                text = text.rstrip("\ufffd")  # The next token may complete it.
            delta, sent = text[len(sent):], text
            return delta

        return SimpleNamespace(feed=feed)
