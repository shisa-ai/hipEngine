"""Host-only checks for the Laguna long-attention drift report."""

import numpy as np
import pytest

from scripts import laguna_long_attention_quality as screen


def test_legacy_misses_do_not_override_lifecycle():
    logits = np.array([100., 0.])
    drift = screen._distribution_metrics(logits, logits[::-1])
    result = screen._screen_summary([drift], lifecycle_ok=True)
    assert result["status"] == "screen" and not result["promotion_qualified"]
    assert set(result["legacy_failures"]) == {"max_kl_divergence", "top1_agreement"}
    assert screen._screen_summary([drift], lifecycle_ok=False)["status"] == "failed"
    same = screen._distribution_metrics(logits, logits)
    assert not screen._screen_summary([same], lifecycle_ok=True)["legacy_failures"]
    bad = screen._distribution_metrics(logits, np.array([0., np.nan]))
    assert screen._screen_summary([bad], lifecycle_ok=True)["status"] == "failed"
    with pytest.raises(ValueError):
        screen._distribution_metrics(logits, np.zeros(1))
