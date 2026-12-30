"""The Muse diagnostic must describe the generator it actually timed."""
import json
from types import SimpleNamespace


def test_bench_uses_resolved_provider_and_device(monkeypatch, tmp_path):
    import hipengine
    from hipengine.benchmark import provenance
    from scripts import muse_glimmer_dflash_bench as bench

    class Counters:
        def __init__(self):
            self.proposed = self.accepted = self.committed = self.target_forwards = 2
            self.draft_forwards = self.lookup_forwards = self.lookup_accepted = 1

    class Model:
        resolved_backend = 'hip_gfx1100'
        resolved_quant = 'fractional_q4'
        resolved_execution_profile = None

        def __init__(self, **kwargs):
            assert kwargs['speculative_candidate_budget'] is None
            gen = SimpleNamespace(last_prefill_seconds=0.2, last_decode_seconds=1.0)
            gen._speculative_provider = SimpleNamespace(
                counters=Counters(), candidate_budget=7, adaptive_depth=True, chooses_depth=False,
                last_prefill_seconds=0.3, last_decode_seconds=0.5, target=gen,
            )
            self._text_generator = gen

        def generate_detailed(self, prompts, sampling_params):
            return [SimpleNamespace(prompt_tokens=8, generated_token_ids=(1, 2, 3))]

        generate_speculative_detailed = generate_detailed

        def close(self):
            calls.append('closed')

    calls = []
    monkeypatch.setattr(hipengine, 'LLM', Model)
    monkeypatch.setattr(provenance, 'collect_artifact_provenance',
                        lambda **kw: dict(device_name='W7900', **{k: kw[k] for k in ('resolved_backend', 'kv_dtype', 'quant')}))
    out = tmp_path / 'results.json'
    assert bench.main(['--model', 'packed', '--draft', 'assistant', '--max-prompts', '1',
                       '--output', str(out)]) == 0
    report = json.loads(out.read_text())
    assert report['candidate_budget'] == 7
    assert report['adaptive_depth'] is False
    assert report['provenance']['quant'] == 'fractional_q4'
    assert report['provenance']['kv_dtype'] == 'bf16'
    assert report['provenance']['resolved_backend'] == 'hip_gfx1100'
    assert 'W7900' in report['hardware']
    assert report['beats_gate_b'] is None
    assert report['rows'][0]['lookup_forwards'] == 1
    assert report['dflash_summary']['transition_normalized_tok_s'] == 4
    assert calls == ['closed']
