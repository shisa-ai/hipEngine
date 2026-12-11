"""Check the Hy4 host-attention stage profile against a matched control run."""
import argparse
import json
from pathlib import Path

STAGES = {'scores_and_scale', 'probabilities', 'value_projection', 'normalization'}


def verify(control, split, previous):
    assert control['case'] == split['case'] == previous['case']
    assert control['ids'] == split['ids'] == previous['ids'] and len(split['ids']) == 9
    assert control['phases'].keys() == split['phases'].keys() == previous['phases'].keys() == {'prefill', 'decode'}
    summary = {}
    for phase in ('prefill', 'decode'):
        a, b, c = (run['phases'][phase] for run in (control, split, previous))
        assert a['copies'] == b['copies'] == c['copies']
        assert {name: stat['calls'] for name, stat in a['ops'].items()} == {
            name: stat['calls'] for name, stat in b['ops'].items()}
        parent, observed = (data['ops']['mla_attend'] for data in (a, b))
        assert parent['calls'] == observed['calls'] == c['ops']['mla_attend']['calls']
        stages = b['mla_stages']
        assert stages.keys() == STAGES
        assert all(stage['calls'] == observed['calls'] and stage['ns'] > 0 for stage in stages.values())
        total = sum(stage['ns'] for stage in stages.values())
        residual = b['mla_unattributed_ns']
        assert residual >= 0 and total + residual == observed['ns']
        assert 0 < parent['ns'] <= a['wall_ns'] and 0 < observed['ns'] <= b['wall_ns']
        summary[phase] = dict(calls=observed['calls'], control_wall_ns=a['wall_ns'], split_wall_ns=b['wall_ns'],
                              control_attention_ns=parent['ns'], split_attention_ns=observed['ns'],
                              stages_ns={name: stat['ns'] for name, stat in stages.items()},
                              stage_shares={name: stat['ns'] / total for name, stat in stages.items()},
                              unattributed_ns=residual)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('control', 'split', 'previous'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    control, split, previous = (json.loads(path.read_bytes()) for path in vars(args).values())
    print(json.dumps(verify(control, split, previous['host_operators']), indent=2, allow_nan=False))
