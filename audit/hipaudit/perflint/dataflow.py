"""Analyze declared operation dependencies; never infer dataflow from symbols."""
import json

from .rules import finding


def dataflow_report(record):
    result = {'schema_version': 1, 'kind': 'perflint_dataflow', 'status': 'unknown',
              'findings': [], 'eligible_for_performance_claim': False,
              'limitations': ['Dependencies, value generations and side effects are supplied analysis inputs, not automatically observed.',
                              'An ordered predecessor is not proof of the longest wall-time path or removable synchronization.']}
    try:
        if record['schema_version'] != 1:
            raise ValueError('unsupported schema')
        nodes = record['nodes']
        if not isinstance(nodes, list):
            raise ValueError('nodes must be a list')
        def names(value):
            if not isinstance(value, list) or any(not isinstance(v, str) or not v for v in value):
                raise ValueError('value and dependency IDs must be nonempty strings in lists')
            if len(set(value)) != len(value):
                raise ValueError('duplicate value or dependency ID')
            return set(value)
        external, required = names(record['external_values']), names(record['required_values'])
        ids, producers = {}, {}
        for node in nodes:
            for field in ('id', 'operation', 'inputs', 'outputs', 'after', 'parameters', 'side_effects'):
                if field not in node:
                    raise ValueError(f'missing node {field}')
            for field in ('inputs', 'outputs', 'after'):
                names(node[field])
            if not isinstance(node['id'], str) or not node['id']:
                raise ValueError('node ID must be a nonempty string')
            if not isinstance(node['parameters'], dict) or not isinstance(node['operation'], str) or not node['operation']:
                raise ValueError('operation and parameters required')
            if node['id'] in ids:
                raise ValueError('duplicate node ID')
            ids[node['id']] = node
            for value in node['outputs']:
                if value in producers or value in external:
                    raise ValueError('value generations must have unique producers')
                producers[value] = node['id']
        if not required or not required <= (external | producers.keys()):
            raise ValueError('required output unavailable')
        predecessors = {}
        for node in nodes:
            if not set(node['inputs']) <= (external | producers.keys()):
                raise ValueError('input generation unavailable')
            deps = set(node['after']) | {producers[v] for v in node['inputs'] if v in producers}
            if not deps <= ids.keys():
                raise ValueError('dependency unavailable')
            predecessors[node['id']] = deps
        ancestors, pending = {}, set(ids)
        while pending:
            ready = [key for key in pending if predecessors[key] <= ancestors.keys()]
            if not ready:
                raise ValueError('cyclic dependency graph')
            for key in ready:
                ancestors[key] = set(predecessors[key])
                for dep in predecessors[key]:
                    ancestors[key].update(ancestors[dep])
                pending.remove(key)
        ordered_before_output = set()
        for value in required:
            if value in producers:
                ordered_before_output.update(ancestors[producers[value]])
        consumed = required | {v for node in nodes for v in node['inputs']}
        signatures = {}
        for node in nodes:
            signature = json.dumps([node['operation'], node['parameters'], node['inputs']], sort_keys=True, allow_nan=False)
            signatures.setdefault(signature, []).append(node)
        for group in signatures.values():
            if len(group) < 2:
                continue
            for node in group:
                if (node['side_effects'] is False and node['outputs']
                        and not set(node['outputs']) & consumed
                        and node['id'] in ordered_before_output
                        and any(other['id'] != node['id'] and other['side_effects'] is False
                                and set(other['outputs']) & consumed for other in group)):
                    result['findings'].append(finding('PERF029',
                        'Repeated pure operation has unused outputs and is ordered before required output work; inspect dependency evidence before removal.',
                        {'node': node['id'], 'operation': node['operation'], 'inputs': node['inputs']}, confidence='heuristic'))
        result['status'] = 'observed'
    except (KeyError, TypeError, ValueError) as exc:
        result.update(reason=str(exc), findings=[])
    return result
