"""Verify scalar-header replay against the saved decode operands and both GPU traces."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import re

from verify_wavecol_decode_header_screen import verify


def instructions(path, stem):
    symbol = rf'_ZN[^\s:]*{stem}ILb1E[^\s:]*'
    (_, body), = re.findall(rf'^({symbol}):[^\n]*\n(.*?)^\s*\.size\s+\1,', path.read_text(), re.M | re.S)
    return dict(Counter(re.findall(r'^\s*((?:s_load|global_load|v_readfirstlane)\w*)\s', body, re.M)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('screen', 'traced', 'prompt_reference', 'operand_reference', 'trace', 'vector_isa', 'uniform_isa'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    screen, traced, prompts, saved = (json.loads(p.read_bytes()) for p in
                                      (args.screen, args.traced, args.prompt_reference, args.operand_reference))
    fields = ('case', 'position', 'layer', 'role', 'x_rows', 'rows', 'k', 'n', 'output_sha256')
    expected = {tuple(r[f] for f in fields) for r in saved['screen']['rows']}
    assert len(expected) == 36
    assert {tuple(r[f] for f in fields) for r in screen['rows']} == expected
    stems = ('gguf_q4_k_selected_wavecol_f32_kernel', 'gguf_q4_k_selected_wavecol_uniform_decode_f32_kernel')
    arms = ('vector', 'uniform')
    with args.trace.open(newline='') as f:
        rows = list(csv.DictReader(f))
    result = verify(screen, traced, prompts, rows, arms=arms, kernels=tuple(s + '<true>(' for s in stems),
                    production_steps=2)
    assert sum(stems[0] + '<false>(' in r['Kernel_Name'] for r in rows) == 246
    result['instruction_counts'] = {a: instructions(p, s) for a, p, s in
                                    zip(arms, (args.vector_isa, args.uniform_isa), stems, strict=True)}
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
