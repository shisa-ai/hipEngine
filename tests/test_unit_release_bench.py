from pathlib import Path

import pytest

from scripts.release_bench import check_libraries, matrix, summarize
from scripts.release_bench_report import verify_pair, check_rows


def test_require_therock_runtime_and_reject_mixed_blas(tmp_path):
    hip = tmp_path / 'lib/libamdhip64.so.7'
    assert check_libraries([hip], tmp_path) == ['lib/libamdhip64.so.7']
    with pytest.raises(ValueError, match='outside'):
        check_libraries([hip, Path('/opt/rocm/lib/librocblas.so.5')], tmp_path)
    with pytest.raises(ValueError, match='libamdhip64'):
        check_libraries([], tmp_path)


def test_release_matrix_distinguishes_quants_and_drafters(tmp_path):
    jobs = matrix(tmp_path, tmp_path / 'int4', tmp_path / 'paro')
    assert jobs['dense'][1] != jobs['denseud'][1]
    assert jobs['packed-dspark'][2] == '--dspark'
    assert jobs['packed-dspark'][1] == jobs['packed'][1]
    assert jobs['gemma-mtp'][:3] == (*jobs['gemma'], '--assistant')
    assert jobs['paro-mtp'][1] == tmp_path / 'paro'
    assert jobs['ornith-mtp'][2] == '--mtp'
    assert jobs['q4_UD-IQ3_XXS-mtp'][1] == jobs['q4_UD-IQ3_XXS'][1] != jobs['q4'][1]
    assert jobs['q4_UD-IQ3_XXS-mtp'][2] == jobs['q4-mtp'][2]
    assert jobs['nemo-mtp'] == (*jobs['nemo'], '--mtp')


def test_release_summary_drops_warmup_and_rejects_incomplete_matrix():
    rows = [dict(category=cat, visit=i, prefill_s=1 if i == -1 else 2,
                 decode_s=4, wall_s=6, prompt=cat, output=cat)
            for i in range(-1, 3) for cat in ('code', 'general_en', 'general_ja', 'mixed_ja_en')]
    check_rows('dense', rows)
    assert summarize(rows)['prefill_tok_s']['max'] == 256
    assert summarize(rows)['decode_tok_s']['median'] == 32
    with pytest.raises(ValueError):
        summarize(rows[:-1])
    with pytest.raises(ValueError, match='draft'):
        check_rows('dense-mtp', rows)
    with pytest.raises(ValueError, match='prompt'):
        verify_pair(rows, [dict(row, prompt='different') for row in rows])
    rows[5]['output'] = 'different'
    with pytest.raises(ValueError, match='repeat'):
        check_rows('dense', rows)
