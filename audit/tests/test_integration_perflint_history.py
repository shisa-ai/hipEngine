"""Historical references are checked against Git, not believed from prose."""
import hashlib
import json
from pathlib import Path
import subprocess

import pytest

from audit.hipaudit.perflint.history import verify_history

ROOT = Path(__file__).resolve().parents[2]


def test_reference_hash_and_fragment_mismatch_is_visible(tmp_path):
    root = tmp_path / 'repo'; root.mkdir()
    path = 'owner.py'; text = 'value = 1\n'
    (root / path).write_text(text)
    subprocess.run(['git','init','-q',str(root)],check=True)
    subprocess.run(['git','add',path],cwd=root,check=True)
    subprocess.run(['git','-c','user.name=Fixture','-c','user.email=fixture@example.invalid','commit','-qm','fixture'],cwd=root,check=True)
    revision = subprocess.check_output(['git','rev-parse','HEAD'],cwd=root).decode().strip()
    packet = {'schema_version':1,'kind':'perflint_history_seeds','incidents':[
        {'id':'fixture','verification_scope':'source only','detector_coverage':'none','unknown':{},
         'references':[{'revision':revision,'path':path,'contains':['value = 1'],
                        'sha256':hashlib.sha256(text.encode()).hexdigest()}]}]}
    catalog=tmp_path/'catalog.json'; catalog.write_text(json.dumps(packet))
    assert verify_history(root,catalog)['status']=='observed'
    packet['incidents'][0]['references'][0]['sha256']='0'*64
    catalog.write_text(json.dumps(packet))
    report=verify_history(root,catalog)
    assert report['status']=='partial'
    assert report['incidents'][0]['references'][0]['status']=='mismatch'
    ref = packet['incidents'][0]['references'][0]
    ref['sha256'] = hashlib.sha256(text.encode()).hexdigest()
    ref['contains'] = ['value = 2']
    catalog.write_text(json.dumps(packet))
    assert verify_history(root, catalog)['incidents'][0]['references'][0]['status'] == 'mismatch'
    ref['revision'] = '0' * 40
    catalog.write_text(json.dumps(packet))
    assert verify_history(root, catalog)['incidents'][0]['references'][0]['status'] == 'unavailable'


@pytest.mark.parametrize('incidents', [[], [{'id': 'empty', 'references': []}]])
def test_empty_evidence_is_not_observed(tmp_path, incidents):
    catalog = tmp_path / 'catalog.json'
    catalog.write_text(json.dumps({'schema_version': 1, 'kind': 'perflint_history_seeds',
                                   'incidents': incidents}))
    with pytest.raises(ValueError, match='nonempty'):
        verify_history(tmp_path, catalog)


@pytest.mark.parametrize('field,value', [
    ('revision', 'HEAD'), ('path', '../outside.py'), ('path', '/outside.py'),
    ('sha256', 'not-a-hash'), ('contains', []), ('contains', ['']),
])
def test_malformed_reference_is_rejected_before_git(tmp_path, monkeypatch, field, value):
    ref = {'revision': 'a' * 40, 'path': 'owner.py', 'contains': ['value'], 'sha256': 'b' * 64}
    ref[field] = value
    catalog = tmp_path / 'catalog.json'
    catalog.write_text(json.dumps({'schema_version': 1, 'kind': 'perflint_history_seeds',
                                   'incidents': [{'id': 'fixture', 'references': [ref]}]}))
    def no_git(*args, **kwargs):
        pytest.fail('malformed input reached Git')
    monkeypatch.setattr(subprocess, 'run', no_git)
    with pytest.raises(ValueError):
        verify_history(tmp_path, catalog)


def test_curated_references_are_inspectable_without_checkout_or_gpu():
    result = verify_history(ROOT, ROOT/'audit/fixtures/perflint/history-seeds.json')
    assert len(result['incidents']) == 3
    # Shallow CI clones may not have historical objects. Missing is unavailable,
    # never mismatch and never a product failure; full-history local run checks all.
    for incident in result['incidents']:
        assert all(ref['status'] in {'observed','unavailable'} for ref in incident['references'])
    assert not result['eligible_for_performance_claim']


def test_history_cli_works_without_gpu():
    result=subprocess.run(['python3',str(ROOT/'audit/audit.py'),'perflint','history',
                           '--root',str(ROOT),'--format','json'],capture_output=True,text=True)
    assert result.returncode==0,result.stderr
    assert json.loads(result.stdout)['kind']=='perflint_history_verification'
