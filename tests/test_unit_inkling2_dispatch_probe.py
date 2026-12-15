import pytest

from scripts import inkling2_dispatch_probe as probe


@pytest.mark.parametrize('arch', ['gfx1100', 'gfx1151'])
def test_probe_uses_one_arch_for_compilation_and_submission(monkeypatch, arch):
    monkeypatch.setenv('HIPENGINE_PROBE_ARCH', arch)
    assert probe._probe_target() == ('hip_' + arch, arch)


def test_probe_rejects_unknown_arch(monkeypatch):
    monkeypatch.setenv('HIPENGINE_PROBE_ARCH', 'not-a-gpu')
    with pytest.raises(ValueError, match='unsupported HIP backend'):
        probe._probe_target()
