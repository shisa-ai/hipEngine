"""Build side-effect attempts are scoped, thread-local, and restored on errors."""
from types import SimpleNamespace

import pytest

from audit.hipaudit.perflint.build_activity import BuildActivity


def test_build_activity_counts_only_active_owner_windows():
    calls = []
    process = SimpleNamespace(run=lambda *a, **kw: calls.append(a))
    ctypes = SimpleNamespace(CDLL=lambda name: name)
    owner = SimpleNamespace(subprocess=process, ctypes=ctypes)
    with BuildActivity(owner) as activity:
        owner.subprocess.run('cold')
        with activity.window('decode'):
            owner.subprocess.run('compiler')
            assert owner.ctypes.CDLL('library') == 'library'
        with activity.window('prefill'):
            pass
        assert activity.counts['decode']['build.compiler_process_attempts'] == 1
        assert activity.counts['decode']['build.library_load_attempts'] == 1
        assert activity.counts['prefill']['build.library_load_attempts'] == 0
        assert owner.subprocess is not process
    assert owner.subprocess is process and owner.ctypes is ctypes


def test_actual_build_owner_loader_attempts_and_global_identity(tmp_path):
    import ctypes
    import subprocess
    from hipengine.core import build

    global_load, global_run = ctypes.CDLL, subprocess.run
    with BuildActivity(build) as activity:
        with activity.window('decode'):
            handle = build.ctypes.CDLL(None)
            assert handle is not None
            with pytest.raises(OSError):
                build.ctypes.CDLL(str(tmp_path / 'absent-library.so'))
        assert activity.counts['decode']['build.library_load_attempts'] == 2
        assert activity.counts['decode']['build.compiler_process_attempts'] == 0
        assert ctypes.CDLL is global_load and subprocess.run is global_run
    assert build.ctypes is ctypes and build.subprocess is subprocess


def test_unrelated_thread_is_not_attributed_to_active_window():
    from concurrent.futures import ThreadPoolExecutor
    owner = SimpleNamespace(subprocess=SimpleNamespace(run=lambda: None),
                            ctypes=SimpleNamespace(CDLL=lambda name: name))
    with BuildActivity(owner) as activity, ThreadPoolExecutor(max_workers=1) as pool:
        with activity.window('decode'):
            assert pool.submit(owner.ctypes.CDLL, 'other-thread').result() == 'other-thread'
            owner.ctypes.CDLL('owner-thread')
        assert activity.counts['decode']['build.library_load_attempts'] == 1
        with activity.window('prefill'):
            with activity.window('decode'):
                owner.ctypes.CDLL('nested')
            owner.ctypes.CDLL('restored')
        assert activity.counts['decode']['build.library_load_attempts'] == 2
        assert activity.counts['prefill']['build.library_load_attempts'] == 1


def test_build_activity_restores_on_failed_load_and_rejects_nested_install():
    def fail(name):
        raise OSError(name)
    owner = SimpleNamespace(subprocess=SimpleNamespace(run=lambda: None), ctypes=SimpleNamespace(CDLL=fail))
    original = owner.ctypes
    activity = BuildActivity(owner)
    with pytest.raises(OSError):
        with activity:
            with pytest.raises(RuntimeError):
                with BuildActivity(owner):
                    pass
            with activity.window('decode'):
                owner.ctypes.CDLL('bad')
    assert owner.ctypes is original
    assert activity.counts['decode']['build.library_load_attempts'] == 1
