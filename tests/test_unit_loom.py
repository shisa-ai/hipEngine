"""Loom build identity and HIP module ownership without a compiler or GPU."""
import ctypes as ct
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from hipengine.core.loom import LoomKernel, compile_loom


def test_compiler_discovery(tmp_path, monkeypatch):
    import sysconfig
    from hipengine.core.loom import find_loom_compiler

    scripts = tmp_path / 'scripts'
    scripts.mkdir()
    monkeypatch.setattr(sysconfig, 'get_path', lambda key: str(scripts))
    monkeypatch.setenv('PATH', str(tmp_path))
    assert find_loom_compiler() is None
    local = scripts / 'loom-compile'
    local.touch()
    assert find_loom_compiler() is None
    local.chmod(0o755)
    assert find_loom_compiler() == str(local)
    override = tmp_path / 'loom-compile'
    override.touch(mode=0o755)
    assert find_loom_compiler() == str(override)
    assert find_loom_compiler(tmp_path / 'missing') is None


def test_build_key_and_cache_only(tmp_path, monkeypatch):
    compiler = tmp_path / 'loom-compile'
    compiler.write_bytes(b'compiler')
    compiler.chmod(0o755)
    lib = tmp_path / 'libloomc.so'
    lib.write_bytes(b'v1')
    calls = []

    def run(cmd, **kwargs):
        from pathlib import Path
        calls.append(cmd)
        assert '--format=amdgpu-hsaco' in cmd
        output = next(arg.split('=', 1)[1] for arg in cmd if arg.startswith('--output='))
        Path(output).write_bytes(b'\x7fELFdata')

    monkeypatch.setattr('hipengine.core.loom.subprocess.run', run)
    monkeypatch.delenv('HIPENGINE_REQUIRE_CACHED_BUILD', raising=False)

    def build(source='source', arch='gfx1100', root='test', **config):
        return compile_loom(source, arch=arch, root=root, config=config,
                            compiler=compiler, cache_root=tmp_path)

    path = build(a=1, b=2)
    assert build(b=2, a=1) == path and len(calls) == 1
    assert len({path, build('other'), build(arch='gfx1151'), build(root='other'),
                build(), build(a=2, b=2)}) == 6
    lib.write_bytes(b'v2')
    assert build(a=1, b=2) != path
    monkeypatch.setenv('HIPENGINE_REQUIRE_CACHED_BUILD', '1')
    assert build(a=1, b=2).is_file()
    with pytest.raises(FileNotFoundError, match='cached'):
        build('new')
    assert len(calls) == 7


@pytest.mark.parametrize('backend, arch', [('hip_gfx1100', 'gfx1100'), ('hip_gfx1151', 'gfx1151')])
def test_exact_variant_and_target(monkeypatch, backend, arch):
    from hipengine.kernels.hip_gfx1100.convert.loom_cast import BF16_TO_F32, loom_bf16_to_f32
    from hipengine.kernels.hip_gfx1151 import register_gfx1151_kernels
    from hipengine.kernels.registry import KernelKey, is_registered, resolve

    register_gfx1151_kernels()
    op = dict(backend=backend, layer='cast_bf16_to_f32', quant='fp32')
    assert is_registered(KernelKey(**op, variant='loom'))
    assert resolve(**op, variant='loom') is loom_bf16_to_f32
    assert resolve(**op) is not loom_bf16_to_f32
    build = Mock(return_value='test.hsaco')
    monkeypatch.setattr('hipengine.kernels.loom.compile_loom', build)
    rt = SimpleNamespace(library=Mock(), check=Mock())
    with BF16_TO_F32.prepare(backend, runtime=rt) as module:
        assert build.call_args.kwargs['arch'] == arch
        assert 'kernel.def' in build.call_args.args[0]
        with pytest.raises(TypeError):
            BF16_TO_F32.launch(module, ct.Structure, grid=(1, 1, 1))
        with pytest.raises(ValueError):
            loom_bf16_to_f32(123, 456, 0, library=module)
        with pytest.raises(ValueError):
            loom_bf16_to_f32(123, 456, 1)
        rt.library.hipModuleLaunchKernel.assert_not_called()
    with pytest.raises(ValueError, match='HIP backend'):
        BF16_TO_F32.prepare('cpu_reference')


def test_module_artifact_registration_tracks_function_handle():
    from hipengine.core.module_kernels import module_kernel

    lib = Mock()
    rt = SimpleNamespace(library=lib, check=Mock())

    def get_function(handle, module, name):
        handle._obj.value = 0x123456

    lib.hipModuleGetFunction.side_effect = get_function
    kernel = LoomKernel('kernel.hsaco', 'test', runtime=rt)
    assert module_kernel(0x123456) == ('test', Path('kernel.hsaco'))
    kernel.close()
    assert module_kernel(0x123456) is None


def test_module_cleanup_and_capture_stream(monkeypatch):
    lib = Mock()
    from hipengine.core.gpu_stall import StallGuard

    guard = StallGuard(remap=lambda: 1)
    rt = SimpleNamespace(library=lib, check=Mock(), stall_guard=guard)
    rt.check.side_effect = [None, RuntimeError('missing symbol'), None]
    with pytest.raises(RuntimeError, match='missing symbol'):
        LoomKernel('kernel.hsaco', 'missing', runtime=rt)
    lib.hipModuleUnload.assert_called_once()
    rt.check.side_effect = None
    monkeypatch.setattr('hipengine.core.loom.capture_stream', lambda: 77)
    with LoomKernel('kernel.hsaco', 'test', runtime=rt) as kernel:
        args = ct.c_uint64(123)
        with pytest.raises(ValueError, match='dimensions'):
            kernel.launch(args, grid=(0, 1, 1), block=(64, 1, 1))
        kernel.launch(args, grid=(2, 1, 1), block=(64, 1, 1))
        assert lib.hipModuleLaunchKernel.call_args.args[8].value == 77
        kernel.launch(args, grid=(2, 1, 1), block=(64, 1, 1), stream=88)
        assert lib.hipModuleLaunchKernel.call_args.args[8].value == 88
    kernel.close()
    assert guard.finished == 2
    assert lib.hipModuleUnload.call_count == 2
    with pytest.raises(RuntimeError, match='closed'):
        kernel.launch(args, grid=(1, 1, 1), block=(64, 1, 1))
