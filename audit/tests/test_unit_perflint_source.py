"""Changed-source leads use resolved project symbols, not raw spelling pins."""
import subprocess

from audit.hipaudit.perflint.source import analyze_source, diff_report

PATH = "hipengine/runtime/example.py"
IMPORT = "from hipengine.runtime.gguf_linear import launch_gguf_linear as gemv\n"


def ids(source, path=PATH):
    return {f["rule_id"] for f in analyze_source(source, path)["findings"]}


def test_serial_rows_repair_and_legitimate_control():
    assert "PERF003" in ids(IMPORT + "def decode(rows):\n for row in rows:\n  gemv(row)\n")
    assert "PERF003" not in ids(IMPORT + "def decode(rows):\n gemv(rows)\n")
    assert "PERF003" not in ids(IMPORT + "def publish(rows):\n for row in rows:\n  print(row)\n")
    assert not ids(IMPORT + "def cpu_reference(rows):\n for row in rows:\n  gemv(row)\n", "tests/test_unit_example.py")


def test_host_transfer_and_required_output_control():
    imp = "from hipengine.core.memory import copy_device_to_host as readback\n"
    assert "PERF004" in ids(imp + "def decode(x):\n readback(x)\n")
    assert "PERF004" not in ids(imp + "def publish_token(x):\n readback(x)\n")
    assert "PERF004" not in ids(imp + "def decode(x):\n return x\n")


def test_warm_setup_and_cold_control():
    imp = "import ctypes as ffi\n"
    assert "PERF006" in ids(imp + "def step(x):\n return ffi.CDLL(x)\n")
    assert "PERF006" not in ids(imp + "def prepare(x):\n return ffi.CDLL(x)\n")
    assert "PERF006" not in ids("def step(x):\n return x.library\n")


def test_weight_repack_loop_repair_and_legitimate_controls():
    imp = 'from hipengine.quant.gguf_x8 import repack_gguf_q4_k_x8 as pack\n'
    bad = imp + 'def decode(rows, weights):\n for row in rows:\n  pack(weights)\n'
    result = analyze_source(bad, PATH)
    assert 'PERF010' in ids(bad)
    assert all(f['confidence'] == 'heuristic' for f in result['findings'])
    assert 'PERF010' not in ids(imp + 'def prepare(rows, weights):\n for row in rows:\n  pack(weights)\n')
    assert 'PERF010' not in ids(imp + 'def decode(rows, packed):\n for row in rows:\n  use(packed)\n')
    assert 'PERF010' not in ids(imp + 'def decode(rows, pack):\n for row in rows:\n  pack(row)\n')
    assert 'PERF010' not in ids('from hipengine.speculative.packing import pack_speculative_requests as pack\ndef decode(rows):\n for row in rows:\n  pack(row)\n')


def test_architecture_literal_branch_repair_and_backend_controls():
    source = 'def choose(backend):\n if backend == "hip_gfx1151":\n  return special()\n return generic()\n'
    result = analyze_source(source, 'hipengine/dispatch/example.py')
    assert {f['rule_id'] for f in result['findings']} == {'PERF023'}
    assert result['findings'][0]['confidence'] == 'heuristic'
    repair = 'def choose(backend):\n return registry.resolve(backend)\n'
    assert not analyze_source(repair, 'hipengine/dispatch/example.py')['findings']
    assert not analyze_source(source, 'hipengine/kernels/hip_gfx1151/example.py')['findings']
    assert not analyze_source(source, 'tests/test_unit_example.py')['findings']
    assert not analyze_source('ARCH_HELP = "hip_gfx1151"', 'hipengine/runtime/example.py')['findings']


def test_host_selection_on_direct_readback_repair_and_controls():
    imports = 'import numpy as np\nfrom hipengine.core.memory import copy_device_to_host as readback, host_array_ptr\n'
    bad = imports + 'def decode(logits, host):\n readback(host_array_ptr(host), logits)\n return np.argmax(host)\n'
    assert 'PERF020' in ids(bad)
    assert 'PERF020' not in ids('def decode(logits):\n return device_sampler(logits)\n')
    assert 'PERF020' not in ids(bad.replace('def decode(', 'def cpu_reference('))
    assert 'PERF020' not in ids(imports + 'def decode(metadata):\n return np.argmax(metadata)\n')
    assert 'PERF020' not in ids(imports + 'def decode(logits, host, readback):\n readback(host_array_ptr(host), logits)\n return np.argmax(host)\n')
    assert 'PERF020' not in ids(bad.replace(' return np.argmax(host)', ' host = metadata()\n return np.argmax(host)'))
    assert 'PERF020' not in ids(imports + 'def decode(logits):\n return np.argmax(readback(logits))\n')


def test_sync_in_loop_not_final_readiness():
    assert "PERF007" in ids("def decode(rows):\n for row in rows:\n  runtime.device_synchronize()\n")
    assert "PERF007" not in ids("def decode(rows):\n runtime.device_synchronize()\n")


def test_numpy_inside_compute_loop_not_scalar_control():
    assert "PERF005" in ids("import numpy as np\ndef forward(layers):\n for layer in layers:\n  np.matmul(layer, layer)\n")
    assert "PERF005" not in ids("def decode(rows):\n for row in rows:\n  int(row)\n")
    assert "PERF005" not in ids("import numpy as np\ndef forward(layers):\n return np.matmul(layers, layers)\n")
    reference = "import numpy as np\ndef cpu_reference(layers):\n for layer in layers:\n  np.matmul(layer, layer)\n"
    assert "PERF005" not in ids(reference)
    findings = analyze_source(reference.replace('cpu_reference', 'forward'), PATH)['findings']
    assert all(f['confidence'] == 'heuristic' for f in findings if f['rule_id'] == 'PERF005')


def test_shadowed_symbols_do_not_inherit_import_identity():
    assert "PERF003" not in ids(IMPORT + "def decode(rows, gemv):\n for row in rows:\n  gemv(row)\n")
    assert "PERF003" not in ids(IMPORT + "def decode(rows):\n gemv = print\n for row in rows:\n  gemv(row)\n")
    assert "PERF006" in ids("def step(x):\n import ctypes as ffi\n return ffi.CDLL(x)\n")


def test_duplicate_compute_body_repair_and_legitimate_controls():
    body = '\n values = list(rows)\n total = sum(values)\n scale = total / len(values)\n return [x * scale for x in values]\n'
    first = 'def decode_first(rows):' + body
    duplicate = first + 'def decode_second(rows):' + body
    assert 'PERF011' in ids(duplicate)
    assert 'PERF011' not in ids(first + 'def decode_second(rows):\n return decode_first(rows)\n')
    assert 'PERF011' not in ids(first + '@specialized\ndef decode_second(rows):' + body)
    assert 'PERF011' not in ids(first + 'def decode_second(rows, mode):' + body)
    assert 'PERF011' not in ids('def decode_first(x):\n return x\ndef decode_second(x):\n return x\n')
    assert 'PERF011' not in ids(first + 'def cpu_reference(rows):' + body)


def test_parse_failure_is_unknown_not_clean():
    result = analyze_source("def broken(\n", PATH)
    assert result["status"] == "error"
    assert result["reason"]


def git(root, *args):
    return subprocess.run(["git", *args], cwd=root, check=True, capture_output=True, text=True).stdout


def test_worktree_staged_untracked_and_removed_findings(tmp_path):
    git(tmp_path, "init", "-q")
    git(tmp_path, "config", "user.email", "test@example.invalid")
    git(tmp_path, "config", "user.name", "test")
    p = tmp_path / PATH; p.parent.mkdir(parents=True)
    p.write_text(IMPORT + "def decode(rows):\n gemv(rows)\n")
    git(tmp_path, "add", PATH); git(tmp_path, "commit", "-qm", "initial")
    bad = IMPORT + "def decode(rows):\n for row in rows:\n  gemv(row)\n"
    p.write_text(bad); git(tmp_path, "add", PATH)
    p.write_text(IMPORT + "def decode(rows):\n gemv(rows)\n")
    assert diff_report(tmp_path, staged=True)["findings"][0]["introduced"] is True
    assert diff_report(tmp_path)["findings"] == []
    git(tmp_path, "commit", "-qm", "serial")
    repaired = diff_report(tmp_path)
    assert repaired["resolved_findings"][0]["rule_id"] == "PERF003"
    q=p.with_name("new.py"); q.write_text(bad)
    assert any(f["location"]["path"].endswith("new.py") for f in diff_report(tmp_path)["findings"])
    assert not any(c["path"].endswith("new.py") for c in diff_report(tmp_path, staged=True)["changes"])
    p.write_text("def broken(\n")
    broken = diff_report(tmp_path)
    assert broken["status"] == "partial"
    assert not broken["resolved_findings"]


def test_import_only_change_introduces_finding(tmp_path):
    git(tmp_path, "init", "-q")
    git(tmp_path, "config", "user.email", "test@example.invalid")
    git(tmp_path, "config", "user.name", "test")
    p = tmp_path / PATH; p.parent.mkdir(parents=True)
    body = "def decode(rows):\n for row in rows:\n  gemv(row)\n"
    p.write_text("from control import publish as gemv\n" + body)
    git(tmp_path, "add", PATH); git(tmp_path, "commit", "-qm", "control")
    p.write_text(IMPORT + body)
    assert diff_report(tmp_path)["findings"][0]["rule_id"] == "PERF003"
