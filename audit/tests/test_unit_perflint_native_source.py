"""Native source clues do not establish GPU activity or arithmetic freedom."""
from pathlib import Path

from audit.hipaudit.perflint.source import analyze_source, diff_report
from audit.tests.test_unit_perflint_source import git

PATH = "hipengine/kernels/hip_gfx1151/example.hip"


def kernel(body):
    return '__global__ void reduce(const float* x, float* out, int n) {\n' + body + '\n}\n'


def rules(text):
    return {f["rule_id"] for f in analyze_source(text, PATH)["findings"]}


def test_lane_zero_reduction_repair_and_small_control():
    body = "const int lane = threadIdx.x & 31; float sum=0; if (lane == 0) { for (int i=0; i<n; ++i) { sum += x[i]; } out[blockIdx.x]=sum; }"
    assert rules(kernel(body)) == {"PERF002"}
    repaired = "float sum=0; for (int i=threadIdx.x; i<n; i+=blockDim.x) { sum += x[i]; } out[threadIdx.x]=sum;"
    assert not rules(kernel(repaired))
    assert not rules(kernel(body.replace("i<n", "i<8")))
    finding = analyze_source(kernel(body), PATH)["findings"][0]
    assert finding["confidence"] == "heuristic"
    assert finding["location"]["symbol"] == "reduce"
    assert finding["evidence"][0]["extent"] == "unknown"


def test_index_free_loop_and_cooperative_control():
    body = "for (int i=0; i<1024; ++i) { out[i] = x[i]; }"
    assert rules(kernel(body)) == {"PERF001"}
    assert not rules(kernel(body.replace("1024", "4")))
    assert not rules(kernel(body.replace("i=0", "i=threadIdx.x").replace("++i", "i+=blockDim.x")))
    # Lane-zero elementwise loop is a parallelism lead, not a reduction.
    assert rules(kernel("if (threadIdx.x == 0) {" + body + "}")) == {"PERF001"}


def test_alias_and_single_statement_conditions():
    assert rules(kernel("const int tid = threadIdx.x; float sum=0; if (0 == tid) for (int j=0; j<128; j++) sum += x[j];")) == {"PERF002"}
    assert not rules(kernel("int lane=blockIdx.x; if(lane==0) { for(int i=threadIdx.x; i<1024; i+=blockDim.x) out[i]=x[i]; }"))
    assert not rules(kernel("float s=0; if (threadIdx.x == 0 || n < 5) for(int i=0; i<n; i++) s+=x[i];"))


def test_comments_literals_host_functions_and_prototypes_are_not_kernels():
    assert not rules('// ' + kernel('for(int i=0;i<1024;i++) out[i]=x[i];').replace('\n', '\n// '))
    assert not rules('const char* s = "__global__ void fake() { for(int i=0;i<1024;i++) x[i]=0; }";')
    assert not rules('void host(float* x) { for(int i=0;i<1024;i++) x[i]=0; }')
    assert not rules('__global__ void proto(float* x); void host(float* x) { for(int i=0;i<1024;i++) x[i]=0; }')
    assert not rules('/* __global__ void fake(){ */' + kernel('out[threadIdx.x]=x[threadIdx.x];'))


def test_malformed_native_is_unknown_not_clean():
    assert analyze_source(kernel('if (threadIdx.x == 0) {'), PATH)["status"] == "error"
    assert analyze_source('__global__ void x(){ /* unterminated', PATH)["status"] == "error"
    assert analyze_source('__global__ void x(){ const char* s="unterminated; }', PATH)["status"] == "error"


def test_native_diff_introduced_repaired_and_stable_locations(tmp_path):
    git(tmp_path, "init", "-q"); git(tmp_path, "config", "user.name", "test")
    git(tmp_path, "config", "user.email", "test@example.invalid")
    p = tmp_path / PATH; p.parent.mkdir(parents=True)
    p.write_text(kernel("out[threadIdx.x]=x[threadIdx.x];"))
    git(tmp_path, "add", PATH); git(tmp_path, "commit", "-qm", "cooperative")
    bad = kernel("if(threadIdx.x==0) for(int i=0;i<1024;i++) out[i]=x[i];")
    p.write_text(bad)
    assert diff_report(tmp_path)["findings"][0]["rule_id"] == "PERF001"
    git(tmp_path, "add", PATH); git(tmp_path, "commit", "-qm", "serial")
    p.write_text("// line shift\n" + bad)
    assert not diff_report(tmp_path)["findings"]
    assert diff_report(tmp_path)["preexisting_findings"]
    p.write_text(kernel("out[threadIdx.x]=x[threadIdx.x];"))
    assert diff_report(tmp_path)["resolved_findings"]


def test_nested_reduction_does_not_duplicate_parent_loop():
    text = kernel("if(threadIdx.x==0) { for(int h=0;h<groups;++h) { float sum=0; for(int i=0;i<n;++i) sum += x[i]; out[h]=sum; } }")
    report = analyze_source(text, PATH)
    assert len(report["findings"]) == 1
    assert report["findings"][0]["rule_id"] == "PERF002"


def test_existing_cooperative_kernel_is_a_negative_control():
    root = Path(__file__).resolve().parents[2]
    path = "hipengine/kernels/hip_gfx1151/attention/hy4_sink_softmax.hip"
    assert not analyze_source((root / path).read_text(), path)["findings"]
