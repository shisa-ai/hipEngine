from __future__ import annotations

import importlib.util
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import sys
import threading
from types import ModuleType, SimpleNamespace

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "model_evals.py"


def _load_script():
    spec = importlib.util.spec_from_file_location("model_evals_cli", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class _Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length))
        self.server.requests.append({"path": self.path, "body": body})
        if self.server.status != 200:
            payload = {"error": {"message": "fake HTTP failure", "code": "fake"}}
            self.send_response(self.server.status)
        else:
            payload = {
                "id": "chatcmpl-fake",
                "object": "chat.completion",
                "model": body["model"],
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": self.server.content,
                            "reasoning_content": "fake reasoning",
                        },
                        "finish_reason": self.server.finish_reason,
                    }
                ],
                "usage": {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18},
            }
            self.send_response(200)
        encoded = json.dumps(payload).encode("utf-8")
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def log_message(self, format, *args):
        pass


@pytest.fixture
def fake_service():
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    server.requests = []
    server.status = 200
    server.content = "#### 42"
    server.finish_reason = "stop"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server
    server.shutdown()
    server.server_close()
    thread.join(timeout=5)


def _base_url(server):
    return f"http://127.0.0.1:{server.server_port}"


def _dataset(path):
    rows = [
        {"id": "q1", "question": "First question", "answer": "work\n#### 42"},
        {"id": "q2", "question": "Second question", "answer": "work\n#### 43"},
    ]
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")


def _run_args(server, output, dataset):
    return [
        "run",
        "--eval", "gsm8k",
        "--base-url", _base_url(server),
        "--model", "fake-model",
        "--dataset-path", str(dataset),
        "--output-dir", str(output),
        "--limit", "0",
        "--max-tokens", "64",
    ]


def test_chat_client_uses_hipengine_openai_chat_api(fake_service):
    module = _load_script()
    client = module.OpenAIChatClient(_base_url(fake_service), "fake-model")
    result = client.chat("Solve 40 + 2", max_tokens=64)
    assert result["content"] == "#### 42"
    assert result["reasoning_content"] == "fake reasoning"
    assert result["finish_reason"] == "stop"
    assert result["completion_tokens"] == 7
    assert result["prompt_tokens"] == 11
    request = fake_service.requests[0]
    assert request["path"] == "/v1/chat/completions"
    assert request["body"]["model"] == "fake-model"
    assert request["body"]["messages"] == [{"role": "user", "content": "Solve 40 + 2"}]
    assert request["body"]["max_tokens"] == 64
    assert request["body"]["temperature"] == 0.0
    assert request["body"]["speculative_mtp"] is False
    assert request["body"]["stream"] is False


def test_gsm8k_cli_run_scores_through_fake_openai_service(fake_service, tmp_path):
    module = _load_script()
    dataset = tmp_path / "gsm8k.jsonl"
    output = tmp_path / "run"
    _dataset(dataset)
    assert module.main(_run_args(fake_service, output, dataset)) == 0
    records = [json.loads(line) for line in (output / "records.jsonl").read_text().splitlines()]
    summary = json.loads((output / "summary.json").read_text())
    assert len(records) == 2
    assert [row["pass"] for row in records] == [True, False]
    assert all(row["max_tokens"] == 64 for row in records)
    assert all(row["speculative_mtp"] is False for row in records)
    assert summary["complete"] is True
    assert summary["total"] == 2
    assert summary["passed"] == 1
    assert summary["pass_rate"] == pytest.approx(0.5)
    assert len(fake_service.requests) == 2
    assert all(request["path"] == "/v1/chat/completions" for request in fake_service.requests)


def test_http_errors_make_run_incomplete_without_silent_downgrade(fake_service, tmp_path):
    module = _load_script()
    fake_service.status = 500
    dataset = tmp_path / "gsm8k.jsonl"
    output = tmp_path / "run"
    _dataset(dataset)
    assert module.main(_run_args(fake_service, output, dataset)) == 1
    records = [json.loads(line) for line in (output / "records.jsonl").read_text().splitlines()]
    summary = json.loads((output / "summary.json").read_text())
    assert summary["complete"] is False
    assert summary["errors"] == 2
    assert all(row["error"] for row in records)
    assert all(row["pass"] is False for row in records)


def test_existing_run_is_not_overwritten(fake_service, tmp_path):
    module = _load_script()
    dataset = tmp_path / "gsm8k.jsonl"
    output = tmp_path / "run"
    output.mkdir()
    (output / "records.jsonl").write_text("owned previous run\n")
    _dataset(dataset)
    assert module.main(_run_args(fake_service, output, dataset)) == 2
    assert (output / "records.jsonl").read_text() == "owned previous run\n"
    assert fake_service.requests == []


def test_gpqa_cli_uses_fixed_options_and_letter_scoring(fake_service, tmp_path):
    module = _load_script()
    row = {
        "id": "gpqa-1",
        "question": "Which option is correct?",
        "correct_answer": "correct",
        "incorrect_answers": ["wrong 1", "wrong 2", "wrong 3"],
    }
    dataset = tmp_path / "gpqa.jsonl"
    dataset.write_text(json.dumps(row) + "\n")
    item = module.prepare_gpqa_item(row, item_id=row["id"], seed=0)
    fake_service.content = f"Reasoning\nAnswer: {item['correct_letter']}"
    output = tmp_path / "run"
    args = [
        "run", "--eval", "gpqa-diamond",
        "--base-url", _base_url(fake_service), "--model", "fake-model",
        "--dataset-path", str(dataset), "--output-dir", str(output),
        "--limit", "0", "--seed", "0", "--max-tokens", "64",
    ]
    assert module.main(args) == 0
    record = json.loads((output / "records.jsonl").read_text().strip())
    assert record["pass"] is True
    assert record["extracted"] == item["correct_letter"]
    assert record["prompt"] == item["prompt"]
    assert fake_service.requests[0]["path"] == "/v1/chat/completions"


def test_ifbench_cli_uses_official_registry_and_loose_bound(fake_service, tmp_path, monkeypatch):
    module = _load_script()

    class Checker:
        def __init__(self, instruction_id):
            self.instruction_id = instruction_id

        def build_description(self, **kwargs):
            self.kwargs = kwargs

        def get_instruction_args(self):
            return []

        def check_following(self, response):
            return response == "ok"

    fake_ifbench = ModuleType("ifbench")
    fake_ifbench.data_path = lambda: str(tmp_path / "ifbench.jsonl")
    fake_ifbench.instructions_registry = SimpleNamespace(
        INSTRUCTION_DICT={"test:format": Checker}
    )
    monkeypatch.setitem(sys.modules, "ifbench", fake_ifbench)
    dataset = tmp_path / "ifbench.jsonl"
    row = {
        "key": "ifbench-1",
        "prompt": "Say ok",
        "instruction_id_list": ["test:format"],
        "kwargs": [{"value": None}],
    }
    dataset.write_text(json.dumps(row) + "\n")
    fake_service.content = "*ok*"
    output = tmp_path / "run"
    args = [
        "run", "--eval", "ifbench",
        "--base-url", _base_url(fake_service), "--model", "fake-model",
        "--dataset-path", str(dataset), "--output-dir", str(output),
        "--limit", "0", "--max-tokens", "64",
    ]
    assert module.main(args) == 0
    record = json.loads((output / "records.jsonl").read_text().strip())
    summary = json.loads((output / "summary.json").read_text())
    assert record["pass"] is True
    assert record["pass_strict"] is False
    assert record["pass_loose"] is True
    assert summary["strict_summary"]["pass_rate"] == 0.0
    assert fake_service.requests[0]["path"] == "/v1/chat/completions"


def _fake_evalplus_modules(monkeypatch, dataset):
    evalplus = ModuleType("evalplus")
    data = ModuleType("evalplus.data")
    utils = ModuleType("evalplus.data.utils")
    humaneval = ModuleType("evalplus.data.humaneval")
    sanitize_module = ModuleType("evalplus.sanitize")
    evalplus.data = data
    data.utils = utils
    data.humaneval = humaneval
    evalplus.sanitize = sanitize_module
    utils.get_dataset_metadata = lambda name, version, mini, noextreme: ("fake", str(dataset))
    utils.make_cache = lambda url, path: None
    utils.stream_jsonl = lambda path: [
        json.loads(line) for line in Path(path).read_text().splitlines() if line
    ]
    humaneval.HUMANEVAL_PLUS_VERSION = "v0.1.10"
    sanitize_module.sanitize = lambda response, entrypoint: response
    for name, module in {
        "evalplus": evalplus,
        "evalplus.data": data,
        "evalplus.data.utils": utils,
        "evalplus.data.humaneval": humaneval,
        "evalplus.sanitize": sanitize_module,
    }.items():
        monkeypatch.setitem(sys.modules, name, module)


def _evalplus_dataset(path):
    rows = [
        {
            "task_id": f"HumanEval/{index}",
            "prompt": f"def f{index}():\n    pass",
            "entry_point": f"f{index}",
            "contract": [],
            "canonical_solution": "",
            "base_input": [],
            "plus_input": [],
            "atol": 0,
        }
        for index in range(2)
    ]
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n")


def _fake_evalplus_docker(module, output, monkeypatch):
    def fake_run(command, **kwargs):
        assert command[0] == "docker"
        assert "--pull=never" in command
        assert "HUMANEVAL_OVERRIDE_PATH=/app/dataset.jsonl" in command
        payload = {
            "eval": {
                f"HumanEval/{index}": [
                    {"base_status": "pass", "plus_status": "pass"}
                ]
                for index in range(2)
            },
            "pass_at_k": {"base": {"pass@1": 1.0}, "plus": {"pass@1": 1.0}},
        }
        (output / "evalplus_results.json").write_text(json.dumps(payload))
        return SimpleNamespace(returncode=0, stderr="")

    monkeypatch.setattr(module.subprocess, "run", fake_run)


def test_evalplus_cli_preserves_official_base_plus_results(fake_service, tmp_path, monkeypatch):
    module = _load_script()
    dataset = tmp_path / "humaneval.jsonl"
    _evalplus_dataset(dataset)
    _fake_evalplus_modules(monkeypatch, dataset)
    output = tmp_path / "run"
    _fake_evalplus_docker(module, output, monkeypatch)
    fake_service.content = "def f0():\n    return 1"
    args = [
        "run", "--eval", "evalplus", "--evalplus-dataset", "humaneval",
        "--base-url", _base_url(fake_service), "--model", "fake-model",
        "--output-dir", str(output), "--limit", "0", "--max-tokens", "64",
    ]
    assert module.main(args) == 0
    records = [json.loads(line) for line in (output / "records.jsonl").read_text().splitlines()]
    summary = json.loads((output / "summary.json").read_text())
    assert all(record["pass"] and record["base_pass"] and record["plus_pass"] for record in records)
    assert summary["complete"] is True
    assert summary["evalplus_pass_at_k"]["plus"]["pass@1"] == 1.0
    assert (output / "dataset.jsonl").exists()
    assert (output / "samples.jsonl").exists()
    assert all(request["path"] == "/v1/chat/completions" for request in fake_service.requests)


def test_evalplus_generation_timeout_is_not_overwritten(fake_service, tmp_path, monkeypatch):
    module = _load_script()
    dataset = tmp_path / "humaneval.jsonl"
    _evalplus_dataset(dataset)
    _fake_evalplus_modules(monkeypatch, dataset)
    output = tmp_path / "run"
    _fake_evalplus_docker(module, output, monkeypatch)
    fake_service.finish_reason = "length"
    args = [
        "run", "--eval", "evalplus", "--evalplus-dataset", "humaneval",
        "--base-url", _base_url(fake_service), "--model", "fake-model",
        "--output-dir", str(output), "--limit", "0", "--max-tokens", "64",
    ]
    assert module.main(args) == 0
    records = [json.loads(line) for line in (output / "records.jsonl").read_text().splitlines()]
    summary = json.loads((output / "summary.json").read_text())
    assert all(record["timeout"] and not record["pass"] for record in records)
    assert summary["timeouts"] == 2
    assert summary["passed"] == 0


def test_shisa_cli_preserves_unresolved_bounds(fake_service, tmp_path, monkeypatch):
    module = _load_script()
    repo = tmp_path / "shisa"
    (repo / "data").mkdir(parents=True)
    manifest = {
        "dataset_revision": "revised-v1",
        "tasks": {
            "NoKatakana": {
                "guid": "shisa-1",
                "prompt": "Answer without katakana",
                "sha256": "fake",
            }
        },
    }
    (repo / "data" / "dataset_manifest_revised_v1.json").write_text(json.dumps(manifest))
    fake_service.content = "answer"
    output = tmp_path / "run"

    def fake_run(command, **kwargs):
        assert kwargs["cwd"] == repo
        assert command[1].endswith("shisa-jp-ifeval-judge.py")
        results_dir = Path(command[command.index("--output-dir") + 1])
        results_dir.mkdir(parents=True, exist_ok=True)
        rows = [
            {"summary": {"complete": True, "counts": {"UNRESOLVED": 1}}},
            {"guid": "shisa-1", "status": "UNRESOLVED", "reason": "unreviewed", "answer": "answer"},
        ]
        (results_dir / "shisa_input_scores.jsonl").write_text(
            "\n".join(json.dumps(row) for row in rows) + "\n"
        )
        return SimpleNamespace(returncode=0, stderr="")

    monkeypatch.setattr(module.subprocess, "run", fake_run)
    args = [
        "run", "--eval", "shisa-jp-ifeval", "--profile", "revised",
        "--base-url", _base_url(fake_service), "--model", "fake-model",
        "--shisa-repo", str(repo), "--output-dir", str(output),
        "--limit", "0", "--max-tokens", "64",
    ]
    assert module.main(args) == 0
    record = json.loads((output / "records.jsonl").read_text().strip())
    summary = json.loads((output / "summary.json").read_text())
    assert record["status"] == "UNRESOLVED"
    assert record["pass"] is False
    assert record["pass_upper"] is True
    assert summary["unresolved"] == 1
    assert summary["upper_bound_summary"]["pass_rate"] == 1.0
    judge_input = json.loads((output / "shisa_input.jsonl").read_text().strip())
    assert judge_input["dataset_profile"] == "revised"
    assert judge_input["response"]["status"] == "success"
    assert fake_service.requests[0]["path"] == "/v1/chat/completions"


def test_two_model_comparison_requires_identical_api_requests(fake_service, tmp_path):
    module = _load_script()
    dataset = tmp_path / "gsm8k.jsonl"
    _dataset(dataset)
    candidate = tmp_path / "candidate"
    reference = tmp_path / "reference"
    fake_service.content = "#### 42"
    assert module.main(_run_args(fake_service, candidate, dataset)) == 0
    fake_service.content = "#### 43"
    reference_args = _run_args(fake_service, reference, dataset)
    reference_args[reference_args.index("fake-model")] = "reference-model"
    assert module.main(reference_args) == 0
    report_path = tmp_path / "comparison.json"
    assert module.main([
        "compare",
        "--candidate", str(candidate / "records.jsonl"),
        "--reference", str(reference / "records.jsonl"),
        "--candidate-label", "candidate-model",
        "--reference-label", "reference-model",
        "--output", str(report_path),
    ]) == 0
    report = json.loads(report_path.read_text())
    assert report["paired"]["n"] == 2
    assert report["paired"]["candidate_only_pass"] == 1
    assert report["paired"]["reference_only_pass"] == 1
    assert report["paired"]["candidate_minus_reference"] == 0.0
    candidate_records = [json.loads(line) for line in (candidate / "records.jsonl").read_text().splitlines()]
    reference_records = [json.loads(line) for line in (reference / "records.jsonl").read_text().splitlines()]
    assert report["dataset_sha256"] == candidate_records[0]["dataset_sha256"] == reference_records[0]["dataset_sha256"]
    assert len(fake_service.requests) == 4
    assert all(request["path"] == "/v1/chat/completions" for request in fake_service.requests)
