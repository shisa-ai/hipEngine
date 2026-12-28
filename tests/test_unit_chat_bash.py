"""Portable CLI checks: run with pytest, Rich and Bash, without a GPU."""

import io
import json

import pytest

from hipengine import chat_bash, chat_cli


class Terminal(io.StringIO):
    def isatty(self):
        return True


def stream(command=None, *, finish="tool_calls", done=True):
    def frame(delta, reason=None):
        return (
            "data: " + json.dumps({"choices": [{"delta": delta, "finish_reason": reason}]}) + "\n\n"
        )

    data = ""
    if command is None:
        data = frame({"content": "finished"}, "stop")
    else:
        args = json.dumps({"command": command})
        for function in [{"name": "bash", "arguments": args[:8]}, {"arguments": args[8:]}]:
            data += frame({"tool_calls": [{"id": "call1", "index": 0, "function": function}]})
        data += frame({}, finish)
    return io.BytesIO((data + ("data: [DONE]\n" if done else "")).encode())


def server(monkeypatch, *responses):
    requests = []
    replies = iter(responses)

    def open_request(request, timeout):
        requests.append(json.loads(request.data))
        return next(replies)

    monkeypatch.setattr(chat_cli, "urlopen", open_request)
    monkeypatch.setattr(chat_cli, "_get_json", lambda url: {})
    return requests


@pytest.mark.parametrize("rich", [False, True])
def test_approve_all_then_revoke_and_retry(monkeypatch, rich):
    requests = server(
        monkeypatch,
        stream("printf first"),
        stream(),
        stream("printf second"),
        stream(),
        stream(),
        stream("printf third"),
        stream(),
    )
    inputs = Terminal("one\na\ntwo\n/retry\n/tools ask\nthree\nn\n/quit\n")
    out = Terminal()
    args = chat_cli.build_parser().parse_args(["--model", "local", "--plain"])
    if rich:
        pytest.importorskip("rich")
        approvals = iter(["a", "n"])
        prompts = iter(["one", "two", "/retry", "/tools ask", "three", "/quit"])
        monkeypatch.setattr("builtins.input", lambda: next(approvals))
        chat = chat_cli._RichChat(
            chat_cli._make_console(out),
            "http://local",
            "local",
            chat_cli._Settings(args),
            read_line=lambda: next(prompts),
        )
        notes = []
        note = chat.note

        def record_note(text, style="hip.dim"):
            notes.append((text, style))
            note(text, style)

        monkeypatch.setattr(chat, "note", record_note)
        chat.loop()
        assert ("Run once [y] / Approve all for this chat [a] / Deny [N]?", "hip.warn") in notes
    else:
        chat_cli.run(args, input_stream=inputs, output_stream=out)
    assert out.getvalue().count("Approve all") == 2
    assert "Output goes to" not in out.getvalue()
    assert out.getvalue().count("SYSTEM · Bash approval [y/a/N] + Enter:") == 2
    assert "Bash denied" in out.getvalue()
    assert requests[0]["tools"][0]["function"]["name"] == "bash"
    for index, result in [(1, "first"), (3, "second"), (4, "second"), (6, "denied")]:
        assistant, tool = requests[index]["messages"][-2:]
        assert assistant["tool_calls"][0]["id"] == tool["tool_call_id"] == "call1"
        assert tool["role"] == "tool" and result in tool["content"].lower()
    assert chat_cli._Settings(args).tools.mode == "ask"


@pytest.mark.parametrize(
    "options,terminal,reply",
    [
        (["--no-tools"], True, stream("pwd")),
        ([], False, stream("pwd")),
        (["--yes"], True, stream("pwd", done=False)),
        (["--yes"], True, stream("pwd", finish="length")),
    ],
)
def test_disabled_or_incomplete_never_runs(monkeypatch, options, terminal, reply):
    requests = server(monkeypatch, reply)
    monkeypatch.setattr(chat_bash, "execute", lambda *a: pytest.fail("unexpected execution"))
    args = chat_cli.build_parser().parse_args(["--model", "m", "--plain", *options])
    chat_cli.run(
        args,
        input_stream=(Terminal if terminal else io.StringIO)("hello\n/quit\n"),
        output_stream=Terminal(),
    )
    assert ("tools" in requests[0]) == ("--yes" in options)


def test_git_bash_outside_path(tmp_path, monkeypatch):
    bash = tmp_path / "Git" / "bin" / "bash.exe"
    bash.parent.mkdir(parents=True)
    bash.touch()
    monkeypatch.setenv("ProgramFiles", str(tmp_path))
    assert chat_bash.find_bash("win32") == str(bash)


def test_missing_bash(monkeypatch):
    monkeypatch.setattr(chat_bash, "find_bash", lambda: None)
    parser = chat_cli.build_parser()
    settings = chat_cli._Settings(parser.parse_args([]))
    assert settings.tools.mode == "off"
    with pytest.raises(ValueError, match="Git for Windows"):
        settings.command("/tools", "on")
    with pytest.raises(ValueError, match="Bash unavailable"):
        chat_cli._Settings(parser.parse_args(["--yes"]))


def test_run_once_then_deny_by_default(monkeypatch):
    requests = server(monkeypatch, stream("printf one"), stream("printf two"), stream())
    out = Terminal()
    args = chat_cli.build_parser().parse_args(["--model", "m", "--plain"])
    chat_cli.run(args, input_stream=Terminal("hello\ny\n\n/quit\n"), output_stream=out)
    assert out.getvalue().count("Approve all") == 2
    assert "one" in requests[1]["messages"][-1]["content"]
    assert "denied" in requests[2]["messages"][-1]["content"]


def test_cancel_returns_result_without_replaying(monkeypatch):
    requests = server(monkeypatch, stream("pwd"), stream())

    def cancel(*args):
        raise KeyboardInterrupt

    monkeypatch.setattr(chat_bash, "execute", cancel)
    args = chat_cli.build_parser().parse_args(["--model", "m", "--yes"])
    chat_cli.run(args, input_stream=io.StringIO("hello\n/retry\n/quit\n"), output_stream=Terminal())
    assert "Cancelled" in requests[1]["messages"][-1]["content"]


def test_limit_stops_advertising_tools(monkeypatch):
    monkeypatch.setattr(chat_cli, "MAX_CALLS", 2)
    requests = server(monkeypatch, stream("pwd"), stream("pwd"), stream())
    args = chat_cli.build_parser().parse_args(["--model", "m", "--yes"])
    chat_cli.run(args, input_stream=io.StringIO("hello\n/quit\n"), output_stream=Terminal())
    assert ["tools" in body for body in requests] == [True, True, False]


def test_native_bash():
    shell = chat_bash.find_bash()
    assert shell
    result = chat_bash.execute(shell, 'printf "hello world"; printf oops >&2; exit 7')
    assert "hello world" in result and "oops" in result and "7" in result
    assert "timed out" in chat_bash.execute(shell, "sleep 10", timeout=0.1)
    assert "truncated" in chat_bash.execute(shell, "printf '%100000s' x")
