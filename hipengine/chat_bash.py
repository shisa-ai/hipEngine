"""Session-local Bash tool for the terminal client, never the HTTP server."""

from __future__ import annotations

import json
import os
from pathlib import Path
import platform
import shutil
import signal
import subprocess
import sys
import threading


MAX_CALLS = 12


def find_bash(target=sys.platform):
    if target != "win32":
        return shutil.which("bash") or ("/bin/bash" if os.access("/bin/bash", os.X_OK) else None)
    # Git for Windows normally adds only Git/cmd to PATH. Don't silently
    # switch machines/filesystems through the Windows System32 WSL launcher.
    roots = [os.getenv("ProgramFiles"), os.getenv("ProgramW6432"), os.getenv("ProgramFiles(x86)")]
    if local := os.getenv("LOCALAPPDATA"):
        roots.append(os.path.join(local, "Programs"))
    for root in roots:
        if root and (candidate := Path(root) / "Git" / "bin" / "bash.exe").is_file():
            return str(candidate)
    for folder in os.get_exec_path():
        path = Path(folder) / "bash.exe"
        if (
            path.is_absolute()
            and path.parent.name.lower() not in {"system32", "windowsapps"}
            and path.is_file()
        ):
            return str(path)
    return None


def execute(shell, command, *, timeout=60):
    """Drain both pipes concurrently, retaining a bounded prefix of each."""

    def drain(pipe, data):
        with pipe:
            while chunk := pipe.read(8192):
                data.extend(chunk[: max(0, 16385 - len(data))])

    env = None
    if os.name == "nt":
        # Non-login Git Bash does not always add its Unix utilities to PATH.
        utilities = Path(shell).parent.parent / "usr" / "bin"
        if utilities.is_dir():
            env = dict(os.environ, PATH=str(utilities) + os.pathsep + os.getenv("PATH", ""))
    proc = subprocess.Popen(
        [shell, "-c", command],
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=os.name != "nt",
    )
    output = [bytearray(), bytearray()]
    readers = [
        threading.Thread(target=drain, args=(pipe, buf), daemon=True)
        for pipe, buf in zip((proc.stdout, proc.stderr), output)
    ]
    try:
        for reader in readers:
            reader.start()
        status = f"exit {proc.wait(timeout=timeout)}"
    except (KeyboardInterrupt, subprocess.TimeoutExpired) as exc:
        if os.name == "nt":
            try:
                subprocess.run(
                    [
                        Path(os.environ["SystemRoot"]) / "System32" / "taskkill.exe",
                        "/T",
                        "/F",
                        "/PID",
                        str(proc.pid),
                    ],
                    capture_output=True,
                    timeout=5,
                )
            except (OSError, subprocess.TimeoutExpired):
                pass
            proc.kill()
        else:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        proc.wait()
        if isinstance(exc, KeyboardInterrupt):
            raise
        status = f"timed out after {timeout}s"
    for reader, name, buf in zip(readers, ("stdout", "stderr"), output):
        reader.join(timeout=1)
        status += f"\n{name}: " + buf[:16384].decode("utf-8", "replace")
        if len(buf) > 16384 or reader.is_alive():
            status += "\n[truncated]"
    return status


class Calls:
    """Assemble indexed argument fragments. Never publish an unfinished batch."""

    def __init__(self):
        self.parts = {}
        self.finish = None

    def add(self, choice):
        for part in choice.get("delta", {}).get("tool_calls") or []:
            if (
                not isinstance(part, dict)
                or self.finish
                or part.get("type", "function") != "function"
            ):
                raise ValueError("invalid tool call")
            index = part.get("index")
            if type(index) is not int or not 0 <= index < MAX_CALLS:
                raise ValueError("invalid tool index or too many calls")
            call = self.parts.setdefault(index, {"type": "function", "function": {"arguments": ""}})
            fn = part.get("function", {})
            if not isinstance(fn, dict) or not isinstance(fn.get("arguments", ""), str):
                raise ValueError("invalid tool arguments")
            for obj, key, value in [
                (call, "id", part.get("id")),
                (call["function"], "name", fn.get("name")),
            ]:
                if value is not None and (
                    not isinstance(value, str) or obj.setdefault(key, value) != value
                ):
                    raise ValueError("inconsistent tool call")
            call["function"]["arguments"] += fn.get("arguments", "")
        if choice.get("finish_reason"):
            self.finish = choice["finish_reason"]

    def complete(self):
        if self.finish != "tool_calls" or sorted(self.parts) != list(range(len(self.parts))):
            raise ValueError("incomplete tool call")
        calls = [self.parts[i] for i in range(len(self.parts))]
        ids = set()
        for call in calls:
            fn = call["function"]
            if not call.get("id") or call["id"] in ids or fn.get("name") != "bash":
                raise ValueError("invalid Bash tool call")
            ids.add(call["id"])
            args = json.loads(fn["arguments"])
            cmd = args.get("command") if isinstance(args, dict) else None
            if not isinstance(cmd, str) or not cmd.strip() or "\0" in cmd:
                raise ValueError("invalid Bash command")
        return calls


class Bash:
    def __init__(self, args):
        self.shell = find_bash()
        self.interactive = True
        self.mode = "off" if args.no_tools or not self.shell else "ask"
        if args.yes:
            self.configure("auto")

    def configure(self, mode):
        if mode:
            if mode not in ("on", "ask", "auto", "off"):
                raise ValueError("usage: /tools on|ask|auto|off")
            if mode != "off" and not self.shell:
                raise ValueError("Bash unavailable; install Bash (Git for Windows on Windows)")
            if mode != "off" and not self.interactive:
                raise ValueError("noninteractive Bash requires --yes at startup")
            self.mode = "ask" if mode == "on" else mode
        return "local Bash: " + (
            self.mode if self.shell else "unavailable (install Bash or Git for Windows)"
        )

    def schema(self):
        return {
            "type": "function",
            "function": {
                "name": "bash",
                "description": f"Run a command in a fresh Bash on the chat client ({platform.system()}), not necessarily the inference host. Returns exit status, stdout and stderr.",
                "parameters": {
                    "type": "object",
                    "properties": {"command": {"type": "string"}},
                    "required": ["command"],
                },
            },
        }

    def invoke(self, call, write, read):
        command = json.loads(call["function"]["arguments"])["command"]
        # Escape terminal controls, bidi overrides and embedded newlines.
        write("Local Bash: " + repr(command))
        if self.mode == "ask":
            write(
                "Run once [y] / Approve all for this chat [a] / Deny [N]? Output goes to the server."
            )
            try:
                answer = read().strip().lower()
            except EOFError:
                answer = ""
            if answer in ("a", "all", "always"):
                self.mode = "auto"
                write("Bash approved for this chat. Use /tools ask to revoke.")
            elif answer not in ("y", "yes"):
                write("Bash denied. Command not run.")
                return "User denied execution. Do not retry."
        if self.mode not in ("ask", "auto"):
            raise ValueError("Bash is disabled")
        try:
            result = execute(self.shell, command)
        except (OSError, UnicodeError) as exc:
            result = f"Bash failed: {exc}"
        write(result.split("\n", 1)[0])
        return result
