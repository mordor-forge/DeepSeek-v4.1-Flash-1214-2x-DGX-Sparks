"""Shell-agnostic SSH execution helpers (works identically for bash, zsh, fish, dash, csh).

Remote commands are executed by passing the bare token ``/bin/sh`` as the remote
SSH command (zero quotes, variables, redirects, or shell operators parsed by the
worker's login shell) and streaming a pure POSIX ``/bin/sh`` script over stdin.
"""
from __future__ import annotations

import os
import shlex
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

SSH_BASE_OPTIONS = (
    "-o",
    "BatchMode=yes",
    "-o",
    "ServerAliveInterval=15",
    "-o",
    "ServerAliveCountMax=3",
    "-T",
)


@dataclass(frozen=True)
class CommandResult:
    """Result of running a local or remote command."""

    returncode: int
    stdout: str
    stderr: str
    argv: tuple[str, ...] = ()


class CommandRunner(Protocol):
    """Protocol allowing local/remote command execution to be mocked in tests."""

    def run(
        self,
        argv: Sequence[str],
        *,
        stdin_text: str | None = None,
        timeout: float = 30.0,
        env: Mapping[str, str] | None = None,
    ) -> CommandResult: ...


class SubprocessRunner:
    """Default subprocess-backed command runner."""

    def run(
        self,
        argv: Sequence[str],
        *,
        stdin_text: str | None = None,
        timeout: float = 30.0,
        env: Mapping[str, str] | None = None,
    ) -> CommandResult:
        merged_env = None
        if env is not None:
            merged_env = dict(os.environ)
            merged_env.update(env)
        try:
            proc = subprocess.run(
                list(argv),
                input=stdin_text,
                capture_output=True,
                text=True,
                timeout=timeout,
                env=merged_env,
                check=False,
            )
            return CommandResult(
                returncode=proc.returncode,
                stdout=proc.stdout,
                stderr=proc.stderr,
                argv=tuple(argv),
            )
        except FileNotFoundError as exc:
            return CommandResult(
                returncode=127,
                stdout="",
                stderr=str(exc),
                argv=tuple(argv),
            )
        except subprocess.TimeoutExpired as exc:
            stdout = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            stderr = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
            return CommandResult(
                returncode=124,
                stdout=stdout,
                stderr=f"Command timed out after {timeout}s: {stderr}".strip(),
                argv=tuple(argv),
            )


def posix_quote(arg: str) -> str:
    """Quote a single string for strict POSIX /bin/sh."""
    return shlex.quote(arg)


def posix_join(argv: Sequence[str]) -> str:
    """Join an argv sequence into a single POSIX /bin/sh command line."""
    return " ".join(posix_quote(str(a)) for a in argv)


def build_posix_exec_script(
    argv: Sequence[str],
    *,
    env: Mapping[str, str] | None = None,
    ignore_errors: bool = False,
    detach_stdin: bool = True,
) -> str:
    """Build a pure POSIX /bin/sh script executing argv safely.

    Uses ``set -eu`` (never bash-only ``pipefail``) so Ubuntu/DGX OS ``/bin/sh``
    (dash) executes identically across every system.
    """
    lines = ["set -eu"]
    if env:
        for k, v in env.items():
            if not k.replace("_", "").isalnum() or k[0].isdigit():
                raise ValueError(f"Invalid POSIX env var name: {k!r}")
            lines.append(f"{k}={posix_quote(str(v))}")
            lines.append(f"export {k}")
    cmd = posix_join(argv)
    if detach_stdin:
        cmd = f"{cmd} </dev/null"
    if ignore_errors:
        cmd = f"{cmd} || true"
    lines.append(cmd)
    return "\n".join(lines) + "\n"


def build_ssh_argv(
    worker: str,
    *,
    connect_timeout: int = 10,
    extra_ssh_opts: Sequence[str] = (),
) -> list[str]:
    """Construct an SSH argv invoking bare /bin/sh so the worker's login shell parses zero syntax."""
    if not worker or any(ch.isspace() for ch in worker):
        raise ValueError(f"Invalid SSH target: {worker!r}")
    argv = [
        "ssh",
        *SSH_BASE_OPTIONS,
        "-o",
        f"ConnectTimeout={connect_timeout}",
    ]
    argv.extend(extra_ssh_opts)
    argv.extend(["--", worker, "/bin/sh"])
    return argv


def run_remote_posix(
    runner: CommandRunner,
    worker: str,
    script: str,
    *,
    connect_timeout: int = 10,
    timeout: float = 30.0,
    extra_ssh_opts: Sequence[str] = (),
) -> CommandResult:
    """Execute a pure POSIX /bin/sh script on worker regardless of login shell (bash/zsh/fish)."""
    argv = build_ssh_argv(worker, connect_timeout=connect_timeout, extra_ssh_opts=extra_ssh_opts)
    return runner.run(argv, stdin_text=script, timeout=timeout)


def build_shell_agnostic_probe_script(sentinel: str = "a'b \"c\" $HOME x=1;echo_ok|pipe") -> str:
    """Return a POSIX probe script that echoes worker login shell and round-trips tricky characters."""
    return (
        "set -eu\n"
        "LOGIN_SHELL=$(getent passwd \"$(id -un)\" 2>/dev/null | cut -d: -f7 || printf '%s' \"${SHELL:-unknown}\")\n"
        "printf 'SHELL=%s\\n' \"$LOGIN_SHELL\"\n"
        f"printf 'SENTINEL=%s\\n' {posix_quote(sentinel)}\n"
    )
