"""Shell-agnostic SSH execution helpers (works identically for bash, zsh, fish, dash, csh).

Remote commands are executed by passing the bare token ``/bin/sh`` as the remote
SSH command (zero quotes, variables, redirects, or shell operators parsed by the
worker's login shell) and streaming a pure POSIX ``/bin/sh`` script over stdin.

For binary stdin streaming (such as ``podman save <image> | ssh <worker> podman load``),
``build_ssh_raw_argv`` validates that remote tokens contain only safe path/alnum
characters so every login shell (bash/zsh/fish) passes them through verbatim while
stdin carries the raw binary stream.
"""
from __future__ import annotations

import os
import re
import shlex
import subprocess
import threading
import time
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

_SAFE_RAW_REMOTE_TOKEN_RE = re.compile(r"^[A-Za-z0-9._/@:+-]+$")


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
    """Default subprocess-backed command runner with true streaming pipeline support."""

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

    def run_pipeline(
        self,
        src_argv: Sequence[str],
        dst_argv: Sequence[str],
        *,
        timeout: float = 3600.0,
        env: Mapping[str, str] | None = None,
    ) -> CommandResult:
        """Stream src_argv stdout directly into dst_argv stdin without buffering in RAM."""
        merged_env = None
        if env is not None:
            merged_env = dict(os.environ)
            merged_env.update(env)

        combined_argv = (*tuple(src_argv), "|", *tuple(dst_argv))
        src_proc: subprocess.Popen[bytes] | None = None
        dst_proc: subprocess.Popen[bytes] | None = None
        err_thread: threading.Thread | None = None
        src_err_chunks: list[bytes] = []

        def _drain_src_stderr(stream: object) -> None:
            if stream is None:
                return
            try:
                read_fn = getattr(stream, "read", None)
                if callable(read_fn):
                    data = read_fn()
                    if isinstance(data, bytes):
                        src_err_chunks.append(data)
            finally:
                close_fn = getattr(stream, "close", None)
                if callable(close_fn):
                    try:
                        close_fn()
                    except OSError:
                        pass

        def _close_proc_pipes(proc: subprocess.Popen[bytes] | None) -> None:
            if proc is None:
                return
            for pipe in (proc.stdin, proc.stdout, proc.stderr):
                if pipe is not None:
                    try:
                        pipe.close()
                    except OSError:
                        pass

        deadline = time.monotonic() + timeout
        try:
            src_proc = subprocess.Popen(
                list(src_argv),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=merged_env,
            )
            try:
                dst_proc = subprocess.Popen(
                    list(dst_argv),
                    stdin=src_proc.stdout,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    env=merged_env,
                )
            finally:
                if src_proc.stdout is not None:
                    src_proc.stdout.close()

            err_thread = threading.Thread(target=_drain_src_stderr, args=(src_proc.stderr,), daemon=True)
            err_thread.start()

            dst_out_b, dst_err_b = dst_proc.communicate(timeout=max(0.1, deadline - time.monotonic()))
            src_rc = src_proc.wait(timeout=max(0.1, deadline - time.monotonic()))
            err_thread.join(timeout=5.0)
            dst_rc = dst_proc.returncode

            src_err = b"".join(src_err_chunks).decode("utf-8", errors="replace").strip()
            dst_out = dst_out_b.decode("utf-8", errors="replace")
            dst_err = dst_err_b.decode("utf-8", errors="replace").strip()

            err_parts: list[str] = []
            if src_rc != 0:
                err_parts.append(f"source ({src_argv[0]}) exited {src_rc}" + (f": {src_err}" if src_err else ""))
            elif src_err:
                err_parts.append(src_err)
            if dst_rc != 0:
                err_parts.append(f"destination ({dst_argv[0]}) exited {dst_rc}" + (f": {dst_err}" if dst_err else ""))
            elif dst_err:
                err_parts.append(dst_err)

            final_rc = dst_rc if dst_rc != 0 else src_rc
            return CommandResult(
                returncode=final_rc,
                stdout=dst_out,
                stderr="\n".join(err_parts),
                argv=combined_argv,
            )
        except FileNotFoundError as exc:
            for proc in (dst_proc, src_proc):
                if proc is not None and proc.poll() is None:
                    proc.kill()
                    proc.wait(timeout=5.0)
            return CommandResult(returncode=127, stdout="", stderr=str(exc), argv=combined_argv)
        except subprocess.TimeoutExpired:
            for proc in (dst_proc, src_proc):
                if proc is not None and proc.poll() is None:
                    proc.kill()
                    try:
                        proc.wait(timeout=5.0)
                    except subprocess.TimeoutExpired:
                        pass
            return CommandResult(
                returncode=124,
                stdout="",
                stderr=f"Pipeline timed out after {timeout}s",
                argv=combined_argv,
            )
        finally:
            if err_thread is not None and err_thread.is_alive():
                err_thread.join(timeout=2.0)
            _close_proc_pipes(dst_proc)
            _close_proc_pipes(src_proc)


def run_stream_pipeline(
    runner: CommandRunner,
    src_argv: Sequence[str],
    dst_argv: Sequence[str],
    *,
    timeout: float = 3600.0,
    env: Mapping[str, str] | None = None,
) -> CommandResult:
    """Execute a two-stage streaming pipeline using SubprocessRunner or a mocked CommandRunner."""
    pipeline_fn = getattr(runner, "run_pipeline", None)
    if callable(pipeline_fn):
        return pipeline_fn(src_argv, dst_argv, timeout=timeout, env=env)
    script = f"set -eu\n{posix_join(src_argv)} | {posix_join(dst_argv)}\n"
    return runner.run(["/bin/sh"], stdin_text=script, timeout=timeout, env=env)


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


def build_ssh_raw_argv(
    worker: str,
    remote_tokens: Sequence[str],
    *,
    connect_timeout: int = 10,
    extra_ssh_opts: Sequence[str] = (),
) -> list[str]:
    """Construct an SSH argv executing shell-safe bare remote tokens (for raw binary stdin pipes).

    Every token in ``remote_tokens`` is validated against ``_SAFE_RAW_REMOTE_TOKEN_RE`` so
    bash, zsh, fish, and dash all invoke the exact command without shell syntax interpretation.
    """
    if not worker or any(ch.isspace() for ch in worker):
        raise ValueError(f"Invalid SSH target: {worker!r}")
    if not remote_tokens:
        raise ValueError("remote_tokens must be non-empty")
    validated: list[str] = []
    for tok in remote_tokens:
        s = str(tok)
        if not s or not _SAFE_RAW_REMOTE_TOKEN_RE.match(s):
            raise ValueError(f"Unsafe remote token for raw SSH streaming: {tok!r}")
        validated.append(s)
    argv = [
        "ssh",
        "-o",
        "BatchMode=yes",
        "-o",
        "ServerAliveInterval=15",
        "-o",
        "ServerAliveCountMax=3",
        "-o",
        f"ConnectTimeout={connect_timeout}",
        "-T",
    ]
    argv.extend(extra_ssh_opts)
    argv.extend(["--", worker, *validated])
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
