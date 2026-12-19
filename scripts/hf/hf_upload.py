#!/usr/bin/env python3
"""Resumable, bandwidth-throttled, retry-hardened HuggingFace weight uploader.

Designed for multi-hundred-GiB weight uploads over slow residential uplinks
(unattended weekend runs with automatic checkpoint resume after ISP drops).

Key properties:
  - Token safety: reads credentials ONLY from environment variables (default
    HF_TOKEN, fallback HUGGING_FACE_HUB_TOKEN) or an inherited file descriptor
    (--token-fd). Never accepts raw tokens in CLI flags and redacts `hf_*`
    substrings from all logs and checkpoint error strings.
  - Resumable atomic checkpointing: writes checkpoint JSON via tmp + fsync +
    os.replace after every committed file/batch so restarts skip already-uploaded
    files whose SHA-256 and byte size match.
  - Predictable rate limiting: token-bucket BinaryIO wrapper (`ThrottledBinaryFile`)
    paces actual upload bytes cleanly without slowing down pre-upload SHA-256
    hashing. Automatically sets `HF_HUB_DISABLE_XET=1` when `--rate-limit-mbps > 0`
    so HTTP LFS transfer obeys the Python rate limiter.
  - Zero-network `--dry-run`: validates manifest, checkpoint state, upload order,
    batching, and ETA without importing/calling remote HuggingFace endpoints.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import random
import re
import signal
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Protocol

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from hf_manifest import (
    GROUP_UPLOAD_PRIORITY,
    MANIFEST_META_FILES,
    build_manifest,
    estimate_upload_hours,
    sha256_file,
)

CHECKPOINT_SCHEMA_VERSION = "1.0"
HF_TOKEN_RE = re.compile(r"hf_[A-Za-z0-9]{10,}")
BEARER_RE = re.compile(r"(Bearer\s+)[A-Za-z0-9._\-]{10,}", re.IGNORECASE)
FORBIDDEN_TOKEN_FLAGS = ("--token", "--hf-token", "--api-key")


def redact_secrets(text: str) -> str:
    """Scrub any HuggingFace or Bearer tokens from log/checkpoint text."""
    text = HF_TOKEN_RE.sub("hf_[REDACTED]", text)
    text = BEARER_RE.sub(r"\1[REDACTED]", text)
    return text


def resolve_token(
    *,
    token_env: str = "HF_TOKEN",
    token_fd: int | None = None,
    dry_run: bool = False,
) -> str | None:
    """Read HF token safely from env var or inherited FD (never CLI args)."""
    if token_fd is not None:
        with os.fdopen(os.dup(token_fd), "r", encoding="utf-8") as fh:
            tok = fh.read().strip()
        if tok:
            return tok
        if dry_run:
            return None
        raise RuntimeError(f"Token FD {token_fd} was empty")

    for var in (token_env, "HUGGING_FACE_HUB_TOKEN"):
        val = os.environ.get(var, "").strip()
        if val:
            return val

    if dry_run:
        return None
    raise RuntimeError(
        f"Missing HuggingFace token: set {token_env} (or HUGGING_FACE_HUB_TOKEN) "
        "in the process environment or pass --token-fd. Never pass tokens as CLI flags."
    )


class TokenBucket:
    """Deterministic byte-level token bucket rate limiter with injectable clock/sleep."""

    def __init__(
        self,
        rate_bytes_per_sec: float,
        *,
        burst_bytes: float | None = None,
        monotonic_fn: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        if rate_bytes_per_sec <= 0:
            raise ValueError("rate_bytes_per_sec must be > 0")
        self.rate = float(rate_bytes_per_sec)
        self.capacity = float(burst_bytes if burst_bytes is not None else max(65536.0, self.rate * 0.25))
        self.tokens = self.capacity
        self._monotonic = monotonic_fn
        self._sleep = sleep_fn
        self._last = self._monotonic()

    def consume(self, nbytes: int) -> float:
        """Consume `nbytes` tokens, sleeping if required; returns total seconds slept."""
        if nbytes <= 0:
            return 0.0
        slept = 0.0
        remaining = float(nbytes)
        while remaining > 0:
            now = self._monotonic()
            elapsed = max(0.0, now - self._last)
            self._last = now
            self.tokens = min(self.capacity, self.tokens + elapsed * self.rate)

            take = min(remaining, self.capacity)
            if self.tokens >= take:
                self.tokens -= take
                remaining -= take
                continue

            deficit = take - self.tokens
            wait_s = deficit / self.rate
            self._sleep(wait_s)
            slept += wait_s
            now2 = self._monotonic()
            elapsed2 = max(0.0, now2 - self._last)
            self._last = now2
            self.tokens = min(self.capacity, self.tokens + elapsed2 * self.rate)
            # Guard against mock clocks that do not advance during sleep.
            if self.tokens < take:
                self.tokens = 0.0
            else:
                self.tokens -= take
            remaining -= take
        return slept


class ThrottledBinaryFile(io.BufferedIOBase):
    """Seekable io.BufferedIOBase wrapper pacing reads through a TokenBucket.

    Start with `throttle_enabled=False` so `CommitOperationAdd.__post_init__`
    hashes the local file at full NVMe speed, then enable throttling before
    passing the operation to `HfApi.create_commit`.
    """

    def __init__(
        self,
        path: Path,
        bucket: TokenBucket | None,
        *,
        throttle_enabled: bool = False,
        chunk_bytes: int = 256 << 10,
    ) -> None:
        super().__init__()
        self._path = Path(path)
        self._fh = self._path.open("rb")
        self._bucket = bucket
        self.throttle_enabled = throttle_enabled
        self._chunk_bytes = max(16 << 10, int(chunk_bytes))
        self.bytes_throttled = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._fh.tell()

    def seek(self, offset: int, whence: int = os.SEEK_SET) -> int:
        return self._fh.seek(offset, whence)

    def read(self, size: int | None = -1) -> bytes:
        if not self.throttle_enabled or self._bucket is None:
            return self._fh.read(-1 if size is None else size)
        if size is None or size < 0:
            chunks: list[bytes] = []
            while True:
                data = self._fh.read(self._chunk_bytes)
                if not data:
                    break
                self._bucket.consume(len(data))
                self.bytes_throttled += len(data)
                chunks.append(data)
            return b"".join(chunks)
        if size == 0:
            return b""
        if size <= self._chunk_bytes:
            data = self._fh.read(size)
            if data:
                self._bucket.consume(len(data))
                self.bytes_throttled += len(data)
            return data
        out: list[bytes] = []
        remaining = size
        while remaining > 0:
            data = self._fh.read(min(remaining, self._chunk_bytes))
            if not data:
                break
            self._bucket.consume(len(data))
            self.bytes_throttled += len(data)
            out.append(data)
            remaining -= len(data)
        return b"".join(out)

    def read1(self, size: int = -1) -> bytes:
        if size < 0 or size > self._chunk_bytes:
            size = self._chunk_bytes
        return self.read(size)

    def close(self) -> None:
        if not self._fh.closed:
            self._fh.close()
        super().close()


@dataclass(frozen=True)
class UploadItem:
    path_in_repo: str
    local_path: Path
    size_bytes: int
    sha256: str
    group: str
    priority: int


class UploadBackend(Protocol):
    def ensure_repo(self, repo_id: str, *, private: bool, revision: str) -> None: ...

    def remote_file_oids(self, repo_id: str, *, revision: str) -> dict[str, tuple[str, int]]: ...

    def commit_batch(
        self,
        repo_id: str,
        items: list[UploadItem],
        *,
        revision: str,
        commit_message: str,
        bucket: TokenBucket | None,
    ) -> str: ...


class HuggingFaceHubBackend:
    """Production backend backed by huggingface_hub.HfApi."""

    def __init__(self, token: str, *, rate_limit_mbps: float, repo_type: str = "model") -> None:
        if rate_limit_mbps > 0:
            # Force HTTP LFS upload path so ThrottledBinaryFile controls exact uplink Mbps.
            os.environ["HF_HUB_DISABLE_XET"] = "1"
        from huggingface_hub import (  # type: ignore[import-untyped]
            CommitOperationAdd,
            HfApi,
        )

        self._CommitOperationAdd = CommitOperationAdd
        self._api = HfApi(token=token)
        self._repo_type = repo_type
        self._rate_limit_mbps = rate_limit_mbps

    def ensure_repo(self, repo_id: str, *, private: bool, revision: str) -> None:
        self._api.create_repo(
            repo_id=repo_id,
            repo_type=self._repo_type,
            private=private,
            exist_ok=True,
        )
        if revision and revision != "main":
            self._api.create_branch(
                repo_id=repo_id,
                repo_type=self._repo_type,
                branch=revision,
                exist_ok=True,
            )

    def remote_file_oids(self, repo_id: str, *, revision: str) -> dict[str, tuple[str, int]]:
        """Map repo path -> (lfs_sha256_or_blob_oid, size_bytes) for remote skip checks."""
        out: dict[str, tuple[str, int]] = {}
        try:
            tree = self._api.list_repo_tree(
                repo_id=repo_id,
                repo_type=self._repo_type,
                revision=revision,
                recursive=True,
                expand=False,
            )
        except Exception:  # noqa: BLE001 - best-effort remote OID skip check
            return out
        for entry in tree:
            path = getattr(entry, "path", None)
            if not path:
                continue
            size = int(getattr(entry, "size", 0) or 0)
            lfs = getattr(entry, "lfs", None)
            if lfs is not None:
                oid = getattr(lfs, "sha256", None) or (lfs.get("sha256") if isinstance(lfs, dict) else None)
            else:
                oid = getattr(entry, "blob_id", None)
            if oid:
                out[str(path)] = (str(oid).lower(), size)
        return out

    def commit_batch(
        self,
        repo_id: str,
        items: list[UploadItem],
        *,
        revision: str,
        commit_message: str,
        bucket: TokenBucket | None,
    ) -> str:
        handles: list[ThrottledBinaryFile] = []
        ops = []
        try:
            for item in items:
                if bucket is not None:
                    tf = ThrottledBinaryFile(item.local_path, bucket, throttle_enabled=False)
                    handles.append(tf)
                    op = self._CommitOperationAdd(
                        path_in_repo=item.path_in_repo,
                        path_or_fileobj=tf,
                    )
                    tf.seek(0)
                    tf.throttle_enabled = True
                    ops.append(op)
                else:
                    ops.append(
                        self._CommitOperationAdd(
                            path_in_repo=item.path_in_repo,
                            path_or_fileobj=str(item.local_path),
                        )
                    )
            info = self._api.create_commit(
                repo_id=repo_id,
                repo_type=self._repo_type,
                revision=revision,
                operations=ops,
                commit_message=commit_message,
                num_threads=1 if bucket is not None else 2,
            )
            return str(getattr(info, "oid", "") or "")
        finally:
            for tf in handles:
                tf.close()


class CheckpointStore:
    """Crash-safe atomic JSON checkpoint store."""

    def __init__(self, path: Path, repo_id: str, revision: str) -> None:
        self.path = path
        self.data: dict[str, object] = {
            "schema_version": CHECKPOINT_SCHEMA_VERSION,
            "repo_id": repo_id,
            "revision": revision,
            "updated_at": "",
            "files": {},
        }
        if path.is_file():
            loaded = json.loads(path.read_text(encoding="utf-8"))
            prev_repo = loaded.get("repo_id")
            prev_rev = loaded.get("revision")
            if prev_repo and prev_repo != repo_id:
                raise ValueError(
                    f"Checkpoint {path} belongs to repo_id={prev_repo!r}, not {repo_id!r}. "
                    "Use a distinct --checkpoint-file per target repo."
                )
            if prev_rev and prev_rev != revision:
                raise ValueError(
                    f"Checkpoint {path} belongs to revision={prev_rev!r}, not {revision!r}."
                )
            self.data = loaded
            self.data.setdefault("files", {})

    def is_uploaded(self, item: UploadItem) -> bool:
        files = self.data["files"]
        assert isinstance(files, dict)
        rec = files.get(item.path_in_repo)
        if not isinstance(rec, dict):
            return False
        return (
            rec.get("status") == "uploaded"
            and rec.get("sha256") == item.sha256
            and int(rec.get("size_bytes", -1)) == item.size_bytes
        )

    def mark_uploaded(self, item: UploadItem, commit_oid: str, attempts: int) -> None:
        files = self.data["files"]
        assert isinstance(files, dict)
        now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        files[item.path_in_repo] = {
            "status": "uploaded",
            "sha256": item.sha256,
            "size_bytes": item.size_bytes,
            "group": item.group,
            "commit_oid": commit_oid,
            "attempts": attempts,
            "updated_at": now,
        }
        self.data["updated_at"] = now
        self.save()

    def mark_failed(self, item: UploadItem, error: str, attempts: int) -> None:
        files = self.data["files"]
        assert isinstance(files, dict)
        now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        files[item.path_in_repo] = {
            "status": "failed",
            "sha256": item.sha256,
            "size_bytes": item.size_bytes,
            "group": item.group,
            "attempts": attempts,
            "last_error": redact_secrets(error)[:500],
            "updated_at": now,
        }
        self.data["updated_at"] = now
        self.save()

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(f".{self.path.name}.{os.getpid()}.tmp")
        payload = json.dumps(self.data, indent=2, sort_keys=True) + "\n"
        with tmp.open("w", encoding="utf-8") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, self.path)


def load_upload_items(
    stage_dir: Path,
    manifest_path: Path,
    *,
    include_groups: set[str] | None = None,
    include_manifest_files: bool = True,
) -> list[UploadItem]:
    """Load ordered upload items from manifest.json and verify local files exist."""
    stage_dir = stage_dir.resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    items: list[UploadItem] = []

    for entry in manifest.get("files", []):
        rel = str(entry["path"])
        group = str(entry.get("group", "other"))
        if include_groups and group not in include_groups:
            continue
        local = stage_dir / rel
        if not local.is_file():
            raise FileNotFoundError(f"Manifest entry missing on disk: {local}")
        actual_size = local.stat().st_size
        want_size = int(entry["size_bytes"])
        if actual_size != want_size:
            raise ValueError(
                f"Size changed since manifest build for {rel}: got {actual_size}, expected {want_size}"
            )
        items.append(
            UploadItem(
                path_in_repo=rel,
                local_path=local,
                size_bytes=want_size,
                sha256=str(entry["sha256"]).lower(),
                group=group,
                priority=int(entry.get("priority", GROUP_UPLOAD_PRIORITY.get(group, 99))),
            )
        )

    if include_manifest_files and (not include_groups or "metadata" in include_groups):
        for meta_name in sorted(MANIFEST_META_FILES):
            meta_path = stage_dir / meta_name
            if meta_path.is_file():
                digest, size_bytes = sha256_file(meta_path)
                items.append(
                    UploadItem(
                        path_in_repo=meta_name,
                        local_path=meta_path,
                        size_bytes=size_bytes,
                        sha256=digest,
                        group="metadata",
                        # Upload manifest.json + SHA256SUMS.txt LAST so partial runs never
                        # advertise an incomplete shard set as finalized.
                        priority=95,
                    )
                )

    items.sort(key=lambda it: (it.priority, it.size_bytes, it.path_in_repo))
    return items


def build_commit_batches(
    items: list[UploadItem],
    *,
    max_batch_files: int = 4,
    max_batch_bytes: int = 4 << 30,
) -> list[list[UploadItem]]:
    """Group pending items into commit batches to stay well below HF commit rate limits."""
    batches: list[list[UploadItem]] = []
    cur: list[UploadItem] = []
    cur_bytes = 0
    cur_group: str | None = None

    for item in items:
        exceeds = (
            len(cur) >= max_batch_files
            or (cur and cur_bytes + item.size_bytes > max_batch_bytes)
            or (cur and cur_group != item.group)
        )
        if exceeds:
            batches.append(cur)
            cur = []
            cur_bytes = 0
        cur.append(item)
        cur_bytes += item.size_bytes
        cur_group = item.group
    if cur:
        batches.append(cur)
    return batches


def run_upload(
    *,
    stage_dir: Path,
    manifest_path: Path,
    repo_id: str,
    revision: str,
    checkpoint_path: Path,
    rate_limit_mbps: float,
    dry_run: bool,
    private: bool,
    include_groups: set[str] | None = None,
    max_retries: int = 8,
    backoff_base: float = 5.0,
    backoff_max: float = 300.0,
    max_batch_files: int = 4,
    max_batch_bytes: int = 4 << 30,
    check_remote: bool = True,
    backend: UploadBackend | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    jitter_fn: Callable[[float, float], float] = random.uniform,
) -> dict[str, object]:
    """Execute resumable, throttled, retry-hardened upload (or dry-run plan)."""
    items = load_upload_items(stage_dir, manifest_path, include_groups=include_groups)
    ckpt = CheckpointStore(checkpoint_path, repo_id=repo_id, revision=revision)

    pending: list[UploadItem] = []
    skipped_ckpt = 0
    skipped_remote = 0

    for item in items:
        if ckpt.is_uploaded(item):
            skipped_ckpt += 1
        else:
            pending.append(item)

    total_bytes = sum(it.size_bytes for it in items)
    pending_bytes = sum(it.size_bytes for it in pending)
    batches = build_commit_batches(
        pending,
        max_batch_files=max_batch_files,
        max_batch_bytes=max_batch_bytes,
    )

    if dry_run:
        eta_h = estimate_upload_hours(pending_bytes, rate_limit_mbps) if rate_limit_mbps > 0 else 0.0
        plan = {
            "mode": "dry-run",
            "repo_id": repo_id,
            "revision": revision,
            "private": private,
            "checkpoint_file": str(checkpoint_path),
            "rate_limit_mbps": rate_limit_mbps,
            "total_files": len(items),
            "skipped_checkpoint": skipped_ckpt,
            "pending_files": len(pending),
            "pending_bytes": pending_bytes,
            "pending_gib": round(pending_bytes / (1024**3), 4),
            "total_bytes": total_bytes,
            "commit_batches": len(batches),
            "estimated_hours": round(eta_h, 2) if rate_limit_mbps > 0 else None,
            "batches": [
                {
                    "index": idx + 1,
                    "group": b[0].group,
                    "files": [x.path_in_repo for x in b],
                    "bytes": sum(x.size_bytes for x in b),
                }
                for idx, b in enumerate(batches)
            ],
        }
        return plan

    if backend is None:
        raise RuntimeError("No upload backend provided for live upload")

    stop_requested = False

    def _handle_stop(signum: int, _frame: object) -> None:
        nonlocal stop_requested
        stop_requested = True
        print(
            f"\n[hf_upload] Signal {signum} received; stopping cleanly after current commit...",
            file=sys.stderr,
            flush=True,
        )

    prev_int = signal.getsignal(signal.SIGINT)
    prev_term = signal.getsignal(signal.SIGTERM)
    try:
        signal.signal(signal.SIGINT, _handle_stop)
        signal.signal(signal.SIGTERM, _handle_stop)
    except ValueError:
        # Running inside a non-main thread (e.g. unit test harness).
        prev_int = prev_term = None

    try:
        backend.ensure_repo(repo_id, private=private, revision=revision)

        if check_remote and pending:
            remote_oids = backend.remote_file_oids(repo_id, revision=revision)
            still_pending: list[UploadItem] = []
            for item in pending:
                rem = remote_oids.get(item.path_in_repo)
                if rem is not None and rem[0] == item.sha256 and rem[1] == item.size_bytes:
                    ckpt.mark_uploaded(item, commit_oid="remote-verified", attempts=0)
                    skipped_remote += 1
                else:
                    still_pending.append(item)
            pending = still_pending
            batches = build_commit_batches(
                pending,
                max_batch_files=max_batch_files,
                max_batch_bytes=max_batch_bytes,
            )

        bucket = (
            TokenBucket((rate_limit_mbps * 1_000_000.0) / 8.0)
            if rate_limit_mbps > 0
            else None
        )

        uploaded_files = 0
        uploaded_bytes = 0
        for idx, batch in enumerate(batches, start=1):
            if stop_requested:
                break
            label = (
                batch[0].path_in_repo
                if len(batch) == 1
                else f"{batch[0].group} ({len(batch)} files: {batch[0].path_in_repo} .. {batch[-1].path_in_repo})"
            )
            commit_msg = f"Upload {label}"
            attempt = 0
            while True:
                attempt += 1
                try:
                    oid = backend.commit_batch(
                        repo_id,
                        batch,
                        revision=revision,
                        commit_message=commit_msg,
                        bucket=bucket,
                    )
                    for item in batch:
                        ckpt.mark_uploaded(item, commit_oid=oid, attempts=attempt)
                        uploaded_files += 1
                        uploaded_bytes += item.size_bytes
                    print(
                        f"[hf_upload] [{idx}/{len(batches)}] committed {label} "
                        f"({sum(x.size_bytes for x in batch) / (1024**2):.1f} MiB, oid={oid[:12] or 'ok'})",
                        flush=True,
                    )
                    break
                except Exception as exc:
                    safe_err = redact_secrets(f"{type(exc).__name__}: {exc}")
                    if attempt > max_retries:
                        for item in batch:
                            ckpt.mark_failed(item, safe_err, attempts=attempt)
                        raise RuntimeError(
                            f"Upload failed permanently for {label} after {attempt} attempt(s): {safe_err}"
                        ) from exc
                    delay = min(backoff_max, backoff_base * (2 ** (attempt - 1)))
                    delay *= jitter_fn(0.8, 1.2)
                    print(
                        f"[hf_upload] Retry {attempt}/{max_retries} for {label} in {delay:.1f}s: {safe_err}",
                        file=sys.stderr,
                        flush=True,
                    )
                    sleep_fn(delay)

        return {
            "mode": "live",
            "repo_id": repo_id,
            "revision": revision,
            "stopped_early": stop_requested,
            "total_files": len(items),
            "skipped_checkpoint": skipped_ckpt,
            "skipped_remote": skipped_remote,
            "uploaded_files": uploaded_files,
            "uploaded_bytes": uploaded_bytes,
            "checkpoint_file": str(checkpoint_path),
        }
    finally:
        if prev_int is not None:
            signal.signal(signal.SIGINT, prev_int)
        if prev_term is not None:
            signal.signal(signal.SIGTERM, prev_term)


def _guard_no_raw_token_flags(argv: list[str]) -> None:
    for arg in argv:
        flag = arg.split("=", 1)[0]
        if flag in FORBIDDEN_TOKEN_FLAGS:
            raise SystemExit(
                f"ERROR: Refusing {flag!r} on CLI (tokens must never appear in process arguments/logs). "
                "Provide HF_TOKEN in the environment or use --token-fd."
            )
        if HF_TOKEN_RE.search(arg):
            raise SystemExit(
                "ERROR: Refusing argument containing an hf_* token literal. "
                "Provide HF_TOKEN in the environment or use --token-fd."
            )


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    _guard_no_raw_token_flags(raw_argv)

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage-dir", type=Path, required=True, help="Directory holding staged HF files")
    ap.add_argument("--repo-id", required=True, help="Target HuggingFace repo ID (e.g. mordor-forge/DeepSeek-V4.1-Flash-1214-2xSpark-FP8)")
    ap.add_argument("--revision", default="main", help="Target HF branch/revision (default: main)")
    ap.add_argument("--manifest", type=Path, default=None, help="Path to manifest.json (default: <stage-dir>/manifest.json)")
    ap.add_argument("--build-manifest", action="store_true", help="Build manifest.json + SHA256SUMS.txt before uploading")
    ap.add_argument(
        "--checkpoint-file",
        type=Path,
        default=None,
        help="Atomic JSON checkpoint path for resumable uploads (default: <stage-dir>/.hf-upload-checkpoint.json)",
    )
    ap.add_argument(
        "--rate-limit-mbps",
        type=float,
        default=20.0,
        help="Upload speed cap in Mbps (decimal megabits/s; 0 = uncapped, default: 20.0 for slow residential uplink)",
    )
    ap.add_argument("--include-group", action="append", default=[], help="Restrict upload to specific group(s) (repeatable)")
    ap.add_argument("--max-retries", type=int, default=8, help="Max retries per commit batch on transient failure")
    ap.add_argument("--backoff-base", type=float, default=5.0, help="Initial retry backoff in seconds")
    ap.add_argument("--backoff-max", type=float, default=300.0, help="Maximum retry backoff in seconds")
    ap.add_argument("--max-batch-files", type=int, default=4, help="Max files grouped into one HF commit")
    ap.add_argument("--max-batch-gib", type=float, default=4.0, help="Max GiB grouped into one HF commit")
    ap.add_argument("--private", action="store_true", help="Create/keep target HF repo private until launch flip")
    ap.add_argument("--no-remote-check", action="store_true", help="Skip initial remote tree OID check")
    ap.add_argument("--token-env", default="HF_TOKEN", help="Environment variable holding HF token (default: HF_TOKEN)")
    ap.add_argument("--token-fd", type=int, default=None, help="Read HF token from an open file descriptor")
    ap.add_argument("--dry-run", action="store_true", help="Plan & validate without touching network or HF API")
    args = ap.parse_args(raw_argv)

    if args.rate_limit_mbps < 0:
        ap.error("--rate-limit-mbps must be >= 0")

    stage_dir = args.stage_dir.resolve()
    manifest_path = args.manifest or (stage_dir / "manifest.json")
    checkpoint_path = args.checkpoint_file or (stage_dir / ".hf-upload-checkpoint.json")

    if args.build_manifest:
        build_manifest(stage_dir, repo_id=args.repo_id)

    if not manifest_path.is_file():
        print(
            f"ERROR: Manifest not found at {manifest_path}. Run scripts/hf/hf_manifest.py build "
            "or pass --build-manifest.",
            file=sys.stderr,
        )
        return 2

    include_groups = set(args.include_group) if args.include_group else None
    backend: UploadBackend | None = None
    if not args.dry_run:
        token = resolve_token(token_env=args.token_env, token_fd=args.token_fd, dry_run=False)
        assert token is not None
        backend = HuggingFaceHubBackend(token, rate_limit_mbps=args.rate_limit_mbps)

    result = run_upload(
        stage_dir=stage_dir,
        manifest_path=manifest_path,
        repo_id=args.repo_id,
        revision=args.revision,
        checkpoint_path=checkpoint_path,
        rate_limit_mbps=args.rate_limit_mbps,
        dry_run=args.dry_run,
        private=args.private,
        include_groups=include_groups,
        max_retries=args.max_retries,
        backoff_base=args.backoff_base,
        backoff_max=args.backoff_max,
        max_batch_files=args.max_batch_files,
        max_batch_bytes=int(args.max_batch_gib * (1024**3)),
        check_remote=not args.no_remote_check,
        backend=backend,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
