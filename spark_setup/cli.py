"""Main CLI entrypoint for spark-setup (doctor, plan, wizard, download-plan, fetch, build-engine, start, stop, status)."""
from __future__ import annotations

import argparse
import json
import os
import secrets
import signal
import sys
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from . import __version__
from .config import ClusterConfig
from .defaults import (
    DEFAULT_TENSORFOLD_FORK_TAG,
    DEFAULT_TENSORFOLD_FORK_URL,
    EXIT_FAIL,
    EXIT_OK,
    EXIT_USAGE,
    VALID_LOOP_DEPTHS,
    VALID_LOOP_MODES,
    VALID_RUNTIMES,
    WEIGHT_PROFILES,
)
from .doctor import format_doctor_report, run_doctor
from .manifest import load_manifest
from .plan import (
    build_deployment_plan,
    format_deployment_plan,
    format_deployment_plan_json,
)
from .runtime import (
    build_engine_image_argv,
    build_image_transfer_spec,
    build_rank0_run_argv,
    build_rank1_run_argv,
    check_image_present_local,
    check_image_present_remote,
    evaluate_stop_results,
    fetch_container_logs,
    format_http_url,
    resolve_runtime,
    stop_cluster,
    transfer_image_to_worker,
)
from .ssh import (
    CommandRunner,
    SubprocessRunner,
    build_posix_exec_script,
    posix_join,
    run_remote_posix,
)
from .wizard import (
    build_download_plan,
    execute_download_plan,
    format_config_summary,
    format_download_plan,
    format_download_plan_json,
    run_interactive_wizard,
)


class _StartupInterrupted(BaseException):
    """Internal exception raised when SIGTERM arrives during cluster startup."""


def default_repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def default_config_path(repo_root: Path) -> Path:
    env_override = os.environ.get("CONFIG_ENV")
    if env_override:
        return Path(env_override)
    return repo_root / "scripts" / "config.env"


def _load_or_default_config(config_arg: str | None, repo_root: Path, *, require_exists: bool = False) -> ClusterConfig:
    path = Path(config_arg) if config_arg else default_config_path(repo_root)
    if path.is_file():
        return ClusterConfig.load(path)
    if require_exists:
        raise FileNotFoundError(
            f"Config file not found: {path}. Run `./scripts/spark-setup wizard` or copy scripts/config.env.example."
        )
    return ClusterConfig()


def _apply_common_overrides(cfg: ClusterConfig, args: argparse.Namespace) -> None:
    if getattr(args, "worker", None) or getattr(args, "ssh_user", None) or getattr(args, "worker_ip", None):
        cfg.set_worker_target(
            worker=getattr(args, "worker", None),
            ssh_user=getattr(args, "ssh_user", None),
            worker_addr=getattr(args, "worker_ip", None),
        )
    if getattr(args, "master_ip", None):
        cfg.master_addr = args.master_ip
    if getattr(args, "runtime", None):
        cfg.set_runtime_override(args.runtime)
    if getattr(args, "cdi_device", None):
        cfg.cdi_gpu_device = args.cdi_device
    if getattr(args, "socket_ifname", None):
        cfg.socket_ifname = args.socket_ifname
    if getattr(args, "rdma_hcas", None):
        cfg.rdma_hcas = args.rdma_hcas
    if getattr(args, "rdma_gid_index", None) is not None:
        cfg.rdma_gid_index = args.rdma_gid_index
    if getattr(args, "port", None) is not None:
        cfg.port = args.port
    if getattr(args, "host", None):
        cfg.host = args.host
    if getattr(args, "image", None):
        cfg.image = args.image
    if getattr(args, "hf_repo", None):
        cfg.hf_weights_repo = args.hf_repo
    if getattr(args, "engram_repo", None):
        cfg.engram_repo = args.engram_repo
    if getattr(args, "weight_profile", None):
        cfg.weight_profile = args.weight_profile
        spec = WEIGHT_PROFILES.get(args.weight_profile)
        if spec:
            cfg.mode = spec.mode
            cfg.env_profile = spec.env_profile
    if getattr(args, "model_root", None):
        cfg.apply_model_root(args.model_root)
    if getattr(args, "spill_dir", None):
        cfg.r0_spill_dir = args.spill_dir
        cfg.r1_spill_dir = args.spill_dir
    if getattr(args, "context", None) is not None:
        cfg.context_tokens = args.context
    if getattr(args, "kv_pool", None) is not None:
        cfg.kv_pool_tokens = args.kv_pool
    if getattr(args, "prompt_cache_gib", None) is not None:
        cfg.prompt_cache_gib = args.prompt_cache_gib
    if getattr(args, "spill_gib", None) is not None:
        cfg.nvme_spill_gib = args.spill_gib
    if getattr(args, "spill_min_free_gib", None) is not None:
        cfg.spill_min_free_gib = args.spill_min_free_gib
    if getattr(args, "moe_top_p", None) is not None:
        cfg.moe_top_p = args.moe_top_p
    if getattr(args, "experimental_looping", False):
        cfg.experimental_looping = True
        if cfg.loop_depth == 1:
            cfg.loop_depth = 2
        if cfg.loop_mode == "off":
            cfg.loop_mode = "auto"
    if getattr(args, "loop_mode", None):
        cfg.loop_mode = args.loop_mode
    if getattr(args, "loop_depth", None) is not None:
        cfg.loop_depth = args.loop_depth
        if args.loop_depth >= 2:
            cfg.experimental_looping = True
            if cfg.loop_mode == "off":
                cfg.loop_mode = "auto"
    if getattr(args, "loop_adapter_dir", None):
        cfg.loop_adapter_dir = args.loop_adapter_dir
    if getattr(args, "litetree_path", None):
        cfg.litetree_path = args.litetree_path
    if getattr(args, "no_loop_tree3", False):
        cfg.loop_tree3 = False
    if getattr(args, "enable_carveout", False):
        cfg.enable_carveout = True
    if getattr(args, "fork_url", None):
        cfg.tensorfold_fork_url = args.fork_url
    if getattr(args, "fork_tag", None):
        old_tag = cfg.tensorfold_fork_tag
        cfg.tensorfold_fork_tag = args.fork_tag
        if not getattr(args, "image", None) and cfg.image.endswith(f":{old_tag}"):
            cfg.image = f"{cfg.image.rsplit(':', 1)[0]}:{args.fork_tag}"


def _ensure_api_key_file(path: Path) -> None:
    """Create API key file atomically with strict 0600 permissions; repair empty or wide-mode files (P2-07)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        token = (secrets.token_urlsafe(32) + "\n").encode("utf-8")
        try:
            fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            try:
                os.write(fd, token)
            finally:
                os.close(fd)
            os.chmod(path, 0o600)
            return
        except FileExistsError:
            pass

    if not path.is_file():
        raise ValueError(f"API_KEY_FILE path exists and is not a regular file: {path}")

    existing = path.read_text(encoding="utf-8").strip()
    if not existing:
        tmp_path = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        token = (secrets.token_urlsafe(32) + "\n").encode("utf-8")
        fd = os.open(str(tmp_path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            os.write(fd, token)
        finally:
            os.close(fd)
        os.chmod(tmp_path, 0o600)
        os.replace(tmp_path, path)
    else:
        st_mode = path.stat().st_mode & 0o777
        if st_mode & 0o077:
            os.chmod(path, 0o600)


def _validate_ignoring_env_profile(cfg: ClusterConfig) -> list[str]:
    """Validate cluster/runtime/serving fields without blocking on ENV_PROFILE existence."""
    return [e for e in cfg.validate() if not e.startswith("ENV_PROFILE is missing or unreadable:")]


def _is_container_running(status_text: str) -> bool:
    """Return True iff `podman/docker ps --format '{{.Status}}'` reports a running container."""
    return status_text.strip().lower().startswith("up")


def _cmd_doctor(args: argparse.Namespace, repo_root: Path, runner: CommandRunner) -> int:
    cfg = _load_or_default_config(args.config, repo_root, require_exists=bool(args.config))
    _apply_common_overrides(cfg, args)
    # Let run_doctor report missing ENV_PROFILE cleanly as a structured FAIL check (P0-10)
    errors = _validate_ignoring_env_profile(cfg)
    if errors:
        print("Invalid configuration:\n- " + "\n- ".join(errors), file=sys.stderr)
        return EXIT_USAGE
    manifest = load_manifest(args.manifest, repo_root=repo_root) if getattr(args, "manifest", None) else load_manifest(repo_root=repo_root)
    report = run_doctor(
        cfg,
        runner=runner,
        strict=args.strict,
        require_carveout=args.require_carveout or cfg.enable_carveout,
        skip_worker=args.skip_worker,
        repo_root=repo_root,
        manifest=manifest,
    )
    if args.json:
        print(report.to_json())
    else:
        print(format_doctor_report(report))
    return report.exit_code


def _cmd_plan(args: argparse.Namespace, repo_root: Path) -> int:
    cfg = _load_or_default_config(args.config, repo_root, require_exists=bool(args.config))
    _apply_common_overrides(cfg, args)
    errors = cfg.validate(repo_root=repo_root)
    if errors:
        print("Configuration validation failed:\n- " + "\n- ".join(errors), file=sys.stderr)
        return EXIT_USAGE
    manifest = load_manifest(args.manifest, repo_root=repo_root) if getattr(args, "manifest", None) else load_manifest(repo_root=repo_root)
    plan = build_deployment_plan(
        cfg,
        repo_root=repo_root,
        manifest=manifest,
        local_only=getattr(args, "local_only", False),
    )
    if args.json:
        print(format_deployment_plan_json(plan))
    else:
        print(format_deployment_plan(plan))
    return EXIT_OK


def _cmd_wizard(args: argparse.Namespace, repo_root: Path) -> int:
    base_path = args.from_config or (str(default_config_path(repo_root)) if default_config_path(repo_root).is_file() else None)
    cfg = ClusterConfig.load(Path(base_path)) if base_path else ClusterConfig()
    _apply_common_overrides(cfg, args)

    if not args.non_interactive:
        try:
            cfg = run_interactive_wizard(cfg)
        except (KeyboardInterrupt, EOFError):
            print("\nWizard cancelled.", file=sys.stderr)
            return EXIT_USAGE
        except ValueError as exc:
            print(str(exc), file=sys.stderr)
            return EXIT_USAGE
    else:
        errors = cfg.validate(repo_root=repo_root)
        if errors:
            print("Configuration validation failed:\n- " + "\n- ".join(errors), file=sys.stderr)
            return EXIT_USAGE

    out_path = Path(args.output) if args.output else default_config_path(repo_root)
    if args.dry_run:
        print(format_config_summary(cfg))
        print(f"\n[dry-run] Would write {out_path}:\n")
        print(cfg.to_env_text())
        return EXIT_OK

    cfg.save_env(out_path)
    if args.json_out:
        cfg.save_json(Path(args.json_out))
    print(format_config_summary(cfg))
    print(f"\nSaved configuration to {out_path}")
    if args.json_out:
        print(f"Saved JSON configuration to {args.json_out}")
    print("\nNext steps:")
    print(f"  1. Run read-only preflight:  ./scripts/spark-setup doctor --config {out_path}")
    print(f"  2. Review full deploy plan:  ./scripts/spark-setup plan --config {out_path}")
    print(f"  3. View weight staging plan: ./scripts/spark-setup download-plan --config {out_path}")
    print(f"  4. Build & sync engine img:  ./scripts/spark-setup build-engine --config {out_path} --dry-run")
    print(f"  5. Dry-run launch commands:  ./scripts/spark-setup start --config {out_path} --dry-run")
    return EXIT_OK


def _cmd_download_plan(args: argparse.Namespace, repo_root: Path, runner: CommandRunner) -> int:
    cfg = _load_or_default_config(args.config, repo_root, require_exists=bool(args.config))
    _apply_common_overrides(cfg, args)
    errors = _validate_ignoring_env_profile(cfg)
    if errors:
        print("Configuration validation failed:\n- " + "\n- ".join(errors), file=sys.stderr)
        return EXIT_USAGE

    if getattr(args, "execute", False):
        if args.dry_run and args.json:
            plan = build_download_plan(cfg)
            print(format_download_plan_json(plan))
            return EXIT_OK
        return execute_download_plan(
            cfg,
            runner,
            dry_run=bool(args.dry_run),
            skip_engram=bool(getattr(args, "skip_engram", False)),
            skip_verify=bool(getattr(args, "skip_verify", False)),
            skip_wire=bool(getattr(args, "skip_wire", False)),
            sync_worker=bool(getattr(args, "sync_worker", False)),
        )

    plan = build_download_plan(cfg)
    if args.json:
        print(format_download_plan_json(plan))
    else:
        print(format_download_plan(plan))
    return EXIT_OK


def _cmd_fetch(args: argparse.Namespace, repo_root: Path, runner: CommandRunner) -> int:
    cfg = _load_or_default_config(args.config, repo_root, require_exists=bool(args.config))
    _apply_common_overrides(cfg, args)
    errors = _validate_ignoring_env_profile(cfg)
    if errors:
        print("Configuration validation failed:\n- " + "\n- ".join(errors), file=sys.stderr)
        return EXIT_USAGE
    if args.dry_run and args.json:
        plan = build_download_plan(cfg)
        print(format_download_plan_json(plan))
        return EXIT_OK
    return execute_download_plan(
        cfg,
        runner,
        dry_run=bool(args.dry_run),
        skip_engram=bool(args.skip_engram),
        skip_verify=bool(args.skip_verify),
        skip_wire=bool(args.skip_wire),
        sync_worker=bool(args.sync_worker),
    )


def _cmd_build_engine(args: argparse.Namespace, repo_root: Path, runner: CommandRunner) -> int:
    cfg = _load_or_default_config(args.config, repo_root, require_exists=bool(args.config))
    _apply_common_overrides(cfg, args)
    errors = _validate_ignoring_env_profile(cfg)
    if errors:
        print("Configuration validation failed:\n- " + "\n- ".join(errors), file=sys.stderr)
        return EXIT_USAGE

    runtime = resolve_runtime(cfg.container_runtime, explicit_cmd=cfg.container_cmd)
    should_build = not args.push_only
    if args.local_only:
        should_push = False
    elif args.push_worker or args.push_only:
        if not cfg.worker:
            print("Worker target is required for --push-worker / --push-only (pass --worker user@host).", file=sys.stderr)
            return EXIT_USAGE
        should_push = True
    else:
        should_push = bool(cfg.worker)

    build_argv: list[str] | None = None
    if should_build:
        containerfile = Path(args.containerfile) if args.containerfile else (repo_root / "engine" / "Containerfile")
        if not containerfile.is_file():
            print(f"Missing Containerfile at {containerfile}", file=sys.stderr)
            return EXIT_USAGE
        build_argv = build_engine_image_argv(
            runtime,
            containerfile=containerfile,
            context_dir=containerfile.parent,
            image_tag=cfg.image,
            fork_url=cfg.tensorfold_fork_url,
            fork_tag=cfg.tensorfold_fork_tag,
        )

    transfer_spec = (
        build_image_transfer_spec(runtime, image_tag=cfg.image, worker=cfg.worker)
        if should_push
        else None
    )

    if args.dry_run:
        if args.json:
            payload: dict[str, Any] = {
                "dry_run": True,
                "runtime": runtime.flavor,
                "executable": runtime.executable,
                "image": cfg.image,
                "local_only": not should_push,
                "push_only": bool(args.push_only),
                "worker": cfg.worker if should_push else None,
                "build_argv": build_argv,
                "build_command": posix_join(build_argv) if build_argv is not None else None,
                "transfer_pipeline": transfer_spec.pipeline_display if transfer_spec is not None else None,
                "save_argv": list(transfer_spec.save_argv) if transfer_spec is not None else None,
                "load_ssh_argv": list(transfer_spec.load_ssh_argv) if transfer_spec is not None else None,
            }
            print(json.dumps(payload, indent=2))
            return EXIT_OK
        print(f"[dry-run] runtime={runtime.flavor} ({runtime.executable})")
        if build_argv is not None:
            print("# Head build:")
            print(posix_join(build_argv))
        if transfer_spec is not None:
            print(f"# Stream image to Worker ({cfg.worker}):")
            print(transfer_spec.pipeline_display)
        return EXIT_OK

    if build_argv is not None:
        res = runner.run(build_argv, timeout=3600.0)
        if res.stdout:
            print(res.stdout, end="")
        if res.stderr:
            print(res.stderr, end="", file=sys.stderr)
        if res.returncode != 0:
            return EXIT_FAIL

    if transfer_spec is not None:
        if args.push_only:
            local_chk = check_image_present_local(runtime, cfg.image, runner)
            if not local_chk.present:
                print(
                    f"[spark-setup] ERROR: local image '{cfg.image}' not found ({local_chk.detail}). "
                    "Build it first with `./scripts/spark-setup build-engine`.",
                    file=sys.stderr,
                )
                return EXIT_FAIL
        print(f"[spark-setup] Streaming {cfg.image} to {cfg.worker}...")
        t_res = transfer_image_to_worker(transfer_spec, runner, timeout=3600.0)
        if t_res.stdout:
            print(t_res.stdout, end="")
        if t_res.stderr:
            print(t_res.stderr, end="", file=sys.stderr)
        if t_res.returncode != 0:
            print(
                f"[spark-setup] ERROR streaming image to {cfg.worker} (rc={t_res.returncode}).",
                file=sys.stderr,
            )
            return EXIT_FAIL
        print(f"[spark-setup] Streamed {cfg.image} to {cfg.worker} successfully.")

    if args.json:
        print(
            json.dumps(
                {
                    "ok": True,
                    "dry_run": False,
                    "runtime": runtime.flavor,
                    "image": cfg.image,
                    "built_head": build_argv is not None,
                    "pushed_worker": transfer_spec is not None,
                    "worker": cfg.worker if transfer_spec is not None else None,
                },
                indent=2,
            )
        )
    return EXIT_OK


def _print_rollback_logs(logs: dict[str, str]) -> None:
    for node_label in ("head", "worker"):
        text = logs.get(node_label, "").strip()
        if text:
            print(f"[spark-setup] --- {node_label} container logs (tail) ---", file=sys.stderr)
            print(text, file=sys.stderr)


def _cmd_start(args: argparse.Namespace, repo_root: Path, runner: CommandRunner) -> int:
    is_dry = bool(args.dry_run or args.print_commands)
    cfg = _load_or_default_config(args.config, repo_root, require_exists=not is_dry)
    _apply_common_overrides(cfg, args)
    errors = cfg.validate(repo_root=repo_root)
    if errors:
        print("Configuration validation failed:\n- " + "\n- ".join(errors), file=sys.stderr)
        return EXIT_USAGE

    runtime = resolve_runtime(cfg.container_runtime, explicit_cmd=cfg.container_cmd)
    r1_argv = build_rank1_run_argv(cfg, runtime, repo_root=repo_root)
    r1_script = build_posix_exec_script(r1_argv)
    r0_argv = build_rank0_run_argv(cfg, runtime, repo_root=repo_root)

    if args.dry_run or args.print_commands:
        print(f"# Runtime: {runtime.flavor} ({runtime.executable})")
        print(f"# Worker ({cfg.worker}) POSIX /bin/sh stdin script (shell-agnostic: bash/zsh/fish):")
        print(r1_script.rstrip())
        print("\n# Head (Rank 0) launch command:")
        print(posix_join(r0_argv))
        return EXIT_OK

    # P0-01: Preflight image check on BOTH Head and Worker before mutating containers
    head_img = check_image_present_local(runtime, cfg.image, runner)
    if not head_img.present:
        print(
            f"[spark-setup] ERROR: engine image '{cfg.image}' is not present on head ({head_img.detail}).\n"
            "  hint: Build on head and stream to worker: ./scripts/spark-setup build-engine",
            file=sys.stderr,
        )
        return EXIT_FAIL

    worker_img = check_image_present_remote(runtime, cfg.worker, cfg.image, runner)
    if not worker_img.ssh_ok:
        print(
            f"[spark-setup] ERROR: could not reach worker {cfg.worker} to verify image '{cfg.image}': {worker_img.detail}",
            file=sys.stderr,
        )
        return EXIT_FAIL
    if not worker_img.present:
        print(
            f"[spark-setup] ERROR: engine image '{cfg.image}' is missing on worker {cfg.worker} ({worker_img.detail}).\n"
            "  hint: Stream the already-built head image to worker: ./scripts/spark-setup build-engine --push-only",
            file=sys.stderr,
        )
        return EXIT_FAIL

    _ensure_api_key_file(cfg.expanded_api_key_file())

    # P0-08: Pre-stop must not silently swallow real SSH or runtime errors
    print(f"[spark-setup] Stopping any existing {cfg.container_name} on head and worker...")
    pre_local, pre_remote, _, _ = stop_cluster(cfg, runtime, runner, dry_run=False)
    pre_ok, pre_errs = evaluate_stop_results(pre_local, pre_remote, worker=cfg.worker)
    if not pre_ok:
        print("[spark-setup] ERROR during pre-start cleanup:\n- " + "\n- ".join(pre_errs), file=sys.stderr)
        return EXIT_FAIL

    rank1_launched = False
    rank0_launched = False
    prev_sigterm = None
    in_main_thread = threading.current_thread() is threading.main_thread()

    def _handle_sigterm(_signum: int, _frame: Any) -> None:
        raise _StartupInterrupted("Received SIGTERM during startup")

    def _rollback(reason: str) -> None:
        print(f"[spark-setup] Rolling back startup ({reason})...", file=sys.stderr)
        logs = fetch_container_logs(
            cfg,
            runtime,
            runner,
            include_head=rank0_launched,
            include_worker=rank1_launched,
        )
        _print_rollback_logs(logs)
        if rank0_launched and rank1_launched:
            rb_local, rb_remote, _, _ = stop_cluster(cfg, runtime, runner, dry_run=False)
            rb_ok, rb_errs = evaluate_stop_results(rb_local, rb_remote, worker=cfg.worker)
        elif rank1_launched:
            _, rb_remote, _, _ = stop_cluster(cfg, runtime, runner, dry_run=False, skip_head=True)
            rb_ok, rb_errs = evaluate_stop_results(None, rb_remote, worker=cfg.worker)
        elif rank0_launched:
            rb_local, _, _, _ = stop_cluster(cfg, runtime, runner, dry_run=False, skip_worker=True)
            rb_ok, rb_errs = evaluate_stop_results(rb_local, None, skip_worker=True)
        else:
            rb_ok, rb_errs = True, []
        if not rb_ok:
            print("[spark-setup] WARNING: rollback cleanup had errors:\n- " + "\n- ".join(rb_errs), file=sys.stderr)
        else:
            print("[spark-setup] Rollback cleanup complete.", file=sys.stderr)

    if in_main_thread:
        prev_sigterm = signal.getsignal(signal.SIGTERM)
        signal.signal(signal.SIGTERM, _handle_sigterm)

    try:
        print(f"[spark-setup] Launching rank 1 on {cfg.worker} (runtime={runtime.flavor}, profile={cfg.weight_profile})...")
        r1_res = run_remote_posix(runner, cfg.worker, r1_script, timeout=60.0)
        if r1_res.returncode != 0:
            print(
                f"[spark-setup] ERROR launching rank 1 on {cfg.worker}: {r1_res.stderr or r1_res.stdout}",
                file=sys.stderr,
            )
            return EXIT_FAIL
        rank1_launched = True

        print(f"[spark-setup] Launching rank 0 locally on {cfg.host}:{cfg.port}...")
        r0_res = runner.run(r0_argv, timeout=60.0)
        if r0_res.returncode != 0:
            print(
                f"[spark-setup] ERROR launching rank 0: {r0_res.stderr or r0_res.stdout}",
                file=sys.stderr,
            )
            _rollback("rank 0 launch failed")
            return EXIT_FAIL
        rank0_launched = True

        health_url = format_http_url(cfg.host, cfg.port, "/health", for_local_probe=True)
        v1_url = format_http_url(cfg.host, cfg.port, "/v1")
        if args.no_wait:
            print(f"[spark-setup] Containers started (--no-wait). Health endpoint: {health_url}")
            return EXIT_OK

        print(f"[spark-setup] Waiting for {health_url} (timeout={args.wait_timeout}s)...")
        t0 = time.monotonic()
        while time.monotonic() - t0 < args.wait_timeout:
            try:
                with urllib.request.urlopen(health_url, timeout=2.0) as resp:
                    if resp.status == 200:
                        elapsed = int(time.monotonic() - t0)
                        print(f"[spark-setup] Healthy after {elapsed}s: {v1_url} (model={cfg.served_name})")
                        return EXIT_OK
            except (urllib.error.URLError, OSError):
                pass
            time.sleep(2.0)

        print(f"[spark-setup] ERROR: timed out waiting for {health_url}", file=sys.stderr)
        _rollback("health check timed out")
        return EXIT_FAIL
    except (KeyboardInterrupt, _StartupInterrupted) as exc:
        print(f"\n[spark-setup] Startup interrupted ({exc or 'SIGINT'}). Cleaning up...", file=sys.stderr)
        if rank0_launched or rank1_launched:
            _rollback("interrupted by signal")
        return EXIT_FAIL
    finally:
        if in_main_thread and prev_sigterm is not None:
            signal.signal(signal.SIGTERM, prev_sigterm)


def _cmd_stop(args: argparse.Namespace, repo_root: Path, runner: CommandRunner) -> int:
    cfg = _load_or_default_config(args.config, repo_root, require_exists=not args.dry_run)
    _apply_common_overrides(cfg, args)
    errors = _validate_ignoring_env_profile(cfg)
    if errors:
        print("Configuration validation failed:\n- " + "\n- ".join(errors), file=sys.stderr)
        return EXIT_USAGE
    runtime = resolve_runtime(cfg.container_runtime, explicit_cmd=cfg.container_cmd)
    local_res, remote_res, stop_argv, remote_script = stop_cluster(
        cfg,
        runtime,
        runner,
        dry_run=args.dry_run,
        skip_worker=bool(getattr(args, "skip_worker", False)),
    )
    if args.dry_run:
        print(f"# Runtime: {runtime.flavor} ({runtime.executable})")
        print(f"# Head: {posix_join(stop_argv)}")
        if not getattr(args, "skip_worker", False):
            print(f"# Worker ({cfg.worker}) POSIX /bin/sh stdin:\n{remote_script.rstrip()}")
        return EXIT_OK

    ok, stop_errs = evaluate_stop_results(
        local_res,
        remote_res,
        worker=cfg.worker,
        skip_worker=bool(getattr(args, "skip_worker", False)),
    )
    if not ok:
        print("[spark-setup] ERROR stopping cluster:\n- " + "\n- ".join(stop_errs), file=sys.stderr)
        return EXIT_FAIL

    target_desc = "head" if getattr(args, "skip_worker", False) else f"head and worker ({cfg.worker})"
    print(f"[spark-setup] Stopped {cfg.container_name} on {target_desc}.")
    return EXIT_OK


def _cmd_status(args: argparse.Namespace, repo_root: Path, runner: CommandRunner) -> int:
    cfg = _load_or_default_config(args.config, repo_root, require_exists=bool(args.config))
    _apply_common_overrides(cfg, args)
    errors = _validate_ignoring_env_profile(cfg)
    if errors:
        print("Configuration validation failed:\n- " + "\n- ".join(errors), file=sys.stderr)
        return EXIT_USAGE
    runtime = resolve_runtime(cfg.container_runtime, explicit_cmd=cfg.container_cmd)

    inspect_argv = [runtime.executable, "ps", "-a", "--filter", f"name=^{cfg.container_name}$", "--format", "{{.Status}}"]
    head_ps = runner.run(inspect_argv, timeout=15.0)
    if head_ps.returncode != 0:
        head_state = f"runtime-error: {(head_ps.stderr or head_ps.stdout or f'rc={head_ps.returncode}').strip()}"
        head_running = False
    else:
        head_state = head_ps.stdout.strip() or "not found"
        head_running = _is_container_running(head_state)

    worker_state = "skipped"
    worker_running: bool | None = None
    worker_ssh_ok: bool | None = None
    if not args.skip_worker:
        w_res = run_remote_posix(
            runner,
            cfg.worker,
            build_posix_exec_script(inspect_argv, ignore_errors=False),
            timeout=20.0,
        )
        if w_res.returncode != 0:
            worker_ssh_ok = False
            worker_state = f"ssh-error: {(w_res.stderr or w_res.stdout or f'rc={w_res.returncode}').strip()}"
            worker_running = False
        else:
            worker_ssh_ok = True
            worker_state = w_res.stdout.strip() or "not found"
            worker_running = _is_container_running(worker_state)

    health_url = format_http_url(cfg.host, cfg.port, "/health", for_local_probe=True)
    endpoint_url = format_http_url(cfg.host, cfg.port, "/v1")
    health_ok = False
    health_detail = "unreachable"
    try:
        with urllib.request.urlopen(health_url, timeout=2.0) as resp:
            health_ok = resp.status == 200
            health_detail = f"HTTP {resp.status}"
    except (urllib.error.URLError, OSError) as exc:
        health_detail = str(exc)

    worker_ok = True if args.skip_worker else bool(worker_ssh_ok and worker_running)
    overall_ok = bool(health_ok and head_running and worker_ok)

    payload = {
        "ok": overall_ok,
        "runtime": runtime.flavor,
        "container_name": cfg.container_name,
        "head_container": head_state,
        "head_running": head_running,
        "worker_container": worker_state,
        "worker_running": worker_running,
        "worker_ssh_ok": worker_ssh_ok,
        "endpoint": endpoint_url,
        "health_url": health_url,
        "health_ok": health_ok,
        "health_detail": health_detail,
    }
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(f"Status  : {'OK' if overall_ok else 'DEGRADED/DOWN'}")
        print(f"Runtime : {payload['runtime']} ({runtime.executable})")
        print(f"Head    : {payload['container_name']} -> {payload['head_container']}")
        print(f"Worker  : {cfg.worker} -> {payload['worker_container']}")
        print(f"Health  : {payload['endpoint']} ({'OK' if health_ok else 'DOWN'}: {health_detail})")
    return EXIT_OK if overall_ok else EXIT_FAIL


def _add_serving_and_cluster_flags(parser: argparse.ArgumentParser) -> None:
    """Shared cluster, runtime, weight, and serving override flags."""
    parser.add_argument("--master-ip", help="Head Spark RoCE IPv4")
    parser.add_argument("--worker-ip", help="Worker Spark RoCE IPv4")
    parser.add_argument("--worker", help="Worker SSH target (user@host)")
    parser.add_argument("--ssh-user", help="SSH username for worker Spark")
    parser.add_argument("--socket-ifname", help="RoCE socket interface")
    parser.add_argument("--rdma-hcas", help="Comma-separated ConnectX-7 RoCE HCAs")
    parser.add_argument("--rdma-gid-index", type=int, help="RoCEv2 GID index (default: 3)")
    parser.add_argument("--runtime", choices=VALID_RUNTIMES, help="Container runtime: podman (default), docker, or auto")
    parser.add_argument("--cdi-device", help="Podman CDI GPU device")
    parser.add_argument("--image", help="TensorFold container image tag")
    parser.add_argument("--fork-url", help=f"TensorFold fork URL (default: {DEFAULT_TENSORFOLD_FORK_URL})")
    parser.add_argument("--fork-tag", help=f"TensorFold fork git tag (default: {DEFAULT_TENSORFOLD_FORK_TAG})")
    parser.add_argument("--weight-profile", choices=tuple(WEIGHT_PROFILES.keys()), help="Weight profile (default: direct-fp8-1214-37L)")
    parser.add_argument("--hf-repo", help="HuggingFace quantized weights repo ID")
    parser.add_argument("--engram-repo", help="Official DeepSeek Engram HF repo ID")
    parser.add_argument("--model-root", help="Base NVMe directory for models, caches, and spill")
    parser.add_argument("--spill-dir", help="Explicit NVMe spill directory override")
    parser.add_argument("--litetree-path", help="Optional host path to adapters/litetree_dspark_v1.bin (same path on both Sparks)")
    parser.add_argument("--host", help="API bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, help="API bind port (default: 8888)")
    parser.add_argument("--context", type=int, help="Native context tokens (default: 1048576)")
    parser.add_argument("--kv-pool", type=int, help="KV pool tokens (default: 4194304)")
    parser.add_argument("--prompt-cache-gib", type=int, help="RAM prompt cache GiB (default: 3)")
    parser.add_argument("--spill-gib", type=int, help="NVMe spill GiB (default: 128; 512 on 4 TB Sparks; 0 to disable)")
    parser.add_argument("--spill-min-free-gib", type=int, help="Optional minimum free NVMe floor GiB for spill tier (e.g. 100)")
    parser.add_argument("--moe-top-p", type=float, help="MoE routing top_p (default: 1.0 lossless)")
    parser.add_argument("--experimental-looping", action="store_true", help="Opt in to experimental adaptive 3-depth looping (D = 1 / 2 / 3)")
    parser.add_argument("--loop-mode", choices=VALID_LOOP_MODES, help="Loop mode: off, auto, or always")
    parser.add_argument("--loop-depth", type=int, choices=VALID_LOOP_DEPTHS, help="Loop depth D (1, 2, or 3)")
    parser.add_argument("--loop-adapter-dir", help="Path to native 1214 loop adapter directory (adapters/sushi-dsv41-loop-v1)")
    parser.add_argument("--no-loop-tree3", action="store_true", help="Disable D=3 tree speculation when D=3")
    parser.add_argument("--enable-carveout", action="store_true", help="Opt in to GB10 display-memory carveout (TF_CUDA_CARVEOUT=1)")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="spark-setup",
        description=(
            "Setup CLI, certified-baseline doctor preflight, deployment planner, and Podman-default / "
            "Docker-optional launcher for DeepSeek-V4.1-Flash-1214 on 2x NVIDIA DGX Spark."
        ),
    )
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    # doctor
    p_doc = sub.add_parser(
        "doctor",
        help="Run read-only 2-node preflight & certified-baseline drift checks (OS, driver, headless, CDI, RoCEv2 GID 3, SSH, clocks, NVMe, image, port).",
    )
    p_doc.add_argument("--config", help="Path to scripts/config.env or JSON config")
    p_doc.add_argument("--manifest", help="Optional path or release ID for certified environment manifest")
    p_doc.add_argument("--worker", help="Worker SSH target (user@host)")
    p_doc.add_argument("--master-ip", help="Head Spark RoCE IPv4")
    p_doc.add_argument("--worker-ip", help="Worker Spark RoCE IPv4")
    p_doc.add_argument("--ssh-user", help="SSH username for worker Spark")
    p_doc.add_argument("--runtime", choices=VALID_RUNTIMES, help="Container runtime (default: podman)")
    p_doc.add_argument("--cdi-device", help="Podman CDI GPU device (default: nvidia.com/gpu=all)")
    p_doc.add_argument("--socket-ifname", help="RoCE network interface (default: enp1s0f1np1)")
    p_doc.add_argument("--rdma-hcas", help="Comma-separated InfiniBand/RoCE HCAs")
    p_doc.add_argument("--rdma-gid-index", type=int, help="RoCEv2 GID index (default: 3)")
    p_doc.add_argument("--port", type=int, help="Serving port to check (default: 8888)")
    p_doc.add_argument("--host", help="Serving bind host (default: 127.0.0.1)")
    p_doc.add_argument("--spill-gib", type=int, help="Planned NVMe spill budget in GiB (default: 128)")
    p_doc.add_argument("--spill-min-free-gib", type=int, help="Planned minimum free NVMe floor in GiB")
    p_doc.add_argument("--json", action="store_true", help="Output structured JSON report (includes certified_baseline & drift)")
    p_doc.add_argument("--strict", action="store_true", help="Exit 3 if any WARN checks are present")
    p_doc.add_argument("--skip-worker", action="store_true", help="Only check local head Spark")
    p_doc.add_argument("--require-carveout", action="store_true", help="Treat GB10 display-memory carveout (TF_CUDA_CARVEOUT) readiness as required")

    # plan
    p_plan = sub.add_parser(
        "plan",
        help="Render full read-only deployment plan (release spec, image transfer, weights, mounts, env overrides, tradeoffs, budgets).",
    )
    p_plan.add_argument("--config", help="Path to scripts/config.env or JSON config")
    p_plan.add_argument("--manifest", help="Optional path or release ID for certified environment manifest")
    _add_serving_and_cluster_flags(p_plan)
    p_plan.add_argument("--local-only", action="store_true", help="Omit Head->Worker image transfer pipeline from plan")
    p_plan.add_argument("--json", action="store_true", help="Output structured JSON deployment plan")

    # wizard / setup
    p_wiz = sub.add_parser("wizard", aliases=["setup"], help="Interactive or non-interactive setup wizard writing scripts/config.env.")
    p_wiz.add_argument("--non-interactive", action="store_true", help="Do not prompt; build config from flags / --from-config")
    p_wiz.add_argument("--from-config", help="Load base settings from existing .env or .json file")
    p_wiz.add_argument("--output", help="Output .env path (default: scripts/config.env)")
    p_wiz.add_argument("--json-out", help="Optional additional JSON config output path")
    p_wiz.add_argument("--dry-run", action="store_true", help="Preview generated config without writing files")
    _add_serving_and_cluster_flags(p_wiz)

    # download-plan
    p_dl = sub.add_parser(
        "download-plan",
        help="Print (or --execute) shell-agnostic HF weight + official Engram shards 47-48 download, verify & sync plan.",
    )
    p_dl.add_argument("--config", help="Path to scripts/config.env or JSON config")
    p_dl.add_argument("--hf-repo", help="Override quantized weights HF repo ID")
    p_dl.add_argument("--engram-repo", help="Override official Engram HF repo ID")
    p_dl.add_argument("--weight-profile", choices=tuple(WEIGHT_PROFILES.keys()), help="Override weight profile")
    p_dl.add_argument("--model-root", help="Override base NVMe directory for models")
    p_dl.add_argument("--worker", help="Override Worker SSH target (user@host)")
    p_dl.add_argument("--execute", action="store_true", help="Execute download, SHA-256 verification, and wiring steps")
    p_dl.add_argument("--dry-run", action="store_true", help="Preview download plan without mutating disk")
    p_dl.add_argument("--sync-worker", action="store_true", help="With --execute, also rsync and verify Rank-1 files on Worker")
    p_dl.add_argument("--skip-engram", action="store_true", help="With --execute, skip official Engram shard download")
    p_dl.add_argument("--skip-verify", action="store_true", help="With --execute, skip SHA-256 verification")
    p_dl.add_argument("--skip-wire", action="store_true", help="With --execute, skip head directory symlink wiring")
    p_dl.add_argument("--json", action="store_true", help="Output structured JSON plan")

    # fetch
    p_fetch = sub.add_parser(
        "fetch",
        help="Download HF weight pack + official Engram shards 47-48, verify SHA256SUMS.txt, and wire head dirs (supports --dry-run).",
    )
    p_fetch.add_argument("--config", help="Path to scripts/config.env or JSON config")
    p_fetch.add_argument("--hf-repo", help="Override quantized weights HF repo ID")
    p_fetch.add_argument("--engram-repo", help="Override official Engram HF repo ID")
    p_fetch.add_argument("--weight-profile", choices=tuple(WEIGHT_PROFILES.keys()), help="Override weight profile")
    p_fetch.add_argument("--model-root", help="Override base NVMe directory for models")
    p_fetch.add_argument("--worker", help="Override Worker SSH target (user@host)")
    p_fetch.add_argument("--dry-run", action="store_true", help="Preview exact commands without downloading or writing")
    p_fetch.add_argument("--sync-worker", action="store_true", help="Also rsync and checksum-verify Rank-1 artifacts on Worker")
    p_fetch.add_argument("--skip-engram", action="store_true", help="Skip official Engram shards 47-48 download")
    p_fetch.add_argument("--skip-verify", action="store_true", help="Skip SHA-256 verification")
    p_fetch.add_argument("--skip-wire", action="store_true", help="Skip head directory symlink wiring")
    p_fetch.add_argument("--json", action="store_true", help="With --dry-run, output structured JSON plan")

    # build-engine
    p_bld = sub.add_parser(
        "build-engine",
        help="Build TensorFold image on Head and stream to Worker over SSH (Podman default, Docker optional).",
    )
    p_bld.add_argument("--config", help="Path to scripts/config.env or JSON config")
    p_bld.add_argument("--runtime", choices=VALID_RUNTIMES, help="Container runtime override")
    p_bld.add_argument("--worker", help="Worker SSH target (user@host)")
    p_bld.add_argument("--fork-url", help="TensorFold fork Git URL")
    p_bld.add_argument("--fork-tag", help="TensorFold fork Git tag")
    p_bld.add_argument("--image", help="Target container image tag")
    p_bld.add_argument("--containerfile", help="Path to Containerfile (default: engine/Containerfile)")
    xfer_grp = p_bld.add_mutually_exclusive_group()
    xfer_grp.add_argument("--local-only", action="store_true", help="Build on Head only; skip streaming image to Worker")
    xfer_grp.add_argument("--push-worker", action="store_true", help="Build on Head and stream image to Worker (default when Worker configured)")
    xfer_grp.add_argument("--push-only", action="store_true", help="Skip local build; stream existing Head image to Worker")
    p_bld.add_argument("--dry-run", action="store_true", help="Print build and transfer commands without executing")
    p_bld.add_argument("--json", action="store_true", help="Output structured JSON summary")

    # start
    p_st = sub.add_parser("start", help="Launch 2-node 1214 server using shell-agnostic SSH and Podman/Docker with rollback safety.")
    p_st.add_argument("--config", help="Path to scripts/config.env or JSON config")
    p_st.add_argument("--runtime", choices=VALID_RUNTIMES, help="Container runtime override")
    p_st.add_argument("--dry-run", action="store_true", help="Print rank 0 and rank 1 commands without launching")
    p_st.add_argument("--print-commands", action="store_true", help="Alias for --dry-run")
    p_st.add_argument("--spill-gib", type=int, help="Override NVMe spill GiB (0 to disable)")
    p_st.add_argument("--spill-min-free-gib", type=int, help="Override minimum free NVMe floor GiB for spill tier")
    p_st.add_argument("--experimental-looping", action="store_true", help="Enable experimental adaptive looping override")
    p_st.add_argument("--loop-depth", type=int, choices=VALID_LOOP_DEPTHS, help="Override loop depth D (1, 2, or 3)")
    p_st.add_argument("--loop-adapter-dir", help="Override native 1214 loop adapter path")
    p_st.add_argument("--litetree-path", help="Override optional host path to adapters/litetree_dspark_v1.bin")
    p_st.add_argument("--no-wait", action="store_true", help="Do not wait for /health after starting containers")
    p_st.add_argument("--wait-timeout", type=int, default=240, help="Health wait timeout in seconds (default: 240)")

    # stop
    p_sp = sub.add_parser("stop", help="Cleanly stop 2-node containers on head and worker (propagates real errors).")
    p_sp.add_argument("--config", help="Path to scripts/config.env or JSON config")
    p_sp.add_argument("--runtime", choices=VALID_RUNTIMES, help="Container runtime override")
    p_sp.add_argument("--skip-worker", action="store_true", help="Stop local head container only")
    p_sp.add_argument("--dry-run", action="store_true", help="Print stop commands without executing")

    # status
    p_stat = sub.add_parser("status", help="Read-only 2-node container state and /health check.")
    p_stat.add_argument("--config", help="Path to scripts/config.env or JSON config")
    p_stat.add_argument("--runtime", choices=VALID_RUNTIMES, help="Container runtime override")
    p_stat.add_argument("--skip-worker", action="store_true", help="Check local head node only")
    p_stat.add_argument("--json", action="store_true", help="Output structured JSON status (includes `ok` boolean)")

    return p


def main(
    argv: Sequence[str] | None = None,
    *,
    repo_root: Path | None = None,
    runner: CommandRunner | None = None,
) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    root = repo_root or default_repo_root()
    cmd_runner = runner or SubprocessRunner()

    try:
        if args.command == "doctor":
            return _cmd_doctor(args, root, cmd_runner)
        if args.command == "plan":
            return _cmd_plan(args, root)
        if args.command in ("wizard", "setup"):
            return _cmd_wizard(args, root)
        if args.command == "download-plan":
            return _cmd_download_plan(args, root, cmd_runner)
        if args.command == "fetch":
            return _cmd_fetch(args, root, cmd_runner)
        if args.command == "build-engine":
            return _cmd_build_engine(args, root, cmd_runner)
        if args.command == "start":
            return _cmd_start(args, root, cmd_runner)
        if args.command == "stop":
            return _cmd_stop(args, root, cmd_runner)
        if args.command == "status":
            return _cmd_status(args, root, cmd_runner)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return EXIT_USAGE
    return EXIT_USAGE
