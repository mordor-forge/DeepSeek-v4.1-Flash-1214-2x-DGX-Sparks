"""Main CLI entrypoint for spark-setup (doctor, wizard, download-plan, build-engine, start, stop, status)."""
from __future__ import annotations

import argparse
import json
import os
import secrets
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Sequence
from pathlib import Path

from . import __version__
from .config import ClusterConfig, parse_worker_target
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
from .runtime import (
    build_engine_image_argv,
    build_rank0_run_argv,
    build_rank1_run_argv,
    resolve_runtime,
    stop_cluster,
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
    format_config_summary,
    format_download_plan,
    format_download_plan_json,
    run_interactive_wizard,
)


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
    if getattr(args, "worker", None):
        u, h = parse_worker_target(args.worker)
        if u:
            cfg.ssh_user = u
        if h:
            cfg.worker_addr = h
    if getattr(args, "ssh_user", None):
        cfg.ssh_user = args.ssh_user
    if getattr(args, "worker_ip", None):
        cfg.worker_addr = args.worker_ip
    if getattr(args, "master_ip", None):
        cfg.master_addr = args.master_ip
    if getattr(args, "runtime", None):
        cfg.container_runtime = args.runtime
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
    if path.is_file():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(secrets.token_urlsafe(32) + "\n", encoding="utf-8")
    os.chmod(path, 0o600)


def _cmd_doctor(args: argparse.Namespace, repo_root: Path, runner: CommandRunner) -> int:
    cfg = _load_or_default_config(args.config, repo_root, require_exists=bool(args.config))
    _apply_common_overrides(cfg, args)
    errors = cfg.validate()
    if errors:
        print("Invalid configuration:\n- " + "\n- ".join(errors), file=sys.stderr)
        return EXIT_USAGE
    report = run_doctor(
        cfg,
        runner=runner,
        strict=args.strict,
        require_carveout=args.require_carveout or cfg.enable_carveout,
        skip_worker=args.skip_worker,
    )
    if args.json:
        print(report.to_json())
    else:
        print(format_doctor_report(report))
    return report.exit_code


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
        errors = cfg.validate()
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
    print(f"  2. View weight staging plan: ./scripts/spark-setup download-plan --config {out_path}")
    print(f"  3. Dry-run launch commands:  ./scripts/spark-setup start --config {out_path} --dry-run")
    return EXIT_OK


def _cmd_download_plan(args: argparse.Namespace, repo_root: Path) -> int:
    cfg = _load_or_default_config(args.config, repo_root, require_exists=bool(args.config))
    _apply_common_overrides(cfg, args)
    plan = build_download_plan(cfg)
    if args.json:
        print(format_download_plan_json(plan))
    else:
        print(format_download_plan(plan))
    return EXIT_OK


def _cmd_build_engine(args: argparse.Namespace, repo_root: Path, runner: CommandRunner) -> int:
    cfg = _load_or_default_config(args.config, repo_root, require_exists=bool(args.config))
    _apply_common_overrides(cfg, args)
    runtime = resolve_runtime(cfg.container_runtime, explicit_cmd=cfg.container_cmd)
    containerfile = Path(args.containerfile) if args.containerfile else (repo_root / "engine" / "Containerfile")
    if not containerfile.is_file():
        print(f"Missing Containerfile at {containerfile}", file=sys.stderr)
        return EXIT_USAGE
    argv = build_engine_image_argv(
        runtime,
        containerfile=containerfile,
        context_dir=containerfile.parent,
        image_tag=cfg.image,
        fork_url=cfg.tensorfold_fork_url,
        fork_tag=cfg.tensorfold_fork_tag,
    )
    if args.dry_run:
        print(f"[dry-run] runtime={runtime.flavor}")
        print(posix_join(argv))
        return EXIT_OK
    res = runner.run(argv, timeout=3600.0)
    if res.stdout:
        print(res.stdout, end="")
    if res.stderr:
        print(res.stderr, end="", file=sys.stderr)
    return EXIT_OK if res.returncode == 0 else EXIT_FAIL


def _cmd_start(args: argparse.Namespace, repo_root: Path, runner: CommandRunner) -> int:
    cfg = _load_or_default_config(args.config, repo_root, require_exists=not args.dry_run)
    _apply_common_overrides(cfg, args)
    errors = cfg.validate()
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

    _ensure_api_key_file(cfg.expanded_api_key_file())
    print(f"[spark-setup] Stopping any existing {cfg.container_name} on head and worker...")
    stop_cluster(cfg, runtime, runner, dry_run=False)

    print(f"[spark-setup] Launching rank 1 on {cfg.worker} (runtime={runtime.flavor}, profile={cfg.weight_profile})...")
    r1_res = run_remote_posix(runner, cfg.worker, r1_script, timeout=60.0)
    if r1_res.returncode != 0:
        print(f"[spark-setup] ERROR launching rank 1 on {cfg.worker}: {r1_res.stderr or r1_res.stdout}", file=sys.stderr)
        return EXIT_FAIL

    print(f"[spark-setup] Launching rank 0 locally on {cfg.host}:{cfg.port}...")
    r0_res = runner.run(r0_argv, timeout=60.0)
    if r0_res.returncode != 0:
        print(f"[spark-setup] ERROR launching rank 0: {r0_res.stderr or r0_res.stdout}", file=sys.stderr)
        return EXIT_FAIL

    if args.no_wait:
        print(f"[spark-setup] Containers started (--no-wait). Health endpoint: http://{cfg.host}:{cfg.port}/health")
        return EXIT_OK

    health_url = f"http://{cfg.host}:{cfg.port}/health"
    print(f"[spark-setup] Waiting for {health_url} (timeout={args.wait_timeout}s)...")
    t0 = time.monotonic()
    while time.monotonic() - t0 < args.wait_timeout:
        try:
            with urllib.request.urlopen(health_url, timeout=2.0) as resp:
                if resp.status == 200:
                    elapsed = int(time.monotonic() - t0)
                    print(f"[spark-setup] Healthy after {elapsed}s: http://{cfg.host}:{cfg.port}/v1 (model={cfg.served_name})")
                    return EXIT_OK
        except (urllib.error.URLError, OSError):
            pass
        time.sleep(2.0)

    print(f"[spark-setup] ERROR: timed out waiting for {health_url}", file=sys.stderr)
    return EXIT_FAIL


def _cmd_stop(args: argparse.Namespace, repo_root: Path, runner: CommandRunner) -> int:
    cfg = _load_or_default_config(args.config, repo_root, require_exists=not args.dry_run)
    _apply_common_overrides(cfg, args)
    runtime = resolve_runtime(cfg.container_runtime, explicit_cmd=cfg.container_cmd)
    _, _, stop_argv, remote_script = stop_cluster(cfg, runtime, runner, dry_run=args.dry_run)
    if args.dry_run:
        print(f"# Runtime: {runtime.flavor}")
        print(f"# Head: {posix_join(stop_argv)}")
        print(f"# Worker ({cfg.worker}) POSIX /bin/sh stdin:\n{remote_script.rstrip()}")
        return EXIT_OK
    print(f"[spark-setup] Stopped {cfg.container_name} on head and worker ({cfg.worker}).")
    return EXIT_OK


def _cmd_status(args: argparse.Namespace, repo_root: Path, runner: CommandRunner) -> int:
    cfg = _load_or_default_config(args.config, repo_root, require_exists=bool(args.config))
    _apply_common_overrides(cfg, args)
    runtime = resolve_runtime(cfg.container_runtime, explicit_cmd=cfg.container_cmd)

    inspect_argv = [runtime.executable, "ps", "-a", "--filter", f"name=^{cfg.container_name}$", "--format", "{{.Status}}"]
    head_ps = runner.run(inspect_argv, timeout=15.0)
    head_state = head_ps.stdout.strip() or "not found"

    worker_state = "skipped"
    if not args.skip_worker:
        w_res = run_remote_posix(runner, cfg.worker, build_posix_exec_script(inspect_argv, ignore_errors=True), timeout=20.0)
        worker_state = w_res.stdout.strip() if w_res.returncode == 0 else f"ssh-error: {w_res.stderr.strip()}"
        if not worker_state:
            worker_state = "not found"

    health_ok = False
    health_detail = "unreachable"
    try:
        with urllib.request.urlopen(f"http://{cfg.host}:{cfg.port}/health", timeout=2.0) as resp:
            health_ok = resp.status == 200
            health_detail = f"HTTP {resp.status}"
    except (urllib.error.URLError, OSError) as exc:
        health_detail = str(exc)

    payload = {
        "runtime": runtime.flavor,
        "container_name": cfg.container_name,
        "head_container": head_state,
        "worker_container": worker_state,
        "endpoint": f"http://{cfg.host}:{cfg.port}/v1",
        "health_ok": health_ok,
        "health_detail": health_detail,
    }
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(f"Runtime : {payload['runtime']}")
        print(f"Head    : {payload['container_name']} -> {payload['head_container']}")
        print(f"Worker  : {cfg.worker} -> {payload['worker_container']}")
        print(f"Health  : {payload['endpoint']} ({'OK' if health_ok else 'DOWN'}: {health_detail})")
    return EXIT_OK if health_ok else EXIT_FAIL


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="spark-setup",
        description=(
            "Setup CLI, doctor preflight, and Podman-default / Docker-optional launcher "
            "for DeepSeek-V4.1-Flash-1214 on 2x NVIDIA DGX Spark."
        ),
    )
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    # doctor
    p_doc = sub.add_parser("doctor", help="Run read-only 2-node preflight checks (OS, driver, headless, CDI, RoCEv2 GID 3, SSH, clocks, NVMe, port).")
    p_doc.add_argument("--config", help="Path to scripts/config.env or JSON config")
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
    p_doc.add_argument("--json", action="store_true", help="Output structured JSON report")
    p_doc.add_argument("--strict", action="store_true", help="Exit 3 if any WARN checks are present")
    p_doc.add_argument("--skip-worker", action="store_true", help="Only check local head Spark")
    p_doc.add_argument("--require-carveout", action="store_true", help="Treat spark-attic (TF_CUDA_CARVEOUT) readiness as required")

    # wizard / setup
    p_wiz = sub.add_parser("wizard", aliases=["setup"], help="Interactive or non-interactive setup wizard writing scripts/config.env.")
    p_wiz.add_argument("--non-interactive", action="store_true", help="Do not prompt; build config from flags / --from-config")
    p_wiz.add_argument("--from-config", help="Load base settings from existing .env or .json file")
    p_wiz.add_argument("--output", help="Output .env path (default: scripts/config.env)")
    p_wiz.add_argument("--json-out", help="Optional additional JSON config output path")
    p_wiz.add_argument("--dry-run", action="store_true", help="Preview generated config without writing files")
    p_wiz.add_argument("--master-ip", help="Head Spark RoCE IPv4")
    p_wiz.add_argument("--worker-ip", help="Worker Spark RoCE IPv4")
    p_wiz.add_argument("--worker", help="Worker SSH target (user@host)")
    p_wiz.add_argument("--ssh-user", help="SSH username for worker Spark")
    p_wiz.add_argument("--socket-ifname", help="RoCE socket interface")
    p_wiz.add_argument("--rdma-hcas", help="Comma-separated ConnectX-7 RoCE HCAs")
    p_wiz.add_argument("--rdma-gid-index", type=int, help="RoCEv2 GID index (default: 3)")
    p_wiz.add_argument("--runtime", choices=VALID_RUNTIMES, help="Container runtime: podman (default), docker, or auto")
    p_wiz.add_argument("--cdi-device", help="Podman CDI GPU device")
    p_wiz.add_argument("--image", help="TensorFold container image tag")
    p_wiz.add_argument("--fork-url", help=f"TensorFold fork URL (default: {DEFAULT_TENSORFOLD_FORK_URL})")
    p_wiz.add_argument("--fork-tag", help=f"TensorFold fork git tag (default: {DEFAULT_TENSORFOLD_FORK_TAG})")
    p_wiz.add_argument("--weight-profile", choices=tuple(WEIGHT_PROFILES.keys()), help="Weight profile (default: direct-fp8-1214-37L)")
    p_wiz.add_argument("--hf-repo", help="HuggingFace quantized weights repo ID")
    p_wiz.add_argument("--engram-repo", help="Official DeepSeek Engram HF repo ID")
    p_wiz.add_argument("--model-root", help="Base NVMe directory for models, caches, and spill")
    p_wiz.add_argument("--spill-dir", help="Explicit NVMe spill directory override")
    p_wiz.add_argument("--litetree-path", help="Optional host path to adapters/litetree_dspark_v1.bin (same path on both Sparks)")
    p_wiz.add_argument("--host", help="API bind host (default: 127.0.0.1)")
    p_wiz.add_argument("--port", type=int, help="API bind port (default: 8888)")
    p_wiz.add_argument("--context", type=int, help="Native context tokens (default: 1048576)")
    p_wiz.add_argument("--kv-pool", type=int, help="KV pool tokens (default: 1572864)")
    p_wiz.add_argument("--prompt-cache-gib", type=int, help="RAM prompt cache GiB (default: 4)")
    p_wiz.add_argument("--spill-gib", type=int, help="NVMe spill GiB (default: 128)")
    p_wiz.add_argument("--moe-top-p", type=float, help="MoE routing top_p (default: 1.0 lossless)")
    p_wiz.add_argument("--experimental-looping", action="store_true", help="Opt in to experimental adaptive 3-depth looping (D = 1 / 2 / 3)")
    p_wiz.add_argument("--loop-mode", choices=VALID_LOOP_MODES, help="Loop mode: off, auto, or always")
    p_wiz.add_argument("--loop-depth", type=int, choices=VALID_LOOP_DEPTHS, help="Loop depth D (1, 2, or 3)")
    p_wiz.add_argument("--loop-adapter-dir", help="Path to native 1214 loop adapter directory (adapters/sushi-dsv41-loop-v1)")
    p_wiz.add_argument("--no-loop-tree3", action="store_true", help="Disable D=3 tree speculation when D=3")
    p_wiz.add_argument("--enable-carveout", action="store_true", help="Opt in to spark-attic GB10 display carveout (TF_CUDA_CARVEOUT=1)")

    # download-plan
    p_dl = sub.add_parser("download-plan", help="Print non-destructive HF weight + official Engram shards 47-48 download & sync plan.")
    p_dl.add_argument("--config", help="Path to scripts/config.env or JSON config")
    p_dl.add_argument("--hf-repo", help="Override quantized weights HF repo ID")
    p_dl.add_argument("--engram-repo", help="Override official Engram HF repo ID")
    p_dl.add_argument("--weight-profile", choices=tuple(WEIGHT_PROFILES.keys()), help="Override weight profile")
    p_dl.add_argument("--json", action="store_true", help="Output structured JSON plan")

    # build-engine
    p_bld = sub.add_parser("build-engine", help="Build TensorFold container image from pinned fork tag (Podman default, Docker optional).")
    p_bld.add_argument("--config", help="Path to scripts/config.env or JSON config")
    p_bld.add_argument("--runtime", choices=VALID_RUNTIMES, help="Container runtime override")
    p_bld.add_argument("--fork-url", help="TensorFold fork Git URL")
    p_bld.add_argument("--fork-tag", help="TensorFold fork Git tag")
    p_bld.add_argument("--image", help="Target container image tag")
    p_bld.add_argument("--containerfile", help="Path to Containerfile (default: engine/Containerfile)")
    p_bld.add_argument("--dry-run", action="store_true", help="Print exact build command without executing")

    # start
    p_st = sub.add_parser("start", help="Launch 2-node 1214 server using shell-agnostic SSH and Podman/Docker.")
    p_st.add_argument("--config", help="Path to scripts/config.env or JSON config")
    p_st.add_argument("--runtime", choices=VALID_RUNTIMES, help="Container runtime override")
    p_st.add_argument("--dry-run", action="store_true", help="Print rank 0 and rank 1 commands without launching")
    p_st.add_argument("--print-commands", action="store_true", help="Alias for --dry-run")
    p_st.add_argument("--experimental-looping", action="store_true", help="Enable experimental adaptive looping override")
    p_st.add_argument("--loop-depth", type=int, choices=VALID_LOOP_DEPTHS, help="Override loop depth D (1, 2, or 3)")
    p_st.add_argument("--loop-adapter-dir", help="Override native 1214 loop adapter path")
    p_st.add_argument("--litetree-path", help="Override optional host path to adapters/litetree_dspark_v1.bin")
    p_st.add_argument("--no-wait", action="store_true", help="Do not wait for /health after starting containers")
    p_st.add_argument("--wait-timeout", type=int, default=240, help="Health wait timeout in seconds (default: 240)")

    # stop
    p_sp = sub.add_parser("stop", help="Cleanly stop 2-node containers on head and worker.")
    p_sp.add_argument("--config", help="Path to scripts/config.env or JSON config")
    p_sp.add_argument("--runtime", choices=VALID_RUNTIMES, help="Container runtime override")
    p_sp.add_argument("--dry-run", action="store_true", help="Print stop commands without executing")

    # status
    p_stat = sub.add_parser("status", help="Read-only 2-node container and /health check.")
    p_stat.add_argument("--config", help="Path to scripts/config.env or JSON config")
    p_stat.add_argument("--runtime", choices=VALID_RUNTIMES, help="Container runtime override")
    p_stat.add_argument("--skip-worker", action="store_true", help="Check local head node only")
    p_stat.add_argument("--json", action="store_true", help="Output JSON status")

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
        if args.command in ("wizard", "setup"):
            return _cmd_wizard(args, root)
        if args.command == "download-plan":
            return _cmd_download_plan(args, root)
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
