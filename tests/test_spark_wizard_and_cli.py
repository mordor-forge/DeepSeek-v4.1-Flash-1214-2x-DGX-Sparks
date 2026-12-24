"""Tests for setup wizard, config validation, download-plan, CLI subcommands, and SKILL.md."""
from __future__ import annotations

import contextlib
import hashlib
import http.server
import io
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
import unittest
from collections.abc import Mapping, Sequence
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from spark_setup.cli import _ensure_api_key_file
from spark_setup.cli import main as cli_main
from spark_setup.config import ClusterConfig
from spark_setup.defaults import (
    DEFAULT_HF_WEIGHTS_REPO,
    EXIT_FAIL,
    EXIT_OK,
    EXIT_USAGE,
    OFFICIAL_ENGRAM_SHARDS,
)
from spark_setup.ssh import CommandResult
from spark_setup.wizard import (
    build_download_plan,
    format_download_plan,
    run_interactive_wizard,
)


class ConfigValidationTests(unittest.TestCase):
    def test_defaults_valid_and_env_roundtrip(self) -> None:
        cfg = ClusterConfig(
            ssh_user="spark",
            master_addr="198.51.100.10",
            worker_addr="198.51.100.11",
            container_runtime="podman",
        )
        self.assertEqual(cfg.validate(), [])
        with tempfile.TemporaryDirectory() as td:
            env_path = Path(td) / "config.env"
            json_path = Path(td) / "config.json"
            cfg.save_env(env_path)
            cfg.save_json(json_path)

            loaded_env = ClusterConfig.load(env_path)
            loaded_json = ClusterConfig.load(json_path)
            self.assertEqual(loaded_env.to_dict(), cfg.to_dict())
            self.assertEqual(loaded_json.to_dict(), cfg.to_dict())

    def test_legacy_docker_cmd_compatibility(self) -> None:
        cfg = ClusterConfig.from_env_dict({"DOCKER_CMD": "docker", "WORKER": "ops@10.0.0.2"})
        self.assertEqual(cfg.container_runtime, "docker")
        self.assertEqual(cfg.ssh_user, "ops")
        self.assertEqual(cfg.worker_addr, "10.0.0.2")

        cfg_pod = ClusterConfig.from_env_dict({"DOCKER_CMD": "/usr/local/bin/my-podman-wrap"})
        self.assertEqual(cfg_pod.container_runtime, "podman")
        self.assertEqual(cfg_pod.container_cmd, "/usr/local/bin/my-podman-wrap")

    def test_validation_catches_invalid_settings_and_1017_adapter(self) -> None:
        bad = ClusterConfig(
            master_addr="bad host!",
            port=70000,
            context_tokens=1048576,
            kv_pool_tokens=524288,  # < context
            moe_top_p=1.5,
            experimental_looping=True,
            loop_depth=2,
            loop_adapter_dir="",  # missing required adapter
        )
        errs = bad.validate()
        self.assertGreaterEqual(len(errs), 5)

        contaminated = ClusterConfig(
            experimental_looping=True,
            loop_depth=2,
            loop_adapter_dir="/srv/models/1017-R5-A@300",
        )
        errs_1017 = contaminated.validate()
        self.assertTrue(any("1017" in e for e in errs_1017))

    def test_config_hardening_spill_rep_guard_runtime_env_profile_worker_and_overrides(self) -> None:
        from spark_setup.config import parse_env_file

        # 1. SPILL_MIN_FREE_GIB, rep-guard thresholds, and extra TF_*/NCCL_* env_overrides roundtrip
        with tempfile.TemporaryDirectory() as td:
            env_file = Path(td) / "custom.env"
            env_file.write_text(
                "# Comment line\n"
                'export WORKER="ops@198.51.100.22" # inline comment\n'
                "SPILL_MIN_FREE_GIB=100\n"
                "TF_DS_REP_GUARD=true\n"
                "TF_DS_REP_GUARD_MIN_TOKENS=256\n"
                "TF_DS_REP_GUARD_MIN_REPS=10\n"
                "TF_DS_DENSE_V3=false # profile override normalized to 0\n"
                'TF_DS_ROUND_MS="21.60,22.00" # quoted profile override\n'
                "TF_DS_R66_HEDGE=no\n"
                "NCCL_DEBUG=WARN\n"
                "TF_DS_TOPK_RADIX_V2=\n",
                encoding="utf-8",
            )
            parsed = parse_env_file(env_file)
            self.assertEqual(parsed["WORKER"], "ops@198.51.100.22")
            self.assertEqual(parsed["TF_DS_ROUND_MS"], "21.60,22.00")

            cfg = ClusterConfig.from_env_dict(parsed)
            self.assertEqual(cfg.validate(repo_root=ROOT), [])
            self.assertEqual(cfg.worker, "ops@198.51.100.22")
            self.assertEqual(cfg.spill_min_free_gib, 100)
            self.assertEqual(cfg.tf_ds_rep_guard_min_tokens, 256)
            self.assertEqual(cfg.tf_ds_rep_guard_min_reps, 10)
            self.assertTrue(cfg.tf_ds_topk_radix_v2)
            self.assertEqual(cfg.env_overrides["TF_DS_DENSE_V3"], "0")
            self.assertEqual(cfg.env_overrides["TF_DS_ROUND_MS"], "21.60,22.00")
            self.assertEqual(cfg.env_overrides["TF_DS_R66_HEDGE"], "0")
            self.assertEqual(cfg.env_overrides["NCCL_DEBUG"], "WARN")

            # Round-trip save_env & save_json preserves env_overrides and SPILL_MIN_FREE_GIB
            rt_env = Path(td) / "rt.env"
            rt_json = Path(td) / "rt.json"
            cfg.save_env(rt_env)
            cfg.save_json(rt_json)
            self.assertEqual(ClusterConfig.load(rt_env).to_dict(), cfg.to_dict())
            self.assertEqual(ClusterConfig.load(rt_json).to_dict(), cfg.to_dict())

            # Malformed lines rejected by parse_env_file
            bad_env = Path(td) / "bad.env"
            bad_env.write_text("garbage-no-equals\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                parse_env_file(bad_env)

        # 2. NVME_SPILL_GIB > 128 rejected when TF_DS_SPILL_CHUNK_ENGINE=0 (P1-06)
        cfg_bad_spill = ClusterConfig(nvme_spill_gib=512, tf_ds_spill_chunk_engine=False)
        self.assertTrue(any("TF_DS_SPILL_CHUNK_ENGINE=1" in e for e in cfg_bad_spill.validate()))
        cfg_ok_spill = ClusterConfig(nvme_spill_gib=512, tf_ds_spill_chunk_engine=True, spill_min_free_gib=100)
        self.assertEqual(cfg_ok_spill.validate(), [])

        # 3. Runtime flavor/cmd conflict detection and override rules (P0-09)
        cfg_rt_bad = ClusterConfig(container_runtime="docker", container_cmd="/usr/bin/podman")
        self.assertTrue(any("Contradictory runtime" in e for e in cfg_rt_bad.validate()))
        cfg_rt_ws = ClusterConfig(container_runtime="podman", container_cmd="podman --remote")
        self.assertTrue(any("without spaces" in e for e in cfg_rt_ws.validate()))
        cfg_rt_opaque = ClusterConfig(container_runtime="docker", container_cmd="/opt/custom-rt")
        self.assertEqual(cfg_rt_opaque.validate(), [])
        cfg_rt_opaque.set_runtime_override("podman")
        self.assertEqual(cfg_rt_opaque.container_cmd, "/opt/custom-rt")
        cfg_rt_bad.set_runtime_override("docker")
        self.assertEqual(cfg_rt_bad.container_cmd, "")

        # 4. Missing ENV_PROFILE fails validation (P0-10)
        cfg_missing_prof = ClusterConfig(env_profile="engine/does-not-exist.example")
        self.assertTrue(any("ENV_PROFILE" in e for e in cfg_missing_prof.validate(repo_root=ROOT)))
        cfg_abs_missing = ClusterConfig(env_profile="/nonexistent/path/profile.env")
        self.assertTrue(any("ENV_PROFILE" in e for e in cfg_abs_missing.validate()))

        # 5. Authoritative WORKER conflict detection (P1-01)
        cfg_worker_conflict = ClusterConfig.from_env_dict(
            {"WORKER": "alice@198.51.100.11", "SSH_USER": "bob", "WORKER_ADDR": "198.51.100.99"}
        )
        self.assertTrue(any("Conflicting WORKER" in e for e in cfg_worker_conflict.validate()))
        cfg_worker_conflict.set_worker_target(worker="carol@198.51.100.33")
        self.assertEqual(cfg_worker_conflict.validate(), [])
        self.assertEqual(cfg_worker_conflict.worker, "carol@198.51.100.33")

        # 6. Strict CONTAINER_NAME regex, LOOP_DEPTH 1..3, case-insensitive 1017 regex, invalid booleans
        for bad_name in ("foo/bar", "foo:bar", "foo@bar", "foo,bar", "-leading"):
            self.assertTrue(
                any("CONTAINER_NAME" in e for e in ClusterConfig(container_name=bad_name).validate()),
                f"Expected invalid CONTAINER_NAME {bad_name!r} to be rejected",
            )
        self.assertTrue(any("LOOP_DEPTH" in e for e in ClusterConfig(loop_depth=4).validate()))
        self.assertTrue(any("LOOP_DEPTH" in e for e in ClusterConfig(loop_depth=0).validate()))
        for bad_adapter in ("/srv/models/R5a_000300", "/srv/models/r5-a", "/srv/models/foo-1017-bar"):
            self.assertTrue(
                any("1017" in e for e in ClusterConfig(loop_adapter_dir=bad_adapter).validate()),
                f"Expected 1017 path {bad_adapter!r} to be rejected",
            )
        self.assertTrue(any("TF_DS_REP_GUARD_MIN_TOKENS" in e for e in ClusterConfig(tf_ds_rep_guard_min_tokens=1).validate()))
        self.assertTrue(any("TF_DS_REP_GUARD_MIN_REPS" in e for e in ClusterConfig(tf_ds_rep_guard_min_reps=1).validate()))
        with self.assertRaises(ValueError):
            ClusterConfig.from_env_dict({"TF_DS_REP_GUARD": "definitely-not-a-bool"})


class WizardAndDownloadPlanTests(unittest.TestCase):
    def test_interactive_wizard_accepts_defaults_and_d3_looping(self) -> None:
        # 1. Accept every default with Enter (Podman, direct-fp8, 1M ctx, 4.19M pool, 3G RAM, 128G spill, looping OFF)
        answers = iter([""] * 25)
        buf = io.StringIO()
        cfg = run_interactive_wizard(input_fn=lambda _p: next(answers, ""), out=buf)
        self.assertEqual(cfg.container_runtime, "podman")
        self.assertEqual(cfg.weight_profile, "direct-fp8-1214-37L")
        self.assertEqual(cfg.hf_weights_repo, "mordor-forge/DeepSeek-V4.1-Flash-1214-2xSpark-FP8")
        self.assertEqual(cfg.context_tokens, 1048576)
        self.assertEqual(cfg.kv_pool_tokens, 4194304)
        self.assertEqual(cfg.prompt_cache_gib, 3)
        self.assertEqual(cfg.nvme_spill_gib, 128)
        self.assertEqual(cfg.moe_top_p, 1.0)
        self.assertFalse(cfg.experimental_looping)
        self.assertEqual(cfg.loop_depth, 1)

        # 2. Interactive Docker + experimental D=3 looping opt-in
        custom_answers = iter(
            [
                "alice",              # ssh_user
                "10.10.0.10",         # master_addr
                "10.10.0.11",         # worker_addr
                "enp1s0f1np1",        # socket_ifname
                "rocep1s0f1,roceP2p1s0f1",  # rdma_hcas
                "3",                  # gid
                "docker",             # runtime (skips cdi_gpu_device prompt)
                "localhost/tf:rc23",  # image
                "direct-fp8-1214-37L",  # weight_profile
                "custom-org/1214-fp8",  # hf_weights_repo
                "deepseek-ai/DeepSeek-V4.1-Flash-1214",  # engram_repo
                "/data/spark",        # model_root
                "127.0.0.1",          # host
                "8888",               # port
                "1048576",            # context
                "4194304",            # kv_pool
                "3",                  # prompt_cache_gib
                "128",                # nvme_spill_gib
                "y",                  # experimental_looping
                "3",                  # loop_depth = 3
                "auto",               # loop_mode
                "/data/spark/sushi-dsv41-loop-v1",  # loop_adapter_dir
                "y",                  # loop_tree3
                "n",                  # enable_carveout
            ]
        )
        cfg2 = run_interactive_wizard(input_fn=lambda _p: next(custom_answers), out=io.StringIO())
        self.assertEqual(cfg2.container_runtime, "docker")
        self.assertEqual(cfg2.ssh_user, "alice")
        self.assertTrue(cfg2.experimental_looping)
        self.assertEqual(cfg2.loop_depth, 3)
        self.assertTrue(cfg2.loop_tree3)
        self.assertEqual(cfg2.loop_adapter_dir, "/data/spark/sushi-dsv41-loop-v1")
        self.assertEqual(cfg2.r0_engram_dir, "/data/spark/dsv41-1214-engram")

    def test_download_plan_matches_live_hf_layout_and_engram_shards(self) -> None:
        cfg = ClusterConfig()
        plan = build_download_plan(cfg)
        self.assertEqual(plan["hf_weights_repo"], DEFAULT_HF_WEIGHTS_REPO)
        self.assertEqual(plan["hf_weights_repo"], "mordor-forge/DeepSeek-V4.1-Flash-1214-2xSpark-FP8")
        self.assertFalse(plan["hf_repo_is_placeholder"])
        self.assertEqual(plan["optional_adapter_subdir"], "adapters/sushi-dsv41-loop-v1")
        self.assertEqual(plan["optional_litetree_file"], "adapters/litetree_dspark_v1.bin")
        self.assertEqual(plan["engram_repo"], "deepseek-ai/DeepSeek-V4.1-Flash-1214")
        self.assertEqual(plan["engram_shards"], list(OFFICIAL_ENGRAM_SHARDS))
        for sub in ("tables", "kit", "dense-overlay", "rank-cache", "tfpw"):
            self.assertIn(sub, plan["hf_package_subdirs"])
        text = format_download_plan(plan)
        self.assertIn("model-00047-of-00048.safetensors", text)
        self.assertIn("model-00048-of-00048.safetensors", text)
        self.assertIn("SHA256SUMS.txt", text)
        self.assertIn("model-vision.safetensors", text)
        self.assertIn("rank1of2-*.bin", text)

    def test_wire_directories_creates_direct_symlinks_not_nested(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "models"
            cfg = ClusterConfig()
            cfg.apply_model_root(str(root))
            cfg.experimental_looping = True
            cfg.loop_depth = 2
            cfg.loop_adapter_dir = str(root / "sushi-dsv41-loop-v1")

            plan = build_download_plan(cfg)
            pack = Path(plan["weights_pack_dir"])
            for sub in ("tfpw", "tables", "kit", "dense-overlay", "rank-cache", "adapters/sushi-dsv41-loop-v1"):
                (pack / sub).mkdir(parents=True, exist_ok=True)

            script = "set -eu\n" + "\n".join(plan["commands"]["wire_directories"]) + "\n"
            proc = subprocess.run(["/bin/sh"], input=script, capture_output=True, text=True, check=False)
            self.assertEqual(proc.returncode, 0, proc.stderr)

            for dst, expected_src in (
                (Path(cfg.tffpw_dir), pack / "tfpw"),
                (Path(cfg.tfq3_tables_dir), pack / "tables"),
                (Path(cfg.r0_kit_dir), pack / "kit"),
                (Path(cfg.r0_model_dir), pack / "dense-overlay"),
                (Path(cfg.r0_rank_cache_dir), pack / "rank-cache"),
                (Path(cfg.loop_adapter_dir), pack / "adapters" / "sushi-dsv41-loop-v1"),
            ):
                self.assertTrue(dst.is_symlink(), f"Expected symlink at {dst}, got dir/file")
                self.assertEqual(dst.resolve(), expected_src.resolve())

            for real_dir in (Path(cfg.r0_engram_dir), Path(cfg.r0_spill_dir)):
                self.assertTrue(real_dir.is_dir() and not real_dir.is_symlink())

    def test_rank1_sync_uses_real_hf_pack_sources_and_aHL_no_dangling_symlinks(self) -> None:
        # Blind-review P0 regression: rank1_sync must source real files inside weights_pack_dir
        # and use `rsync -aHL` so Worker NEVER receives dangling symlinks!
        cfg = ClusterConfig(ssh_user="ops", worker_addr="198.51.100.11")
        plan = build_download_plan(cfg)
        pack_dir = plan["weights_pack_dir"]

        for item in plan["rank1_sync"]:
            self.assertIn("-aHL", item["rsync_argv"], f"Expected -aHL in {item['rsync_argv']}")
            self.assertIn("-aHL", item["verify_argv"], f"Expected -aHL in {item['verify_argv']}")
            if "Engram" not in item["what"]:
                self.assertTrue(
                    item["src"].startswith(pack_dir + "/"),
                    f"Expected rank1_sync {item['what']!r} to source real pack files under {pack_dir}/, got {item['src']!r}",
                )

        # Real local rsync -aHL execution test (when rsync is installed): copy via a symlinked dir -> regular file on dst!
        rsync_bin = shutil.which("rsync")
        if rsync_bin:
            with tempfile.TemporaryDirectory() as td:
                root = Path(td)
                real_src = root / "real_pack" / "tables"
                real_src.mkdir(parents=True)
                (real_src / "pw_fp8_tables.bin").write_bytes(b"TABLE_PAYLOAD_1234")
                link_src = root / "symlink_tables"
                link_src.symlink_to(real_src)
                dst_worker = root / "worker_tables"
                dst_worker.mkdir()

                p_copy = subprocess.run(
                    [rsync_bin, "-aHL", f"{link_src}/", f"{dst_worker}/"],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(p_copy.returncode, 0, p_copy.stderr)
                copied = dst_worker / "pw_fp8_tables.bin"
                self.assertTrue(copied.is_file() and not copied.is_symlink(), "Worker must receive regular file, not symlink")

                # Checksum verification returns empty output when identical, non-empty after 1-byte tamper
                p_chk_ok = subprocess.run(
                    [rsync_bin, "-aHL", "--checksum", "--dry-run", "--itemize-changes", f"{link_src}/", f"{dst_worker}/"],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(p_chk_ok.returncode, 0, p_chk_ok.stderr)
                self.assertEqual(p_chk_ok.stdout.strip(), "")

                copied.write_bytes(b"TABLE_PAYLOAD_9999")
                p_chk_bad = subprocess.run(
                    [rsync_bin, "-aHL", "--checksum", "--dry-run", "--itemize-changes", f"{link_src}/", f"{dst_worker}/"],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(p_chk_bad.returncode, 0, p_chk_bad.stderr)
                self.assertIn("pw_fp8_tables.bin", p_chk_bad.stdout)


class CliSubcommandAndSkillTests(unittest.TestCase):
    def test_cli_non_interactive_wizard_and_dry_run_lifecycle(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_env = Path(td) / "config.env"
            out_json = Path(td) / "config.json"

            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                rc = cli_main(
                    [
                        "wizard",
                        "--non-interactive",
                        "--master-ip",
                        "198.51.100.10",
                        "--worker-ip",
                        "198.51.100.11",
                        "--ssh-user",
                        "ubuntu",
                        "--runtime",
                        "podman",
                        "--output",
                        str(out_env),
                        "--json-out",
                        str(out_json),
                    ],
                    repo_root=ROOT,
                )
            self.assertEqual(rc, EXIT_OK)
            self.assertTrue(out_env.is_file())
            self.assertTrue(out_json.is_file())

            # Reject bad config in non-interactive wizard
            err_buf = io.StringIO()
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err_buf):
                rc_bad = cli_main(
                    [
                        "wizard",
                        "--non-interactive",
                        "--experimental-looping",
                        "--loop-depth",
                        "2",
                        "--loop-adapter-dir",
                        "/srv/models/1017-r5a",
                        "--dry-run",
                    ],
                    repo_root=ROOT,
                )
            self.assertEqual(rc_bad, EXIT_USAGE)
            self.assertIn("1017", err_buf.getvalue())

            # Dry-run start, stop, build-engine, download-plan
            for args in (
                ["download-plan", "--config", str(out_env), "--json"],
                ["build-engine", "--config", str(out_env), "--dry-run"],
                ["build-engine", "--config", str(out_env), "--runtime", "docker", "--dry-run"],
                ["start", "--config", str(out_env), "--dry-run"],
                ["start", "--config", str(out_env), "--runtime", "docker", "--dry-run"],
                ["stop", "--config", str(out_env), "--dry-run"],
            ):
                out_buf = io.StringIO()
                with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(io.StringIO()):
                    self.assertEqual(cli_main(args, repo_root=ROOT), EXIT_OK, f"CLI failed for {args}")
                if "--json" in args:
                    parsed = json.loads(out_buf.getvalue())
                    self.assertIn("hf_weights_repo", parsed)

    def test_shell_helpers_dry_run(self) -> None:
        res_bld = subprocess.run(
            [str(ROOT / "engine" / "build_engine.sh"), "--runtime", "podman", "--fork-tag", "v1214-spark-r1", "--dry-run"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res_bld.returncode, 0, res_bld.stderr)
        self.assertIn("podman build", res_bld.stdout)
        self.assertIn("localhost/tensorfold-dsv41:v1214-spark-r1", res_bld.stdout)

    def test_status_subcommand_with_mocked_runner(self) -> None:
        class MockStatusRunner:
            def run(
                self,
                argv: Sequence[str],
                *,
                stdin_text: str | None = None,
                timeout: float = 30.0,
                env: Mapping[str, str] | None = None,
            ) -> CommandResult:
                return CommandResult(0, "Up 2 hours\n", "", tuple(argv))

        # Port 1 unlikely to have /health -> returns EXIT_FAIL cleanly while printing JSON
        out_buf = io.StringIO()
        with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(io.StringIO()):
            rc = cli_main(["status", "--skip-worker", "--json"], repo_root=ROOT, runner=MockStatusRunner())
        self.assertIn(rc, (0, 1))
        self.assertIn("health_ok", json.loads(out_buf.getvalue()))

    def test_agent_install_skill_structure_and_guardrails(self) -> None:
        skill_path = ROOT / "skills" / "deploy-2x-spark" / "SKILL.md"
        self.assertTrue(skill_path.is_file())
        text = skill_path.read_text(encoding="utf-8")
        # YAML frontmatter checks
        self.assertTrue(text.startswith("---\n"))
        self.assertIn("name: deploy-2x-spark\n", text)
        self.assertIn("description:", text)
        # Hard safety guardrails
        self.assertIn("doctor --json", text)
        self.assertIn("confirmation", text.lower())
        self.assertIn("untrusted", text.lower())
        self.assertIn("1017", text)
        self.assertIn("podman", text.lower())
        self.assertIn("docker", text.lower())
        self.assertIn("47-48", text)
        # Ensure exact CLI wrapper referenced
        self.assertIn("./scripts/spark-setup", text)

    def test_build_engine_worker_streaming_local_only_and_push_only(self) -> None:
        class RecordingBuildRunner:
            def __init__(self, *, local_image_exists: bool = True, pipeline_rc: int = 0) -> None:
                self.local_image_exists = local_image_exists
                self.pipeline_rc = pipeline_rc
                self.runs: list[tuple[str, ...]] = []
                self.pipelines: list[tuple[tuple[str, ...], tuple[str, ...]]] = []

            def run(
                self,
                argv: Sequence[str],
                *,
                stdin_text: str | None = None,
                timeout: float = 30.0,
                env: Mapping[str, str] | None = None,
            ) -> CommandResult:
                t = tuple(argv)
                self.runs.append(t)
                if len(t) >= 3 and t[1:3] == ("image", "inspect"):
                    return CommandResult(0 if self.local_image_exists else 1, "", "" if self.local_image_exists else "not found", t)
                return CommandResult(0, "built ok\n", "", t)

            def run_pipeline(
                self,
                src_argv: Sequence[str],
                dst_argv: Sequence[str],
                *,
                timeout: float = 3600.0,
                env: Mapping[str, str] | None = None,
            ) -> CommandResult:
                self.pipelines.append((tuple(src_argv), tuple(dst_argv)))
                return CommandResult(
                    self.pipeline_rc,
                    "Loaded image\n" if self.pipeline_rc == 0 else "",
                    "" if self.pipeline_rc == 0 else "ssh pipe failed",
                    (*tuple(src_argv), "|", *tuple(dst_argv)),
                )

        with tempfile.TemporaryDirectory() as td:
            cfg_path = Path(td) / "config.env"
            ClusterConfig(ssh_user="ops", worker_addr="198.51.100.11").save_env(cfg_path)

            # 1. --dry-run --json includes BOTH build_argv and transfer_pipeline by default
            out_dry = io.StringIO()
            with contextlib.redirect_stdout(out_dry), contextlib.redirect_stderr(io.StringIO()):
                rc_dry = cli_main(["build-engine", "--config", str(cfg_path), "--dry-run", "--json"], repo_root=ROOT)
            self.assertEqual(rc_dry, EXIT_OK)
            dry_data = json.loads(out_dry.getvalue())
            self.assertFalse(dry_data["local_only"])
            self.assertIn("podman build", dry_data["build_command"])
            self.assertIn("podman save", dry_data["transfer_pipeline"])
            self.assertIn("podman load", dry_data["transfer_pipeline"])

            # 2. --local-only builds locally and skips Worker streaming
            r_local = RecordingBuildRunner()
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                rc_l = cli_main(["build-engine", "--config", str(cfg_path), "--local-only"], repo_root=ROOT, runner=r_local)
            self.assertEqual(rc_l, EXIT_OK)
            self.assertEqual(len(r_local.runs), 1)
            self.assertEqual(r_local.runs[0][:2], ("podman", "build"))
            self.assertEqual(r_local.pipelines, [])

            # 3. Default executes Head build AND streams to Worker
            r_both = RecordingBuildRunner()
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                rc_b = cli_main(["build-engine", "--config", str(cfg_path)], repo_root=ROOT, runner=r_both)
            self.assertEqual(rc_b, EXIT_OK)
            self.assertEqual(len(r_both.runs), 1)
            self.assertEqual(len(r_both.pipelines), 1)
            self.assertEqual(r_both.pipelines[0][0][:2], ("podman", "save"))
            self.assertEqual(r_both.pipelines[0][1][-2:], ("podman", "load"))

            # 4. --push-only skips build, checks local image, fails fast if missing, succeeds if present
            r_missing = RecordingBuildRunner(local_image_exists=False)
            err_m = io.StringIO()
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err_m):
                rc_m = cli_main(["build-engine", "--config", str(cfg_path), "--push-only"], repo_root=ROOT, runner=r_missing)
            self.assertEqual(rc_m, EXIT_FAIL)
            self.assertIn("not found", err_m.getvalue())
            self.assertEqual(r_missing.pipelines, [])

            r_push = RecordingBuildRunner(local_image_exists=True)
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                rc_p = cli_main(["build-engine", "--config", str(cfg_path), "--push-only"], repo_root=ROOT, runner=r_push)
            self.assertEqual(rc_p, EXIT_OK)
            self.assertEqual(len(r_push.pipelines), 1)

    def test_start_preflight_image_rollback_on_rank0_failure_health_timeout_and_sigint(self) -> None:
        class LifecycleRunner:
            def __init__(
                self,
                *,
                head_has_img: bool = True,
                worker_has_img: bool = True,
                rank0_rc: int = 0,
            ) -> None:
                self.head_has_img = head_has_img
                self.worker_has_img = worker_has_img
                self.rank0_rc = rank0_rc
                self.events: list[str] = []

            def run(
                self,
                argv: Sequence[str],
                *,
                stdin_text: str | None = None,
                timeout: float = 30.0,
                env: Mapping[str, str] | None = None,
            ) -> CommandResult:
                t = tuple(argv)
                if t and t[0] == "ssh":
                    script = stdin_text or ""
                    if "IMAGE_STATE=" in script:
                        self.events.append("worker:image_inspect")
                        state = "present" if self.worker_has_img else "missing"
                        return CommandResult(0, f"IMAGE_STATE={state}\n", "", t)
                    if "rm -f" in script:
                        self.events.append("worker:stop")
                        return CommandResult(0, "", "", t)
                    if "logs --tail" in script:
                        self.events.append("worker:logs")
                        return CommandResult(0, "worker log line\n", "", t)
                    if "tf-dsv41-lanes" in script:
                        self.events.append("worker:start")
                        return CommandResult(0, "worker-cid\n", "", t)
                    return CommandResult(0, "", "", t)
                if len(t) >= 3 and t[1:3] == ("image", "inspect"):
                    self.events.append("head:image_inspect")
                    return CommandResult(0 if self.head_has_img else 1, "", "" if self.head_has_img else "no image", t)
                if len(t) >= 3 and t[1:3] == ("rm", "-f"):
                    self.events.append("head:stop")
                    return CommandResult(0, "", "", t)
                if len(t) >= 2 and t[1] == "logs":
                    self.events.append("head:logs")
                    return CommandResult(0, "head log line\n", "", t)
                if len(t) >= 2 and t[1] == "run":
                    self.events.append("head:start")
                    return CommandResult(
                        self.rank0_rc,
                        "head-cid\n" if self.rank0_rc == 0 else "",
                        "" if self.rank0_rc == 0 else "rank0 boom",
                        t,
                    )
                return CommandResult(0, "", "", t)

        with tempfile.TemporaryDirectory() as td:
            key_path = Path(td) / "api-key"
            cfg_path = Path(td) / "config.env"
            ClusterConfig(
                ssh_user="ops",
                worker_addr="198.51.100.11",
                api_key_file=str(key_path),
                port=1,
            ).save_env(cfg_path)

            # 1. Missing worker image fails fast before touching containers with --push-only hint
            r_no_wimg = LifecycleRunner(head_has_img=True, worker_has_img=False)
            err_wimg = io.StringIO()
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err_wimg):
                rc_wimg = cli_main(["start", "--config", str(cfg_path)], repo_root=ROOT, runner=r_no_wimg)
            self.assertEqual(rc_wimg, EXIT_FAIL)
            self.assertIn("build-engine --push-only", err_wimg.getvalue())
            self.assertNotIn("worker:start", r_no_wimg.events)

            # 2. Rank-0 failure triggers automatic rollback of Rank 1 + worker logs (P0-07)
            r_r0fail = LifecycleRunner(rank0_rc=1)
            err_r0 = io.StringIO()
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err_r0):
                rc_r0 = cli_main(["start", "--config", str(cfg_path)], repo_root=ROOT, runner=r_r0fail)
            self.assertEqual(rc_r0, EXIT_FAIL)
            self.assertIn("worker:logs", r_r0fail.events)
            self.assertEqual(r_r0fail.events.count("worker:stop"), 2)  # pre-stop + rollback stop
            self.assertIn("worker log line", err_r0.getvalue())
            # API key must be created with strict 0600 permissions (P2-07)
            self.assertTrue(key_path.is_file())
            self.assertEqual(stat.S_IMODE(key_path.stat().st_mode), 0o600)

            # 3. /health timeout triggers rollback of BOTH head and worker + logs (P0-07)
            r_timeout = LifecycleRunner(rank0_rc=0)
            err_to = io.StringIO()
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err_to):
                rc_to = cli_main(
                    ["start", "--config", str(cfg_path), "--wait-timeout", "0"],
                    repo_root=ROOT,
                    runner=r_timeout,
                )
            self.assertEqual(rc_to, EXIT_FAIL)
            self.assertIn("head:logs", r_timeout.events)
            self.assertIn("worker:logs", r_timeout.events)
            self.assertEqual(r_timeout.events.count("head:stop"), 2)
            self.assertEqual(r_timeout.events.count("worker:stop"), 2)

            # 4. KeyboardInterrupt (SIGINT) during health wait rolls back BOTH ranks cleanly
            r_sigint = LifecycleRunner(rank0_rc=0)
            with (
                mock.patch("spark_setup.cli.urllib.request.urlopen", side_effect=KeyboardInterrupt),
                contextlib.redirect_stdout(io.StringIO()),
                contextlib.redirect_stderr(io.StringIO()),
            ):
                rc_int = cli_main(
                    ["start", "--config", str(cfg_path), "--wait-timeout", "30"],
                    repo_root=ROOT,
                    runner=r_sigint,
                )
            self.assertEqual(rc_int, EXIT_FAIL)
            self.assertEqual(r_sigint.events.count("head:stop"), 2)
            self.assertEqual(r_sigint.events.count("worker:stop"), 2)

            # 5. _ensure_api_key_file repairs world-readable permissions & empty file atomically
            wide_key = Path(td) / "wide-key"
            wide_key.write_text("", encoding="utf-8")
            os.chmod(wide_key, 0o644)
            _ensure_api_key_file(wide_key)
            self.assertEqual(stat.S_IMODE(wide_key.stat().st_mode), 0o600)
            self.assertTrue(wide_key.read_text(encoding="utf-8").strip())

    def test_stop_propagates_real_errors_and_tolerates_not_found(self) -> None:
        class StopRunner:
            def __init__(self, local_res: CommandResult, remote_res: CommandResult) -> None:
                self.local_res = local_res
                self.remote_res = remote_res

            def run(
                self,
                argv: Sequence[str],
                *,
                stdin_text: str | None = None,
                timeout: float = 30.0,
                env: Mapping[str, str] | None = None,
            ) -> CommandResult:
                if argv and argv[0] == "ssh":
                    return self.remote_res
                return self.local_res

        with tempfile.TemporaryDirectory() as td:
            cfg_path = Path(td) / "config.env"
            ClusterConfig(ssh_user="ops", worker_addr="198.51.100.11").save_env(cfg_path)

            # Tolerates "no such container" cleanly -> exit 0
            r_nf = StopRunner(
                CommandResult(1, "", "Error: no such container: tensorfold-dsv41-1214"),
                CommandResult(0, "", ""),
            )
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                rc_nf = cli_main(["stop", "--config", str(cfg_path)], repo_root=ROOT, runner=r_nf)
            self.assertEqual(rc_nf, EXIT_OK)

            # Real SSH failure -> exit 1 (P0-08)
            r_ssh_err = StopRunner(
                CommandResult(0, "stopped\n", ""),
                CommandResult(255, "", "ssh: connect to host 198.51.100.11 port 22: Connection timed out"),
            )
            err_buf = io.StringIO()
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err_buf):
                rc_err = cli_main(["stop", "--config", str(cfg_path)], repo_root=ROOT, runner=r_ssh_err)
            self.assertEqual(rc_err, EXIT_FAIL)
            self.assertIn("Connection timed out", err_buf.getvalue())

    def test_status_requires_health_and_both_containers_running(self) -> None:
        class HealthHandler(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b'{"status":"ok"}')

            def log_message(self, format: str, *args: object) -> None:
                return

        class StatusRunner:
            def __init__(self, head_res: CommandResult, worker_res: CommandResult) -> None:
                self.head_res = head_res
                self.worker_res = worker_res

            def run(
                self,
                argv: Sequence[str],
                *,
                stdin_text: str | None = None,
                timeout: float = 30.0,
                env: Mapping[str, str] | None = None,
            ) -> CommandResult:
                if argv and argv[0] == "ssh":
                    return self.worker_res
                return self.head_res

        srv = http.server.HTTPServer(("127.0.0.1", 0), HealthHandler)
        port = srv.server_address[1]
        thread = threading.Thread(target=srv.serve_forever, daemon=True)
        thread.start()
        try:
            with tempfile.TemporaryDirectory() as td:
                cfg_path = Path(td) / "config.env"
                ClusterConfig(host="127.0.0.1", port=port, ssh_user="ops", worker_addr="198.51.100.11").save_env(cfg_path)

                # 1. Healthy + both running -> EXIT_OK and ok: true
                out1 = io.StringIO()
                with contextlib.redirect_stdout(out1), contextlib.redirect_stderr(io.StringIO()):
                    rc1 = cli_main(
                        ["status", "--config", str(cfg_path), "--json"],
                        repo_root=ROOT,
                        runner=StatusRunner(CommandResult(0, "Up 3 hours\n", ""), CommandResult(0, "Up 3 hours\n", "")),
                    )
                self.assertEqual(rc1, EXIT_OK)
                p1 = json.loads(out1.getvalue())
                self.assertTrue(p1["ok"])
                self.assertTrue(p1["head_running"])
                self.assertTrue(p1["worker_running"])

                # 2. /health 200 BUT Worker container missing -> EXIT_FAIL and ok: false (P1-03)
                out2 = io.StringIO()
                with contextlib.redirect_stdout(out2), contextlib.redirect_stderr(io.StringIO()):
                    rc2 = cli_main(
                        ["status", "--config", str(cfg_path), "--json"],
                        repo_root=ROOT,
                        runner=StatusRunner(CommandResult(0, "Up 3 hours\n", ""), CommandResult(0, "", "")),
                    )
                self.assertEqual(rc2, EXIT_FAIL)
                p2 = json.loads(out2.getvalue())
                self.assertTrue(p2["health_ok"])
                self.assertFalse(p2["worker_running"])
                self.assertFalse(p2["ok"])

                # 3. /health 200 BUT Head container exited -> EXIT_FAIL and ok: false
                out3 = io.StringIO()
                with contextlib.redirect_stdout(out3), contextlib.redirect_stderr(io.StringIO()):
                    rc3 = cli_main(
                        ["status", "--config", str(cfg_path), "--json"],
                        repo_root=ROOT,
                        runner=StatusRunner(CommandResult(0, "Exited (137) 2 minutes ago\n", ""), CommandResult(0, "Up 3 hours\n", "")),
                    )
                self.assertEqual(rc3, EXIT_FAIL)
                self.assertFalse(json.loads(out3.getvalue())["ok"])

                # 4. /health 200 BUT Worker SSH error -> EXIT_FAIL, worker_ssh_ok: false, ok: false
                out4 = io.StringIO()
                with contextlib.redirect_stdout(out4), contextlib.redirect_stderr(io.StringIO()):
                    rc4 = cli_main(
                        ["status", "--config", str(cfg_path), "--json"],
                        repo_root=ROOT,
                        runner=StatusRunner(CommandResult(0, "Up 3 hours\n", ""), CommandResult(255, "", "Permission denied")),
                    )
                self.assertEqual(rc4, EXIT_FAIL)
                p4 = json.loads(out4.getvalue())
                self.assertFalse(p4["worker_ssh_ok"])
                self.assertFalse(p4["ok"])
        finally:
            srv.shutdown()
            srv.server_close()

    def test_download_plan_and_fetch_commands_valid_under_real_bash_zsh_and_fish(self) -> None:
        # P1-10 / P1-11: verify every generated download-plan command parses cleanly in bash, zsh, AND fish,
        # and actually execute verify_checksums in each installed shell!
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "models"
            cfg = ClusterConfig(ssh_user="ops", worker_addr="198.51.100.11")
            cfg.apply_model_root(str(root))
            plan = build_download_plan(cfg)

            all_cmds = [
                plan["commands"]["download_quantized_pack"],
                plan["commands"]["verify_checksums"],
                plan["commands"]["download_official_engram"],
                plan["commands"]["verify_engram_head"],
                plan["commands"]["prepare_worker_dirs"],
                *plan["commands"]["wire_directories"],
                *plan["commands"]["verify_rank1_checksums"],
                *(item["rsync_command"] for item in plan["rank1_sync"]),
            ]
            if plan["commands"]["verify_engram_worker"]:
                all_cmds.append(plan["commands"]["verify_engram_worker"])

            # Create a real weights_pack_dir with a valid SHA256SUMS.txt to execute verify_checksums for real
            pack_dir = Path(plan["weights_pack_dir"])
            pack_dir.mkdir(parents=True, exist_ok=True)
            sample_file = pack_dir / "sample.bin"
            sample_file.write_bytes(b"spark-shell-compat-test\n")
            digest = hashlib.sha256(sample_file.read_bytes()).hexdigest()
            (pack_dir / "SHA256SUMS.txt").write_text(f"{digest}  sample.bin\n", encoding="utf-8")

            tested_shells = 0
            for shell_name in ("bash", "zsh", "fish"):
                shell_bin = shutil.which(shell_name)
                if not shell_bin:
                    continue
                tested_shells += 1
                script_text = "\n".join(all_cmds) + "\n"
                syn = subprocess.run([shell_bin, "-n"], input=script_text, capture_output=True, text=True, check=False)
                self.assertEqual(
                    syn.returncode,
                    0,
                    f"Generated download-plan command failed syntax check in {shell_name}: {syn.stderr}\n{script_text}",
                )
                # Real execution of verify_checksums under bash, zsh, AND fish
                exec_res = subprocess.run(
                    [shell_bin, "-c", plan["commands"]["verify_checksums"]],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(
                    exec_res.returncode,
                    0,
                    f"verify_checksums failed in {shell_name}: stdout={exec_res.stdout!r} stderr={exec_res.stderr!r}",
                )
                self.assertIn("sample.bin: OK", exec_res.stdout)
            self.assertGreaterEqual(tested_shells, 1)

            # Verify `spark-setup fetch --dry-run` and `--dry-run --json`
            cfg_path = Path(td) / "config.env"
            cfg.save_env(cfg_path)
            out_f = io.StringIO()
            with contextlib.redirect_stdout(out_f), contextlib.redirect_stderr(io.StringIO()):
                rc_f = cli_main(["fetch", "--config", str(cfg_path), "--dry-run", "--json"], repo_root=ROOT)
            self.assertEqual(rc_f, EXIT_OK)
            self.assertEqual(json.loads(out_f.getvalue())["hf_pack_hashed_files"], 336)

            # Verify `fetch --sync-worker` executes prepare_worker_dirs BEFORE any rsync step
            class RecordingFetchRunner:
                def __init__(self) -> None:
                    self.calls: list[tuple[tuple[str, ...], str | None]] = []

                def run(
                    self,
                    argv: Sequence[str],
                    *,
                    stdin_text: str | None = None,
                    timeout: float = 30.0,
                    env: Mapping[str, str] | None = None,
                ) -> CommandResult:
                    self.calls.append((tuple(argv), stdin_text))
                    return CommandResult(0, "", "", tuple(argv))

            fetch_runner = RecordingFetchRunner()
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                rc_exec = cli_main(
                    ["fetch", "--config", str(cfg_path), "--skip-engram", "--skip-verify", "--skip-wire", "--sync-worker"],
                    repo_root=ROOT,
                    runner=fetch_runner,
                )
            self.assertEqual(rc_exec, EXIT_OK)
            cmds_run = [c[0] for c in fetch_runner.calls]
            ssh_idx = next(i for i, a in enumerate(cmds_run) if a and a[0] == "ssh")
            first_rsync_idx = next(i for i, a in enumerate(cmds_run) if a and a[0] == "rsync")
            self.assertLess(ssh_idx, first_rsync_idx, "prepare_worker_dirs must run before rsync")

    def test_wizard_512g_prompts_spill_min_free_and_shows_tradeoffs(self) -> None:
        answers = iter(
            [
                "ops",                 # ssh_user
                "198.51.100.10",       # master_addr
                "198.51.100.11",       # worker_addr
                "enp1s0f1np1",         # socket_ifname
                "rocep1s0f1,roceP2p1s0f1",  # rdma_hcas
                "3",                   # gid
                "podman",              # runtime
                "nvidia.com/gpu=all",  # cdi
                "localhost/tf:rc29",   # image
                "direct-fp8-1214-37L", # weight_profile
                "mordor-forge/DeepSeek-V4.1-Flash-1214-2xSpark-FP8",
                "deepseek-ai/DeepSeek-V4.1-Flash-1214",
                "/srv/models",         # model_root
                "127.0.0.1",           # host
                "8888",                # port
                "1048576",             # context
                "4194304",             # kv_pool
                "3",                   # prompt_cache_gib
                "512",                 # nvme_spill_gib -> triggers SPILL_MIN_FREE_GIB prompt
                "100",                 # spill_min_free_gib
                "n",                   # experimental_looping
                "n",                   # enable_carveout
            ]
        )
        out_buf = io.StringIO()
        cfg = run_interactive_wizard(input_fn=lambda _p: next(answers), out=out_buf)
        self.assertEqual(cfg.nvme_spill_gib, 512)
        self.assertEqual(cfg.spill_min_free_gib, 100)
        self.assertIn("tip (nvme_spill_gib):", out_buf.getvalue())
        self.assertIn("tip (spill_min_free_gib):", out_buf.getvalue())


if __name__ == "__main__":
    unittest.main()
