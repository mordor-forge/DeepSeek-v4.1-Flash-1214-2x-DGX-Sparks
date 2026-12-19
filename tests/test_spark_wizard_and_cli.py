"""Tests for setup wizard, config validation, download-plan, CLI subcommands, and SKILL.md."""
from __future__ import annotations

import contextlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
from collections.abc import Mapping, Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from spark_setup.cli import main as cli_main
from spark_setup.config import ClusterConfig
from spark_setup.defaults import (
    DEFAULT_HF_WEIGHTS_REPO,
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


class WizardAndDownloadPlanTests(unittest.TestCase):
    def test_interactive_wizard_accepts_defaults_and_d3_looping(self) -> None:
        # 1. Accept every default with Enter (Podman, direct-fp8, 1M ctx, 1.5M pool, 4G RAM, 128G spill, looping OFF)
        answers = iter([""] * 25)
        buf = io.StringIO()
        cfg = run_interactive_wizard(input_fn=lambda _p: next(answers, ""), out=buf)
        self.assertEqual(cfg.container_runtime, "podman")
        self.assertEqual(cfg.weight_profile, "direct-fp8-1214-37L")
        self.assertEqual(cfg.hf_weights_repo, "mordor-forge/DeepSeek-V4.1-Flash-1214-2xSpark-FP8")
        self.assertEqual(cfg.context_tokens, 1048576)
        self.assertEqual(cfg.kv_pool_tokens, 1572864)
        self.assertEqual(cfg.prompt_cache_gib, 4)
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
                "1572864",            # kv_pool
                "4",                  # prompt_cache_gib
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

        res_rc = subprocess.run(
            [
                str(ROOT / "overlay" / "build_rank_cache.sh"),
                "--runtime",
                "podman",
                "--model-dir",
                "/srv/models/ckpt",
                "--out-dir",
                "/srv/models/rc",
                "--rank",
                "0",
                "--dry-run",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res_rc.returncode, 0, res_rc.stderr)
        self.assertIn("podman run --rm --network none --security-opt label=disable", res_rc.stdout)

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


if __name__ == "__main__":
    unittest.main()
