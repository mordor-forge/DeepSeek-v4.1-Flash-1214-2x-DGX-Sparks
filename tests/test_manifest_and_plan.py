"""Tests for Certified Environment Manifest, drift comparison, and deployment plan (stdlib-only)."""
from __future__ import annotations

import contextlib
import copy
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from spark_setup.cli import main as cli_main
from spark_setup.config import ClusterConfig
from spark_setup.defaults import EXIT_OK, EXIT_USAGE, SPILL_DISABLE_CLEAR_KEYS
from spark_setup.manifest import (
    DRIFT_INFO,
    DRIFT_MATCH,
    DRIFT_WARN,
    MANIFEST_SCHEMA_VERSION,
    compare_node_to_baseline,
    load_manifest,
    resolve_manifest_path,
    summarize_drift,
    validate_manifest_dict,
)
from spark_setup.plan import (
    PLAN_SCHEMA_VERSION,
    build_deployment_plan,
    format_deployment_plan,
)


def _drift_by_field(items) -> dict[str, object]:
    return {item.field: item for item in items}


class CertifiedManifestTests(unittest.TestCase):
    def test_latest_pointer_resolves_and_loads_certified_manifest(self) -> None:
        resolved = resolve_manifest_path(repo_root=ROOT)
        self.assertEqual(resolved.name, "certified-v1214-spark-rc2.9.json")
        self.assertEqual(resolved.parent.name, "manifests")

        manifest = load_manifest(repo_root=ROOT)
        self.assertEqual(manifest.schema_version, MANIFEST_SCHEMA_VERSION)
        self.assertEqual(manifest.release_id, "v1214-spark-rc2.9")
        self.assertEqual(manifest.certified_date, "2026-12-23")

        # Resolve by release ID and by explicit path
        by_id = load_manifest("v1214-spark-rc2.9", repo_root=ROOT)
        by_path = load_manifest(resolved, repo_root=ROOT)
        self.assertEqual(by_id.to_dict(), manifest.to_dict())
        self.assertEqual(by_path.to_dict(), manifest.to_dict())

    def test_manifest_ground_truth_facts_and_invariants(self) -> None:
        manifest = load_manifest(repo_root=ROOT)

        # Audited fatbins: 12 total compiled/audited, 11 mapped via Containerfile env vars
        self.assertEqual(len(manifest.audited_fatbins), 12)
        self.assertEqual(manifest.engine["audited_fatbins_total"], 12)
        self.assertEqual(manifest.engine["containerfile_env_mapped_fatbins"], 11)
        mapped = [f for f in manifest.audited_fatbins if f.env_var]
        unmapped = [f for f in manifest.audited_fatbins if not f.env_var]
        self.assertEqual(len(mapped), 11)
        self.assertEqual([f.name for f in unmapped], ["dsv41_dense3.fatbin"])
        self.assertEqual(manifest.engine["fork_tag"], "v1214-spark-rc2.9")
        self.assertEqual(manifest.engine["image_tag"], "localhost/tensorfold-dsv41:v1214-spark-rc2.9")

        # Cluster-wide vs per-rank resident parameter arithmetic
        self.assertEqual(manifest.model["total_resident_params_billions"], 552)
        self.assertEqual(manifest.model["per_rank_resident_params_billions"], 276)
        self.assertAlmostEqual(manifest.model["resident_weights_gib_per_node"], 84.5, places=1)
        self.assertAlmostEqual(manifest.model["resident_weights_gib_cluster"], 169.0, places=1)
        self.assertAlmostEqual(manifest.model["effective_bpw"], 2.63, places=2)
        self.assertAlmostEqual(manifest.model["direct_fp8_moe_bpw"], 2.566, places=3)

        # Storage budgets must close to 0.00 GiB across every subtotal
        sb = manifest.storage_budgets_gib
        self.assertAlmostEqual(
            sb["weights_per_node"] + sb["engram_per_node"] + sb["default_spill_per_node"],
            sb["steady_state_per_node"],
            places=2,
        )
        self.assertAlmostEqual(
            sb["steady_state_per_node"] + sb["container_image"],
            sb["upfront_per_node_with_image"],
            places=2,
        )
        self.assertAlmostEqual(
            sb["steady_state_per_node"] + sb["head_temp_rank1_download"],
            sb["head_peak_excl_image"],
            places=2,
        )
        self.assertAlmostEqual(
            sb["upfront_per_node_with_image"] + sb["head_temp_rank1_download"],
            sb["head_peak_incl_image"],
            places=2,
        )
        self.assertAlmostEqual(sb["spill_min_free_4tb_recommended"], 100.0, places=1)
        self.assertTrue(manifest.storage_math_note)

        # HF weight pack counts, pinned table prefixes, NOTICE + assets + adapters subdir
        self.assertEqual(manifest.weights["hf_weights_repo"], "mordor-forge/DeepSeek-V4.1-Flash-1214-2xSpark-FP8")
        self.assertEqual(manifest.weights["total_pack_files"], 338)
        self.assertEqual(manifest.weights["hashed_payload_files"], 336)
        self.assertIn("adapters", manifest.weights["package_subdirs"])
        self.assertIn("NOTICE", manifest.weights["root_metadata_files"])
        self.assertIn("assets/hero-spec-card.png", manifest.weights["asset_files"])
        self.assertEqual(manifest.weights["pinned_table_sha256_prefixes"]["tables/pw_fp8_tables.bin"], "0a51fc71")
        self.assertEqual(manifest.weights["pinned_table_sha256_prefixes"]["tables/pw_v3_tables.bin"], "18f891cf")
        self.assertEqual(
            manifest.weights["engram_required_files"],
            [
                "model-00047-of-00048.safetensors",
                "model-00048-of-00048.safetensors",
                "model.safetensors.index.json",
            ],
        )

        # Certified environment baseline facts
        env = manifest.certified_environment
        self.assertEqual(env["hardware"]["gpu_name"], "NVIDIA GB10")
        self.assertEqual(env["hardware"]["sm_arch"], "sm_121")
        self.assertEqual(env["os"]["dgx_os_version"], "7.6.0")
        self.assertEqual(env["os"]["kernel"], "7.0.0-1025-nvidia")
        self.assertEqual(env["gpu_stack"]["driver_version"], "580.178.04")
        self.assertEqual(env["gpu_stack"]["cuda_version"], "13.0")
        self.assertEqual(env["gpu_stack"]["recommended_clock_cap_mhz"], 2200)
        self.assertEqual(env["container_stack"]["primary_runtime"], "podman")
        self.assertEqual(env["container_stack"]["podman_version"], "4.9.3")
        self.assertEqual(env["container_stack"]["podman_49_max_cdi_version"], "0.6.0")
        self.assertTrue(env["container_stack"].get("memlock_note"))
        self.assertEqual(env["network"]["active_rails"], 2)
        self.assertEqual(env["network"]["mtu"], 4200)
        self.assertEqual(env["network"]["gid_index"], 3)
        self.assertEqual(env["headless"]["systemd_default_target"], "multi-user.target")
        # Headless command MUST run set-default BEFORE isolate so desktop terminals don't die mid-command
        hcmd = env["headless"]["headless_command"]
        self.assertLess(hcmd.index("set-default"), hcmd.index("isolate"))
        # Public display carveout keys (zero internal spark-attic slang in manifest)
        self.assertTrue(env["headless"]["display_carveout_reclaim_optional"])
        self.assertAlmostEqual(env["headless"]["display_carveout_reclaim_gib"], 1.75, places=2)
        self.assertIn("update-initramfs", env["headless"]["display_carveout_remediation"])
        manifest_raw_text = json.dumps(manifest.to_dict()).lower()
        self.assertNotIn("spark_attic", manifest_raw_text)
        self.assertNotIn("spark-attic", manifest_raw_text)
        self.assertEqual(env["python"]["version"], "3.12.3")
        self.assertEqual(env["python"]["huggingface_hub_min"], "0.34")
        self.assertIn("litetree_path", manifest.recommended_defaults)

        # Parameter tradeoff lookups, null non-CLI/non-env flags, and compact baseline summary
        spill_tradeoff = manifest.tradeoff_for("nvme_spill_gib")
        self.assertIsNotNone(spill_tradeoff)
        assert spill_tradeoff is not None
        self.assertEqual(spill_tradeoff.cli_flag, "--spill-gib")
        self.assertIsNotNone(manifest.tradeoff_for("SPILL_MIN_FREE_GIB"))
        self.assertIsNotNone(manifest.tradeoff_for("enable_carveout"))
        clk_tradeoff = manifest.tradeoff_for("gpu_clock_cap")
        self.assertIsNotNone(clk_tradeoff)
        assert clk_tradeoff is not None
        self.assertIsNone(clk_tradeoff.env_var)
        self.assertIsNone(clk_tradeoff.cli_flag)
        self.assertIsNone(manifest.tradeoff_for("nonexistent_knob"))

        summary = manifest.baseline_summary()
        self.assertEqual(summary["release_id"], "v1214-spark-rc2.9")
        for key in ("hardware", "os", "gpu_stack", "container_stack", "network", "headless", "python"):
            self.assertIn(key, summary)

    def test_resolve_manifest_rejects_missing_and_traversal_pointers(self) -> None:
        with self.assertRaises(FileNotFoundError):
            resolve_manifest_path("does-not-exist-v99", repo_root=ROOT)

        with tempfile.TemporaryDirectory() as td:
            fake_repo = Path(td)
            mdir = fake_repo / "manifests"
            mdir.mkdir()
            (mdir / "latest.json").write_text(
                json.dumps({"schema_version": "1.0", "manifest": "../outside.json"}),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                resolve_manifest_path(repo_root=fake_repo)

            (mdir / "latest.json").write_text(
                json.dumps({"schema_version": "1.0", "manifest": "missing-target.json"}),
                encoding="utf-8",
            )
            with self.assertRaises(FileNotFoundError):
                resolve_manifest_path(repo_root=fake_repo)

    def test_validate_manifest_enforces_schema_and_zero_private_leaks(self) -> None:
        base = json.loads((ROOT / "manifests" / "certified-v1214-spark-rc2.9.json").read_text(encoding="utf-8"))
        self.assertEqual(validate_manifest_dict(base), [])

        # Schema version and fatbin count mismatches rejected
        bad_schema = copy.deepcopy(base)
        bad_schema["schema_version"] = "9.9"
        self.assertTrue(any("schema_version" in e for e in validate_manifest_dict(bad_schema)))

        bad_fatbins = copy.deepcopy(base)
        bad_fatbins["engine"]["audited_fatbins_total"] = 99
        bad_fatbins["engine"]["containerfile_env_mapped_fatbins"] = 5
        errs = validate_manifest_dict(bad_fatbins)
        self.assertTrue(any("audited_fatbins_total" in e for e in errs))
        self.assertTrue(any("containerfile_env_mapped_fatbins" in e for e in errs))

        # Forbidden sensitive keys must be rejected
        for forbidden_key in ("serial_number", "board_serial", "hostname", "private_ip", "mac_address", "username", "api_key"):
            mutated = copy.deepcopy(base)
            mutated["certified_environment"]["hardware"][forbidden_key] = "redacted-placeholder"
            errs = validate_manifest_dict(mutated)
            self.assertTrue(
                any(forbidden_key in e for e in errs),
                f"Expected forbidden key {forbidden_key!r} to be rejected",
            )

        # Forbidden sensitive value patterns must be rejected (concatenated so public leak scanner stays clean)
        sensitive_samples = (
            "/ho" + "me/alice/models",
            "box.tail1234." + "ts.net",
            "100." + "64.10.20",
            "192." + "168.1.42",
            "10." + "0.0.5",
            "172." + "16.0.10",
            "fd" + "7a:115c:a1e0::1",
            "aa:bb:" + "cc:dd:ee:ff",
            "node sp" + "ark1 online",
            "node sp" + "ark2 online",
            "GDE" + "-4242",
            "hf_" + "A" * 24,
            "ghp_" + "B" * 24,
            "sk-" + "C" * 24,
        )
        for sample in sensitive_samples:
            mutated = copy.deepcopy(base)
            mutated["model"]["parameter_math_note"] = sample
            errs = validate_manifest_dict(mutated)
            self.assertTrue(errs, f"Expected sensitive sample {sample!r} to be rejected")

    def test_compare_node_to_baseline_match_info_and_warn_drift(self) -> None:
        manifest = load_manifest(repo_root=ROOT)

        # 1. Exact certified baseline -> all MATCH
        certified_obs = {
            "os_pretty": "Ubuntu 24.04.5 LTS",
            "dgx_os_version": "7.6.0",
            "kernel": "7.0.0-1025-nvidia",
            "driver_version": "580.178.04",
            "cuda_version": "13.0",
            "gpu_clock_max_mhz": 2200,
            "systemd_default_target": "multi-user.target",
            "active_display_managers": [],
            "runtime_flavor": "podman",
            "runtime_version": "podman version 4.9.3",
            "cdi_version": "0.6.0",
            "memlock_hard_kib": "unlimited",
            "roce_active_rails": 2,
            "roce_iface_mtu": 4200,
            "rdma_gid_index": 3,
            "python_version": "3.12.3",
            "huggingface_hub_version": "0.35.1",
        }
        items_ok = compare_node_to_baseline(certified_obs, manifest, node="head")
        summary_ok = summarize_drift(items_ok)
        self.assertGreaterEqual(summary_ok["counts"][DRIFT_MATCH], 15)
        self.assertEqual(summary_ok["counts"][DRIFT_WARN], 0)
        self.assertEqual(summary_ok["counts"][DRIFT_INFO], 0)
        self.assertEqual(summary_ok["drifted_fields"], [])

        # 2. Newer/optional deviations -> non-blocking INFO
        newer_obs = dict(certified_obs)
        newer_obs.update(
            {
                "dgx_os_version": "7.7.0",
                "kernel": "7.1.0-1000-nvidia",
                "driver_version": "585.10.00",
                "cuda_version": "13.1",
                "gpu_clock_current_mhz": 2950,
                "gpu_clock_max_mhz": 3003,
                "gpu_pstate": "P0",
                "runtime_flavor": "docker",
                "runtime_version": "Docker version 29.6.2",
                "roce_active_rails": 1,
                "roce_iface_mtu": 4096,
                "rdma_gid_index": 2,
                "python_version": "3.13.1",
            }
        )
        items_info = _drift_by_field(compare_node_to_baseline(newer_obs, manifest, node="worker"))
        self.assertEqual(items_info["os.dgx_os"].status, DRIFT_INFO)
        self.assertEqual(items_info["os.kernel"].status, DRIFT_INFO)
        self.assertEqual(items_info["gpu.driver"].status, DRIFT_INFO)
        self.assertEqual(items_info["gpu.cuda"].status, DRIFT_INFO)
        self.assertEqual(items_info["gpu.clock_cap"].status, DRIFT_INFO)
        self.assertIn("nvidia-smi -lgc 0,2200", items_info["gpu.clock_cap"].remediation)
        self.assertEqual(items_info["runtime.engine"].status, DRIFT_INFO)
        self.assertEqual(items_info["network.roce_rails"].status, DRIFT_INFO)
        self.assertEqual(items_info["network.mtu"].status, DRIFT_INFO)
        self.assertEqual(items_info["python.version"].status, DRIFT_INFO)

        # 2b. Live GB10 behavior: clocks.max.sm stays 3003 MHz while -lgc 0,2200 locks active P0 SM clock to ~2190 MHz -> MATCH
        gb10_locked = dict(certified_obs)
        gb10_locked.update({"gpu_clock_current_mhz": 2190, "gpu_clock_max_mhz": 3003, "gpu_pstate": "P0"})
        gb10_items = _drift_by_field(compare_node_to_baseline(gb10_locked, manifest, node="head"))
        self.assertEqual(gb10_items["gpu.clock_cap"].status, DRIFT_MATCH)

        # 3. Regressions / compatibility traps -> WARN with actionable remediation
        warn_obs = {
            "os_pretty": "Ubuntu 22.04.4 LTS",
            "dgx_os_version": "7.4.0",
            "kernel": "6.14.0-1010-nvidia",
            "driver_version": "580.95.01",
            "cuda_version": "12.8",
            "systemd_default_target": "graphical.target",
            "active_display_managers": ["gdm3"],
            "runtime_flavor": "podman",
            "runtime_version": "podman version 4.9.3",
            "cdi_version": "0.7.0",
            "memlock_hard_kib": "8192",
            "roce_active_rails": 0,
            "roce_iface_mtu": 1500,
            "python_version": "3.9.18",
            "huggingface_hub_version": "0.25.0",
        }
        items_warn = compare_node_to_baseline(warn_obs, manifest, node="head")
        by_f = _drift_by_field(items_warn)
        for field_name in (
            "os.dgx_os",
            "os.distro",
            "os.kernel",
            "gpu.driver",
            "gpu.cuda",
            "host.headless",
            "runtime.cdi_compat",
            "runtime.memlock",
            "network.roce_rails",
            "network.mtu",
            "python.version",
            "python.huggingface_hub",
        ):
            self.assertEqual(by_f[field_name].status, DRIFT_WARN, f"Expected WARN for {field_name}")
            self.assertTrue(by_f[field_name].remediation, f"Expected remediation for {field_name}")
        self.assertIn("multi-user.target", by_f["host.headless"].remediation)
        self.assertIn("0.6.0", by_f["runtime.cdi_compat"].remediation)
        summary_warn = summarize_drift(items_warn)
        self.assertGreaterEqual(summary_warn["counts"][DRIFT_WARN], 12)
        self.assertIn("head:runtime.cdi_compat", summary_warn["drifted_fields"])


class DeploymentPlanTests(unittest.TestCase):
    def test_build_and_format_deployment_plan_defaults_and_overrides(self) -> None:
        cfg = ClusterConfig(
            ssh_user="ops",
            master_addr="198.51.100.10",
            worker_addr="198.51.100.11",
            nvme_spill_gib=512,
            spill_min_free_gib=100,
            env_overrides={"TF_DS_DENSE_V3": "0", "TF_DS_R66_HEDGE": "0"},
        )
        plan = build_deployment_plan(cfg, repo_root=ROOT)
        self.assertEqual(plan["schema_version"], PLAN_SCHEMA_VERSION)
        self.assertEqual(plan["release_id"], "v1214-spark-rc2.9")
        self.assertEqual(plan["engine"]["audited_fatbins_total"], 12)
        self.assertEqual(plan["engine"]["containerfile_env_mapped_fatbins"], 11)
        self.assertEqual(plan["weights"]["total_pack_files"], 338)
        self.assertEqual(plan["weights"]["hashed_payload_files"], 336)
        self.assertTrue(plan["cluster"]["api_auth_required"])
        self.assertEqual(plan["environment"]["explicit_env_overrides"]["TF_DS_DENSE_V3"], "0")
        self.assertEqual(plan["environment"]["config_overrides"]["TF_DS_DENSE_V3"]["effective"], "0")
        self.assertEqual(plan["environment"]["config_overrides"]["TF_DS_R66_HEDGE"]["effective"], "0")
        self.assertEqual(plan["resource_budgets"]["nvme_gib"]["spill_min_free_gib"], 100)
        self.assertEqual(plan["resource_budgets"]["nvme_gib"]["effective_spill_min_free_gib"], 100)
        self.assertIn("podman save", plan["commands"]["push_worker_image"])
        self.assertIn("podman load", plan["commands"]["push_worker_image"])
        self.assertIn("--spill-min-free-gib 100", plan["commands"]["start_head"])
        self.assertTrue(any(t["key"] == "spill_min_free_gib" and t["current_value"] == 100 for t in plan["parameter_tradeoffs"]))

        human = format_deployment_plan(plan)
        self.assertIn("spark-setup plan (release=v1214-spark-rc2.9", human)
        self.assertIn("12 audited sm_121 (11 Containerfile env-mapped)", human)
        self.assertIn("Stream Image to Worker", human)
        self.assertIn("TF_DS_DENSE_V3", human)
        self.assertIn("Certified Reference Environment", human)

        # --local-only omits Worker transfer pipeline; NVME_SPILL_GIB=0 lists all 16 cleared spill keys
        cfg_nospill = ClusterConfig(nvme_spill_gib=0)
        plan_local = build_deployment_plan(cfg_nospill, repo_root=ROOT, local_only=True)
        self.assertIsNone(plan_local["commands"]["push_worker_image"])
        self.assertEqual(plan_local["environment"]["spill_disabled_cleared_keys"], list(SPILL_DISABLE_CLEAR_KEYS))
        self.assertFalse(any(":/spill:" in m for m in plan_local["mounts"]["head"]))
        self.assertFalse(any(":/spill:" in m for m in plan_local["mounts"]["worker"]))

    def test_cli_plan_subcommand_human_json_and_validation_errors(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cfg_path = Path(td) / "config.env"
            ClusterConfig(nvme_spill_gib=128, spill_min_free_gib=100).save_env(cfg_path)

            out_json = io.StringIO()
            with contextlib.redirect_stdout(out_json), contextlib.redirect_stderr(io.StringIO()):
                rc_j = cli_main(["plan", "--config", str(cfg_path), "--json"], repo_root=ROOT)
            self.assertEqual(rc_j, EXIT_OK)
            parsed = json.loads(out_json.getvalue())
            self.assertEqual(parsed["release_id"], "v1214-spark-rc2.9")
            self.assertEqual(parsed["resource_budgets"]["nvme_gib"]["spill_min_free_gib"], 100)

            out_txt = io.StringIO()
            with contextlib.redirect_stdout(out_txt), contextlib.redirect_stderr(io.StringIO()):
                rc_t = cli_main(["plan", "--config", str(cfg_path), "--local-only"], repo_root=ROOT)
            self.assertEqual(rc_t, EXIT_OK)
            self.assertNotIn("Stream Image to Worker", out_txt.getvalue())

            # Invalid config (missing ENV_PROFILE) must fail fast with EXIT_USAGE
            bad_cfg = Path(td) / "bad.env"
            ClusterConfig(env_profile="/nonexistent/profile.env").save_env(bad_cfg)
            err_buf = io.StringIO()
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err_buf):
                rc_bad = cli_main(["plan", "--config", str(bad_cfg)], repo_root=ROOT)
            self.assertEqual(rc_bad, EXIT_USAGE)
            self.assertIn("ENV_PROFILE", err_buf.getvalue())


if __name__ == "__main__":
    unittest.main()
