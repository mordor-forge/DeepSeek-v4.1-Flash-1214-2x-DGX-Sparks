"""Comprehensive unit and mocked-environment tests for spark_setup.doctor (stdlib-only)."""
from __future__ import annotations

import json
import socket
import subprocess
import sys
import tempfile
import unittest
from collections.abc import Mapping, Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from spark_setup.config import ClusterConfig
from spark_setup.defaults import EXIT_FAIL, EXIT_OK, EXIT_WARN_STRICT
from spark_setup.doctor import (
    STATUS_FAIL,
    STATUS_INFO,
    STATUS_PASS,
    STATUS_SKIP,
    STATUS_WARN,
    HcaInfo,
    NodeSnapshot,
    PortProbeResult,
    SshProbeResult,
    StorageProbe,
    evaluate_doctor,
    format_doctor_report,
    parse_cdi_spec_text,
    parse_node_snapshot,
    run_doctor,
)
from spark_setup.ssh import CommandResult


def _healthy_snapshot(node: str = "head", *, runtime_flavor: str = "podman", ip: str = "198.51.100.10") -> NodeSnapshot:
    return NodeSnapshot(
        node=node,
        arch="aarch64",
        kernel="7.0.0-1025-nvidia",
        dgx_release={"DGX_OTA_VERSION": "7.6.0"},
        os_release={"PRETTY_NAME": "Ubuntu 24.04.5 LTS"},
        gpu_name="NVIDIA GB10",
        driver_version="580.178.04",
        compute_cap="12.1",
        cuda_version="13.0",
        gpu_clock_current_mhz=2200,
        gpu_clock_max_mhz=2200,
        gpu_pstate="P0",
        systemd_default_target="multi-user.target",
        active_display_managers=[],
        mem_total_gib=121.0,
        mem_avail_gib=114.2,
        drm_modeset="Y",
        drm_fbdev="N",
        drm_connectors={"card0-DP-1": "disconnected"},
        drm_card_readable=True,
        runtime_flavor=runtime_flavor,
        runtime_version="podman version 5.2.0" if runtime_flavor == "podman" else "Docker version 27.3.1",
        runtime_info_ok=True,
        runtime_info_text="Runtimes: nvidia runc\nrootless: true",
        nvidia_ctk_version="NVIDIA Container Toolkit CLI version 1.18.0",
        cdi_specs=[
            {
                "path": "/etc/cdi/nvidia.yaml",
                "cdi_version": "0.6.0",
                "kind": "nvidia.com/gpu",
                "devices": ["all", "0"],
            }
        ],
        memlock_hard_kib="unlimited",
        infiniband_dev_accessible=True,
        discovered_hcas=["rocep1s0f1", "roceP2p1s0f1"],
        hcas={
            "rocep1s0f1": HcaInfo(
                name="rocep1s0f1",
                state="4: ACTIVE",
                link_layer="Ethernet",
                rate="200 Gb/sec (4X NDR)",
                gid_value="0000:0000:0000:0000:0000:ffff:c633:640a",
                gid_type="RoCE v2",
            ),
            "roceP2p1s0f1": HcaInfo(
                name="roceP2p1s0f1",
                state="4: ACTIVE",
                link_layer="Ethernet",
                rate="200 Gb/sec (4X NDR)",
                gid_value="0000:0000:0000:0000:0000:ffff:c633:650a",
                gid_type="RoCE v2",
            ),
        },
        roce_iface_operstate="up",
        roce_iface_ipv4s=[ip],
        roce_iface_mtu=4200,
        storage=StorageProbe(target_path="/srv/models", avail_gib=620.0, staged_gib=0.0),
    )


def _check_map(report) -> dict[tuple[str, str], object]:
    return {(c.node, c.id): c for c in report.checks}


class FakeDoctorRunner:
    """Mocked CommandRunner simulating head local probe, ping, SSH sentinel, and worker probe."""

    def __init__(self, *, head_out: str, worker_out: str, worker_shell: str = "/usr/bin/zsh", ping_ok: bool = True) -> None:
        self.head_out = head_out
        self.worker_out = worker_out
        self.worker_shell = worker_shell
        self.ping_ok = ping_ok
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
        if list(argv) == ["/bin/sh"]:
            return CommandResult(0, self.head_out, "", tuple(argv))
        if argv and argv[0] == "ping":
            if self.ping_ok:
                return CommandResult(0, "64 bytes from 198.51.100.11: icmp_seq=1 ttl=64 time=0.14 ms\n", "", tuple(argv))
            return CommandResult(1, "", "Destination Host Unreachable", tuple(argv))
        if argv and argv[0] == "ssh":
            assert argv[-1] == "/bin/sh", f"Expected bare /bin/sh remote target, got {argv}"
            if stdin_text and "SENTINEL=" in stdin_text:
                return CommandResult(
                    0,
                    f"SHELL={self.worker_shell}\nSENTINEL=a'b \"c\" $HOME x=1;echo_ok|pipe\n",
                    "",
                    tuple(argv),
                )
            return CommandResult(0, self.worker_out, "", tuple(argv))
        return CommandResult(1, "", f"Unexpected argv: {argv}", tuple(argv))


SAMPLE_COLLECTOR_OUTPUT = """===ARCH===
aarch64
===KERNEL===
7.0.0-1025-nvidia
===DGX_RELEASE===
DGX_NAME="DGX Spark"
DGX_OTA_VERSION="7.6.0"
===OS_RELEASE===
PRETTY_NAME="Ubuntu 24.04.5 LTS"
===NVIDIA_SMI_QUERY===
NVIDIA GB10, 580.178.04, 12.1, 2200, 2200, P0
===NVIDIA_SMI_CUDA===
CUDA Version: 13.0
===SYSTEMD_TARGET===
multi-user.target
===DISPLAY_MANAGERS===
===MEMINFO===
MemTotal:       126877696 kB
MemAvailable:   119537664 kB
===DRM_MODESET===
Y
===DRM_FBDEV===
N
===DRM_CONNECTORS===
card0-DP-1=disconnected
===DRM_CARD_READABLE===
yes
===RUNTIME_VERSION===
podman version 5.2.1
===RUNTIME_INFO===
OK
rootless: true
===NVIDIA_CTK===
NVIDIA Container Toolkit CLI version 1.18.0
===CDI_SPECS===
---CDI_FILE:/etc/cdi/nvidia.yaml---
cdiVersion: 0.6.0
kind: nvidia.com/gpu
  - name: all
  - name: "0"
===MEMLOCK_HARD===
unlimited
===INFINIBAND_DEV===
yes
===DISCOVERED_HCAS===
rocep1s0f1
roceP2p1s0f1
===HCA_DETAILS===
rocep1s0f1|4: ACTIVE|Ethernet|200 Gb/sec (4X NDR)|0000:0000:0000:0000:0000:ffff:c633:640a|RoCE v2
roceP2p1s0f1|4: ACTIVE|Ethernet|200 Gb/sec (4X NDR)|0000:0000:0000:0000:0000:ffff:c633:650a|RoCE v2
===ROCE_IFACE===
OPERSTATE=up
MTU=4200
IPV4=198.51.100.10/24
===STORAGE===
TARGET=/srv/models
AVAIL_KB=629145600
STAGED_KB=0
"""


class SparkDoctorTests(unittest.TestCase):
    def test_all_green_cluster_podman(self) -> None:
        cfg = ClusterConfig()
        head = _healthy_snapshot("head", runtime_flavor="podman", ip="198.51.100.10")
        worker = _healthy_snapshot("worker", runtime_flavor="podman", ip="198.51.100.11")
        report = evaluate_doctor(
            cfg,
            head,
            worker=worker,
            ssh_probe=SshProbeResult(ok=True, worker=cfg.worker, login_shell="/usr/bin/fish", sentinel_matched=True),
            peer_ping=(True, "0.12 ms"),
            port_probe=PortProbeResult(host="127.0.0.1", port=8888, available=True),
        )
        self.assertEqual(report.overall_status, STATUS_PASS)
        self.assertEqual(report.exit_code, EXIT_OK)
        self.assertEqual(report.counts[STATUS_FAIL], 0)
        self.assertEqual(report.counts[STATUS_WARN], 0)
        parsed = json.loads(report.to_json())
        self.assertEqual(parsed["schema_version"], "1.0")
        self.assertEqual(parsed["runtime"], "podman")
        text = format_doctor_report(report)
        self.assertIn("spark-setup doctor (runtime=podman, status=PASS)", text)

    def test_os_kernel_driver_cuda_failures_and_warnings(self) -> None:
        cfg = ClusterConfig()
        head = _healthy_snapshot("head")
        head.dgx_release = {"DGX_OTA_VERSION": "7.1.0"}
        head.kernel = "6.8.0-generic"
        head.driver_version = "550.90.07"
        head.cuda_version = "12.4"
        head.compute_cap = "8.9"
        report = evaluate_doctor(cfg, head, skip_worker=True)
        cm = _check_map(report)
        self.assertEqual(cm[("head", "host.dgx_os")].status, STATUS_FAIL)
        self.assertEqual(cm[("head", "host.driver_cuda")].status, STATUS_FAIL)
        self.assertEqual(report.exit_code, EXIT_FAIL)

        # Intermediate DGX OS 7.4.0 yields WARN (strict exits 3, default exits 0)
        head2 = _healthy_snapshot("head")
        head2.dgx_release = {"DGX_OTA_VERSION": "7.4.0"}
        rep_norm = evaluate_doctor(cfg, head2, skip_worker=True, strict=False)
        rep_strict = evaluate_doctor(cfg, head2, skip_worker=True, strict=True)
        self.assertEqual(_check_map(rep_norm)[("head", "host.dgx_os")].status, STATUS_WARN)
        self.assertEqual(rep_norm.exit_code, EXIT_OK)
        self.assertEqual(rep_strict.exit_code, EXIT_WARN_STRICT)

    def test_headless_memory_and_spark_attic(self) -> None:
        cfg = ClusterConfig()
        head = _healthy_snapshot("head")
        head.active_display_managers = ["gdm3"]
        head.systemd_default_target = "graphical.target"
        head.mem_avail_gib = 82.0  # Active workload / tight headroom
        head.drm_fbdev = "Y"
        head.drm_connectors = {"card0-DP-1": "connected"}
        rep_default = evaluate_doctor(cfg, head, skip_worker=True, require_carveout=False)
        cm = _check_map(rep_default)
        self.assertEqual(cm[("head", "host.headless")].status, STATUS_FAIL)
        self.assertEqual(cm[("head", "host.memory")].status, STATUS_WARN)
        self.assertEqual(cm[("head", "host.spark_attic")].status, STATUS_INFO)

        # When carveout is explicitly required, missing spark-attic becomes FAIL
        rep_carve = evaluate_doctor(cfg, head, skip_worker=True, require_carveout=True)
        self.assertEqual(_check_map(rep_carve)[("head", "host.spark_attic")].status, STATUS_FAIL)

        # Critically low memory (< 10 GiB) is FAIL
        head_oom = _healthy_snapshot("head")
        head_oom.mem_avail_gib = 4.5
        rep_oom = evaluate_doctor(cfg, head_oom, skip_worker=True)
        self.assertEqual(_check_map(rep_oom)[("head", "host.memory")].status, STATUS_FAIL)

    def test_podman_49_cdi_070_mismatch_and_tailscale_memlock_trap(self) -> None:
        cfg = ClusterConfig()
        head = _healthy_snapshot("head", runtime_flavor="podman")
        head.runtime_version = "podman version 4.9.3"
        head.cdi_specs = [
            {
                "path": "/etc/cdi/nvidia.yaml",
                "cdi_version": "0.7.0",
                "kind": "nvidia.com/gpu",
                "devices": ["all"],
            }
        ]
        head.memlock_hard_kib = "8192"  # Tailscale SSH 8 MiB trap!
        report = evaluate_doctor(cfg, head, skip_worker=True)
        cm = _check_map(report)
        self.assertEqual(cm[("head", "runtime.gpu_cdi")].status, STATUS_FAIL)
        self.assertIn("0.7.0", cm[("head", "runtime.gpu_cdi")].summary)
        self.assertEqual(cm[("head", "runtime.memlock")].status, STATUS_FAIL)
        self.assertIn("Tailscale SSH", cm[("head", "runtime.memlock")].remediation)

    def test_docker_optional_runtime_checks(self) -> None:
        cfg = ClusterConfig(container_runtime="docker")
        head = _healthy_snapshot("head", runtime_flavor="docker")
        rep_ok = evaluate_doctor(cfg, head, skip_worker=True)
        cm = _check_map(rep_ok)
        self.assertEqual(cm[("head", "runtime.engine")].status, STATUS_PASS)
        self.assertEqual(cm[("head", "runtime.gpu_cdi")].status, STATUS_PASS)

        head.runtime_info_text = "Runtimes: runc"
        head.nvidia_ctk_version = ""
        rep_fail = evaluate_doctor(cfg, head, skip_worker=True)
        self.assertEqual(_check_map(rep_fail)[("head", "runtime.gpu_cdi")].status, STATUS_FAIL)

    def test_roce_degraded_hotplug_gid3_and_mtu(self) -> None:
        cfg = ClusterConfig()
        head = _healthy_snapshot("head")
        head.hcas["rocep1s0f1"].rate = "13 Gb/sec (1X)"
        head.hcas["roceP2p1s0f1"].gid_value = "0000:0000:0000:0000:0000:0000:0000:0000"
        head.roce_iface_mtu = 1500
        report = evaluate_doctor(cfg, head, skip_worker=True)
        cm = _check_map(report)
        self.assertEqual(cm[("head", "network.roce_hcas")].status, STATUS_FAIL)
        self.assertIn("Hot-plugging", cm[("head", "network.roce_hcas")].remediation)
        self.assertEqual(cm[("head", "network.roce_gid3")].status, STATUS_FAIL)
        self.assertEqual(cm[("head", "network.roce_iface")].status, STATUS_WARN)

    def test_clocks_version_parity_port_and_storage_crediting_staged(self) -> None:
        cfg = ClusterConfig(nvme_spill_gib=128)
        head = _healthy_snapshot("head", ip="198.51.100.10")
        worker = _healthy_snapshot("worker", ip="198.51.100.11")

        # Clock mismatch + kernel skew
        worker.gpu_clock_current_mhz = 1800
        worker.gpu_clock_max_mhz = 1800
        worker.kernel = "7.0.0-1024-nvidia"

        # Already-staged weights/Engram credited: 180 free + 275 staged = 455 >= 422 GiB -> PASS!
        head.storage = StorageProbe("/srv/models", avail_gib=180.0, staged_gib=275.0)
        # Worker only 150 free + 50 staged = 200 < 422 GiB -> FAIL!
        worker.storage = StorageProbe("/srv/models", avail_gib=150.0, staged_gib=50.0)

        # Port 8888 already serving healthy /health -> WARN (do not disturb)
        port_live = PortProbeResult(host="127.0.0.1", port=8888, available=False, health_ok=True, detail="HTTP 200")
        report = evaluate_doctor(
            cfg,
            head,
            worker=worker,
            ssh_probe=SshProbeResult(ok=True, worker=cfg.worker, login_shell="/usr/bin/zsh", sentinel_matched=True),
            peer_ping=(True, "0.15 ms"),
            port_probe=port_live,
        )
        cm = _check_map(report)
        self.assertEqual(cm[("head", "storage.nvme_head")].status, STATUS_PASS)
        self.assertEqual(cm[("worker", "storage.nvme_worker")].status, STATUS_FAIL)
        self.assertEqual(cm[("cluster", "cluster.gpu_clocks")].status, STATUS_WARN)
        self.assertIn("nvidia-smi -lgc", cm[("cluster", "cluster.gpu_clocks")].remediation)
        self.assertEqual(cm[("cluster", "cluster.version_parity")].status, STATUS_WARN)
        self.assertEqual(cm[("head", "network.port_available")].status, STATUS_WARN)

        # Port conflict (non-health process) -> FAIL
        port_bad = PortProbeResult(host="127.0.0.1", port=8888, available=False, health_ok=False, detail="busy")
        rep2 = evaluate_doctor(cfg, head, skip_worker=True, port_probe=port_bad)
        self.assertEqual(_check_map(rep2)[("head", "network.port_available")].status, STATUS_FAIL)

    def test_parse_cdi_spec_yaml_and_json(self) -> None:
        y = parse_cdi_spec_text("/etc/cdi/nvidia.yaml", "cdiVersion: 0.6.0\nkind: nvidia.com/gpu\ndevices:\n  - name: all\n")
        self.assertEqual(y["cdi_version"], "0.6.0")
        self.assertEqual(y["kind"], "nvidia.com/gpu")
        self.assertIn("all", y["devices"])

        j = parse_cdi_spec_text("/etc/cdi/nvidia.json", json.dumps({"cdiVersion": "0.7.0", "kind": "nvidia.com/gpu", "devices": [{"name": "all"}]}))
        self.assertEqual(j["cdi_version"], "0.7.0")
        self.assertEqual(j["devices"], ["all"])

    def test_parse_collector_and_end_to_end_run_doctor(self) -> None:
        head_snap = parse_node_snapshot(SAMPLE_COLLECTOR_OUTPUT, node="head", runtime_flavor="podman")
        self.assertEqual(head_snap.dgx_release["DGX_OTA_VERSION"], "7.6.0")
        self.assertEqual(head_snap.gpu_clock_current_mhz, 2200)
        self.assertEqual(head_snap.roce_iface_ipv4s, ["198.51.100.10"])
        self.assertEqual(head_snap.storage.avail_gib, 600.0)

        worker_out = SAMPLE_COLLECTOR_OUTPUT.replace("198.51.100.10/24", "198.51.100.11/24")
        runner = FakeDoctorRunner(head_out=SAMPLE_COLLECTOR_OUTPUT, worker_out=worker_out, worker_shell="/usr/bin/fish")
        cfg = ClusterConfig()
        report = run_doctor(
            cfg,
            runner=runner,
            port_probe_fn=lambda h, p: PortProbeResult(host=h, port=p, available=True),
        )
        self.assertEqual(report.overall_status, STATUS_PASS)
        self.assertEqual(report.exit_code, EXIT_OK)
        cm = _check_map(report)
        self.assertEqual(cm[("cluster", "ssh.worker_shell_agnostic")].status, STATUS_PASS)
        self.assertIn("/usr/bin/fish", cm[("cluster", "ssh.worker_shell_agnostic")].summary)
        self.assertEqual(cm[("worker", "host.dgx_os")].status, STATUS_PASS)

    def test_skip_worker_marks_ssh_skip(self) -> None:
        cfg = ClusterConfig()
        report = evaluate_doctor(cfg, _healthy_snapshot("head"), skip_worker=True)
        self.assertEqual(_check_map(report)[("cluster", "ssh.worker_shell_agnostic")].status, STATUS_SKIP)

    def test_collector_script_writes_zero_tmp_files(self) -> None:
        from spark_setup.doctor import build_node_collector_script
        from spark_setup.runtime import resolve_runtime

        script = build_node_collector_script(ClusterConfig(), resolve_runtime("podman"), is_worker=False)
        self.assertNotIn("/tmp/", script)

    def test_doctor_certified_baseline_drift_json_and_human_output(self) -> None:
        cfg = ClusterConfig()
        head = _healthy_snapshot("head", runtime_flavor="podman", ip="198.51.100.10")
        head.runtime_version = "podman version 4.9.3"
        head.python_version = "3.12.3"
        head.huggingface_hub_version = "0.35.0"
        head.python_tooling_probed = True
        head.engine_image_present = True
        head.engine_image_name = cfg.image

        worker = _healthy_snapshot("worker", runtime_flavor="podman", ip="198.51.100.11")
        worker.runtime_version = "podman version 4.9.3"
        worker.python_version = "3.12.3"
        worker.huggingface_hub_version = "0.35.0"
        worker.python_tooling_probed = True
        worker.engine_image_present = True
        worker.engine_image_name = cfg.image

        rep_exact = evaluate_doctor(
            cfg,
            head,
            worker=worker,
            ssh_probe=SshProbeResult(ok=True, worker=cfg.worker, login_shell="/usr/bin/fish", sentinel_matched=True),
            peer_ping=(True, "0.12 ms"),
            port_probe=PortProbeResult(host="127.0.0.1", port=8888, available=True),
            repo_root=ROOT,
        )
        self.assertEqual(rep_exact.overall_status, STATUS_PASS)
        self.assertEqual(_check_map(rep_exact)[("cluster", "cluster.certified_baseline")].status, STATUS_PASS)
        self.assertEqual(_check_map(rep_exact)[("head", "runtime.engine_image")].status, STATUS_PASS)
        self.assertEqual(_check_map(rep_exact)[("worker", "runtime.engine_image")].status, STATUS_PASS)
        self.assertEqual(_check_map(rep_exact)[("cluster", "config.env_profile")].status, STATUS_PASS)
        parsed = json.loads(rep_exact.to_json())
        self.assertEqual(parsed["certified_baseline"]["release_id"], "v1214-spark-rc2.9")
        self.assertEqual(parsed["drift"]["drifted_fields"], [])

        # Introduce non-blocking drift (unlocked 3003 MHz P0 clocks -> INFO; Worker missing image -> WARN with --push-only; old huggingface_hub -> WARN)
        head.gpu_clock_current_mhz = 3003
        head.gpu_clock_max_mhz = 3003
        worker.gpu_clock_current_mhz = 3003
        worker.gpu_clock_max_mhz = 3003
        worker.engine_image_present = False
        head.huggingface_hub_version = "0.24.0"
        rep_drift = evaluate_doctor(
            cfg,
            head,
            worker=worker,
            ssh_probe=SshProbeResult(ok=True, worker=cfg.worker, login_shell="/usr/bin/zsh", sentinel_matched=True),
            peer_ping=(True, "0.12 ms"),
            port_probe=PortProbeResult(host="127.0.0.1", port=8888, available=True),
            repo_root=ROOT,
        )
        cm = _check_map(rep_drift)
        self.assertEqual(cm[("worker", "runtime.engine_image")].status, STATUS_WARN)
        self.assertIn("--push-only", cm[("worker", "runtime.engine_image")].remediation)
        self.assertEqual(cm[("head", "host.python_tooling")].status, STATUS_WARN)
        self.assertEqual(cm[("cluster", "cluster.certified_baseline")].status, STATUS_WARN)
        self.assertEqual(rep_drift.exit_code, EXIT_OK)
        text = format_doctor_report(rep_drift)
        self.assertIn("Certified Baseline Drift", text)
        self.assertIn("gpu.clock_cap", text)
        self.assertIn("python.huggingface_hub", text)

        # Missing ENV_PROFILE and Python < 3.10 are hard FAIL blockers
        cfg_bad_prof = ClusterConfig(env_profile="engine/missing-profile.example")
        head.python_version = "3.9.18"
        rep_fail = evaluate_doctor(cfg_bad_prof, head, skip_worker=True, repo_root=ROOT)
        cm_fail = _check_map(rep_fail)
        self.assertEqual(cm_fail[("cluster", "config.env_profile")].status, STATUS_FAIL)
        self.assertEqual(cm_fail[("head", "host.python_tooling")].status, STATUS_FAIL)
        self.assertEqual(rep_fail.exit_code, EXIT_FAIL)

    def test_independent_per_node_runtime_probing_detects_head_worker_skew(self) -> None:
        # P1-02: under CONTAINER_RUNTIME=auto, worker collector probes worker runtime independently
        head_out = (
            SAMPLE_COLLECTOR_OUTPUT
            + "===RUNTIME_FLAVOR===\npodman\n===RUNTIME_EXECUTABLE===\npodman\n"
            + "===ENGINE_IMAGE===\nIMAGE=localhost/tensorfold-dsv41:v1214-spark-rc2.9\nPRESENT=yes\n"
            + "===PYTHON_TOOLING===\nPYTHON=Python 3.12.3\nHUGGINGFACE_HUB=0.35.0\n"
        )
        worker_out = (
            SAMPLE_COLLECTOR_OUTPUT.replace("198.51.100.10/24", "198.51.100.11/24")
            .replace("podman version 5.2.1", "Docker version 29.6.2")
            .replace("rootless: true", "Runtimes: nvidia runc")
            + "===RUNTIME_FLAVOR===\ndocker\n===RUNTIME_EXECUTABLE===\ndocker\n"
            + "===ENGINE_IMAGE===\nIMAGE=localhost/tensorfold-dsv41:v1214-spark-rc2.9\nPRESENT=no\n"
            + "===PYTHON_TOOLING===\nPYTHON=Python 3.12.3\nHUGGINGFACE_HUB=\n"
        )
        runner = FakeDoctorRunner(head_out=head_out, worker_out=worker_out, worker_shell="/usr/bin/fish")
        cfg = ClusterConfig(container_runtime="auto")
        report = run_doctor(
            cfg,
            runner=runner,
            port_probe_fn=lambda h, p: PortProbeResult(host=h, port=p, available=True),
            repo_root=ROOT,
        )
        cm = _check_map(report)
        self.assertEqual(cm[("cluster", "cluster.version_parity")].status, STATUS_WARN)
        self.assertIn("runtime head=podman vs worker=docker", cm[("cluster", "cluster.version_parity")].summary)
        self.assertEqual(cm[("worker", "runtime.engine_image")].status, STATUS_WARN)
        self.assertIn("--push-only", cm[("worker", "runtime.engine_image")].remediation)
        # Worker collector script under auto must probe worker's own podman/docker, not hardcode head's flavor
        worker_scripts = [stdin for argv, stdin in runner.calls if argv and argv[0] == "ssh" and stdin and "===STORAGE===" in stdin]
        self.assertEqual(len(worker_scripts), 1)
        self.assertIn("command -v podman", worker_scripts[0])
        self.assertIn("command -v docker", worker_scripts[0])

    def test_collector_storage_uses_du_skl_for_symlinks_tables_dir_and_dedup(self) -> None:
        # P1-02: real /bin/sh execution of collector storage section against symlinked dirs + tfq3_tables_dir
        from spark_setup.doctor import build_node_collector_script
        from spark_setup.runtime import resolve_runtime

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pack = root / "pack"
            for sub in ("tfpw", "tables", "kit", "dense-overlay", "rank-cache"):
                (pack / sub).mkdir(parents=True)
            # Put 2 MiB across tfpw + tables (each 1 MiB)
            (pack / "tfpw" / "shard.fp8.tffpw").write_bytes(b"\x00" * (1024 * 1024))
            (pack / "tables" / "pw_fp8_tables.bin").write_bytes(b"\x00" * (1024 * 1024))

            cfg = ClusterConfig(nvme_spill_gib=0)
            cfg.apply_model_root(str(root / "models"))
            (root / "models").mkdir()
            (root / "models" / "dsv41-1214-tfpw").symlink_to(pack / "tfpw")
            (root / "models" / "dsv41-1214-tables").symlink_to(pack / "tables")
            (root / "models" / "dsv41-1214-kit").symlink_to(pack / "kit")
            (root / "models" / "dsv41-1214-dense-overlay").symlink_to(pack / "dense-overlay")
            # Intentionally point rank-cache symlink to same physical dir as tfpw to test physical-path dedup
            (root / "models" / "dsv41-1214-rank-cache").symlink_to(pack / "tfpw")

            script = build_node_collector_script(cfg, resolve_runtime("podman"), is_worker=False)
            self.assertIn("du -skL", script)
            self.assertIn(cfg.tfq3_tables_dir, script)
            storage_snippet = "set -u\n" + script.split('echo "===STORAGE==="', 1)[1].split('echo "===PYTHON_TOOLING==="', 1)[0]
            proc = subprocess.run(["/bin/sh"], input=storage_snippet, capture_output=True, text=True, check=False)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            kv = dict(ln.split("=", 1) for ln in proc.stdout.splitlines() if "=" in ln)
            staged_kb = int(kv["STAGED_KB"])
            # Must credit symlinked tfpw + tables (~2048 KiB) and NOT double-count duplicate symlink (~3072 KiB)
            self.assertGreaterEqual(staged_kb, 2000)
            self.assertLess(staged_kb, 2800)

    def test_probe_local_port_ipv6_and_wildcard_hosts(self) -> None:
        from spark_setup.doctor import probe_local_port

        # Bind an ephemeral IPv4 socket on 127.0.0.1 and confirm wildcard 0.0.0.0 detects it busy
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as srv:
            srv.bind(("127.0.0.1", 0))
            srv.listen(8)
            busy_port = srv.getsockname()[1]
            res_wild = probe_local_port("0.0.0.0", busy_port)
            self.assertFalse(res_wild.available)
            self.assertFalse(res_wild.health_ok)

        # If IPv6 loopback is supported on this host, verify :: and [::1] probing works without AF_INET errors
        try:
            with socket.socket(socket.AF_INET6, socket.SOCK_STREAM) as srv6:
                srv6.bind(("::1", 0))
                srv6.listen(8)
                port6 = srv6.getsockname()[1]
                res6 = probe_local_port("[::1]", port6)
                self.assertFalse(res6.available)
                res_wild6 = probe_local_port("::", port6)
                self.assertFalse(res_wild6.available)
        except OSError:
            pass

    def test_indented_yaml_and_large_json_cdi_specs_and_gb10_p0_clock_cap(self) -> None:
        # Regression test for real live DGX Spark CDI YAML/JSON layouts and GB10 2190/3003 MHz P0 clock cap
        from spark_setup.doctor import build_node_collector_script
        from spark_setup.runtime import resolve_runtime

        with tempfile.TemporaryDirectory() as td:
            cdi_dir = Path(td)
            yaml_spec = cdi_dir / "nvidia.yaml"
            yaml_spec.write_text(
                "---\n"
                "cdiVersion: 0.7.0\n"
                "kind: nvidia.com/gpu\n"
                "devices:\n"
                '    - name: "0"\n'
                "    - name: GPU-deadbeef\n"
                "    - name: all\n",
                encoding="utf-8",
            )
            # 30 KB+ JSON CDI spec where devices appear well past line 40
            json_spec = cdi_dir / "compat.json"
            big_env = [f"PAD_{i}=value_{i}" for i in range(600)]
            json_spec.write_text(
                json.dumps(
                    {
                        "cdiVersion": "0.6.0",
                        "kind": "example.com/compat-gpu",
                        "containerEdits": {"env": big_env},
                        "devices": [{"name": "0"}, {"name": "all"}],
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )

            script = build_node_collector_script(ClusterConfig(), resolve_runtime("podman"), is_worker=False)
            cdi_block = script.split('echo "===CDI_SPECS==="', 1)[1].split('echo "===MEMLOCK_HARD==="', 1)[0]
            # Point the loop at our temp CDI directory and execute under real /bin/sh
            patched = "set -u\necho '===CDI_SPECS==='\n" + cdi_block.replace(
                "/etc/cdi/*.yaml /etc/cdi/*.yml /etc/cdi/*.json /var/run/cdi/*.yaml /var/run/cdi/*.yml /var/run/cdi/*.json",
                f"{cdi_dir}/*.yaml {cdi_dir}/*.json",
            )
            proc = subprocess.run(["/bin/sh"], input=patched, capture_output=True, text=True, check=False)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            snap = parse_node_snapshot(proc.stdout, node="head", runtime_flavor="podman")
            by_kind = {s["kind"]: s for s in snap.cdi_specs}
            self.assertIn("nvidia.com/gpu", by_kind)
            self.assertEqual(by_kind["nvidia.com/gpu"]["cdi_version"], "0.7.0")
            self.assertIn("all", by_kind["nvidia.com/gpu"]["devices"])
            self.assertIn("example.com/compat-gpu", by_kind)
            self.assertEqual(by_kind["example.com/compat-gpu"]["cdi_version"], "0.6.0")
            self.assertIn("all", by_kind["example.com/compat-gpu"]["devices"])

        # GB10 active P0 2190/3003 MHz matches certified 2200 MHz cap without false INFO drift
        cfg = ClusterConfig()
        head = _healthy_snapshot("head", runtime_flavor="podman")
        head.runtime_version = "podman version 4.9.3"
        head.gpu_clock_current_mhz = 2190
        head.gpu_clock_max_mhz = 3003
        head.gpu_pstate = "P0"
        rep = evaluate_doctor(cfg, head, skip_worker=True, repo_root=ROOT)
        drift_by_field = {it["field"]: it for it in rep.drift["items"]}
        self.assertEqual(drift_by_field["gpu.clock_cap"]["status"], "MATCH")


if __name__ == "__main__":
    unittest.main()
