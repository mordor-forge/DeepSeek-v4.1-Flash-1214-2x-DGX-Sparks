"""Comprehensive read-only preflight doctor for 2x NVIDIA DGX Spark (GB10)."""
from __future__ import annotations

import json
import os
import re
import socket
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .config import (
    ClusterConfig,
    infer_runtime_flavor_from_cmd,
    resolve_env_profile_path,
)
from .defaults import (
    ENGRAM_FOOTPRINT_GIB,
    EXIT_FAIL,
    EXIT_OK,
    EXIT_WARN_STRICT,
    MAX_CLOCK_DELTA_MHZ,
    MIN_CUDA_VERSION,
    MIN_DGX_OS_VERSION,
    MIN_DRIVER_VERSION,
    MIN_HUGGINGFACE_HUB_VERSION,
    MIN_IDLE_MEM_AVAIL_GIB,
    MIN_KERNEL_VERSION,
    MIN_PYTHON_VERSION,
    MIN_ROCE_RATE_GBPS,
    MIN_UMA_TOTAL_GIB,
    RECOMMENDED_DGX_OS_VERSION,
    RECOMMENDED_MTU,
    STORAGE_HEADROOM_GIB,
    WARN_RUNNING_MEM_AVAIL_GIB,
    WEIGHTS_FOOTPRINT_GIB,
)
from .manifest import (
    DRIFT_INFO,
    DRIFT_MATCH,
    DRIFT_WARN,
    CertifiedEnvironmentManifest,
    DriftItem,
    compare_node_to_baseline,
    load_manifest,
    summarize_drift,
)
from .runtime import ResolvedRuntime, format_http_url, resolve_runtime
from .ssh import (
    CommandRunner,
    SubprocessRunner,
    build_shell_agnostic_probe_script,
    posix_quote,
    run_remote_posix,
)

STATUS_PASS = "PASS"
STATUS_WARN = "WARN"
STATUS_FAIL = "FAIL"
STATUS_INFO = "INFO"
STATUS_SKIP = "SKIP"

_ZERO_GID = "0000:0000:0000:0000:0000:0000:0000:0000"


@dataclass
class CheckResult:
    """Single structured preflight check outcome."""

    id: str
    node: str  # "head" | "worker" | "cluster"
    status: str  # PASS | WARN | FAIL | INFO | SKIP
    summary: str
    details: dict[str, Any] = field(default_factory=dict)
    remediation: str | None = None


@dataclass
class DoctorReport:
    """Full structured preflight report with certified-baseline drift visibility."""

    schema_version: str
    runtime: str
    overall_status: str
    exit_code: int
    counts: dict[str, int]
    checks: list[CheckResult]
    certified_baseline: dict[str, Any] = field(default_factory=dict)
    drift: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "runtime": self.runtime,
            "overall_status": self.overall_status,
            "exit_code": self.exit_code,
            "counts": dict(self.counts),
            "certified_baseline": dict(self.certified_baseline),
            "drift": dict(self.drift),
            "checks": [asdict(c) for c in self.checks],
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)


@dataclass
class HcaInfo:
    """Parsed InfiniBand / RoCEv2 HCA port state."""

    name: str
    state: str = ""
    link_layer: str = ""
    rate: str = ""
    gid_value: str = ""
    gid_type: str = ""


@dataclass
class StorageProbe:
    """Filesystem free space and already-staged footprint for a node."""

    target_path: str
    avail_gib: float | None = None
    staged_gib: float = 0.0


@dataclass
class NodeSnapshot:
    """All read-only system facts collected from a single Spark node."""

    node: str  # "head" | "worker"
    arch: str = ""
    kernel: str = ""
    dgx_release: dict[str, str] = field(default_factory=dict)
    os_release: dict[str, str] = field(default_factory=dict)
    gpu_name: str = ""
    driver_version: str = ""
    compute_cap: str = ""
    cuda_version: str = ""
    gpu_clock_current_mhz: int | None = None
    gpu_clock_max_mhz: int | None = None
    gpu_pstate: str = ""
    systemd_default_target: str = ""
    active_display_managers: list[str] = field(default_factory=list)
    mem_total_gib: float | None = None
    mem_avail_gib: float | None = None
    drm_modeset: str = ""
    drm_fbdev: str = ""
    drm_connectors: dict[str, str] = field(default_factory=dict)
    drm_card_readable: bool = False
    runtime_flavor: str = "podman"
    runtime_executable: str = ""
    available_runtimes: dict[str, str] = field(default_factory=dict)
    runtime_version: str = ""
    runtime_info_ok: bool = False
    runtime_info_text: str = ""
    nvidia_ctk_version: str = ""
    cdi_specs: list[dict[str, Any]] = field(default_factory=list)
    engine_image_present: bool | None = None
    engine_image_name: str = ""
    memlock_hard_kib: str = ""  # "unlimited" or integer KiB string
    infiniband_dev_accessible: bool = False
    discovered_hcas: list[str] = field(default_factory=list)
    hcas: dict[str, HcaInfo] = field(default_factory=dict)
    roce_iface_operstate: str = ""
    roce_iface_ipv4s: list[str] = field(default_factory=list)
    roce_iface_mtu: int | None = None
    storage: StorageProbe | None = None
    python_version: str = ""
    huggingface_hub_version: str = ""
    python_tooling_probed: bool = False


@dataclass
class SshProbeResult:
    """Result of testing passwordless shell-agnostic SSH to worker."""

    ok: bool
    worker: str
    login_shell: str = ""
    sentinel_matched: bool = False
    error: str = ""


@dataclass
class PortProbeResult:
    """Result of checking whether HOST:PORT is available or already serving."""

    host: str
    port: int
    available: bool
    health_ok: bool = False
    detail: str = ""


def parse_version_tuple(raw: str, max_parts: int = 3) -> tuple[int, ...] | None:
    """Extract leading integer version components (e.g. '7.6.0-1' -> (7, 6, 0))."""
    m = re.search(r"(\d+(?:\.\d+)*)", raw or "")
    if not m:
        return None
    parts = [int(p) for p in m.group(1).split(".")[:max_parts]]
    return tuple(parts)


def parse_kv_lines(text: str) -> dict[str, str]:
    """Parse KEY=VALUE lines (like /etc/os-release or /etc/dgx-release)."""
    out: dict[str, str] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        out[k.strip()] = v.strip().strip('"').strip("'")
    return out


def parse_meminfo(text: str) -> tuple[float | None, float | None]:
    """Return (MemTotal GiB, MemAvailable GiB) from /proc/meminfo."""
    vals: dict[str, int] = {}
    for line in text.splitlines():
        if ":" not in line:
            continue
        k, rest = line.split(":", 1)
        m = re.search(r"(\d+)", rest)
        if m:
            vals[k.strip()] = int(m.group(1))
    total = vals.get("MemTotal")
    avail = vals.get("MemAvailable")
    return (
        round(total / (1024 * 1024), 2) if total is not None else None,
        round(avail / (1024 * 1024), 2) if avail is not None else None,
    )


def parse_cdi_spec_text(path: str, text: str) -> dict[str, Any]:
    """Parse key metadata (cdiVersion, kind, device names) from a YAML/JSON CDI spec using stdlib only."""
    spec: dict[str, Any] = {"path": path, "cdi_version": "", "kind": "", "devices": []}
    stripped = text.strip()
    if stripped.startswith("{"):
        try:
            data = json.loads(stripped)
            spec["cdi_version"] = str(data.get("cdiVersion", ""))
            spec["kind"] = str(data.get("kind", ""))
            seen: set[str] = set()
            for d in data.get("devices", []) or []:
                if isinstance(d, dict) and d.get("name") is not None:
                    name = str(d["name"])
                    if name and name not in seen:
                        seen.add(name)
                        spec["devices"].append(name)
            return spec
        except json.JSONDecodeError:
            pass
    seen_devs: set[str] = set()
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        m_ver = re.match(r'^"?cdiVersion"?\s*:\s*(.+?)\s*,?$', s)
        if m_ver:
            spec["cdi_version"] = m_ver.group(1).strip().strip('"').strip("'")
            continue
        m_kind = re.match(r'^"?kind"?\s*:\s*(.+?)\s*,?$', s)
        if m_kind and not spec["kind"]:
            spec["kind"] = m_kind.group(1).strip().strip('"').strip("'")
            continue
        m_dev = re.match(r'^(?:-\s*)?"?name"?\s*:\s*(.+?)\s*,?$', s)
        if m_dev:
            dev = m_dev.group(1).strip().strip('"').strip("'")
            if dev and dev not in seen_devs:
                seen_devs.add(dev)
                spec["devices"].append(dev)
    return spec


def parse_rate_gbps(rate_str: str) -> float | None:
    """Parse InfiniBand/RoCE sysfs rate string like '200 Gb/sec (4X NDR)' -> 200.0."""
    m = re.search(r"(\d+(?:\.\d+)?)\s*Gb/s", rate_str or "", re.IGNORECASE)
    if m:
        return float(m.group(1))
    return None


def _build_runtime_resolution_snippet(cfg: ClusterConfig, runtime: ResolvedRuntime | None) -> str:
    """Build POSIX shell snippet resolving container runtime independently on the target node."""
    req = cfg.container_runtime.strip().lower()
    explicit_cmd = cfg.container_cmd.strip()

    if explicit_cmd:
        inferred = infer_runtime_flavor_from_cmd(explicit_cmd)
        if req in ("podman", "docker"):
            fixed_flavor = req
        elif inferred is not None:
            fixed_flavor = inferred
        elif runtime is not None:
            fixed_flavor = runtime.flavor
        else:
            fixed_flavor = ""
        if fixed_flavor:
            return (
                f"NODE_RT_FLAVOR={posix_quote(fixed_flavor)}\n"
                f"NODE_RT_CMD={posix_quote(explicit_cmd)}\n"
            )
        return (
            f"NODE_RT_CMD={posix_quote(explicit_cmd)}\n"
            "if command -v podman >/dev/null 2>&1; then\n"
            "  NODE_RT_FLAVOR=podman\n"
            "elif command -v docker >/dev/null 2>&1; then\n"
            "  NODE_RT_FLAVOR=docker\n"
            "else\n"
            "  NODE_RT_FLAVOR=podman\n"
            "fi\n"
        )

    if req == "auto":
        return (
            "if command -v podman >/dev/null 2>&1; then\n"
            "  NODE_RT_FLAVOR=podman\n"
            "  NODE_RT_CMD=podman\n"
            "elif command -v docker >/dev/null 2>&1; then\n"
            "  NODE_RT_FLAVOR=docker\n"
            "  NODE_RT_CMD=docker\n"
            "else\n"
            "  NODE_RT_FLAVOR=podman\n"
            "  NODE_RT_CMD=podman\n"
            "fi\n"
        )

    chosen_flavor = runtime.flavor if (runtime is not None and req not in ("podman", "docker")) else req
    chosen_cmd = runtime.executable if (runtime is not None and runtime.flavor == chosen_flavor) else chosen_flavor
    return (
        f"NODE_RT_FLAVOR={posix_quote(chosen_flavor)}\n"
        f"NODE_RT_CMD={posix_quote(chosen_cmd)}\n"
    )


def build_node_collector_script(
    cfg: ClusterConfig,
    runtime: ResolvedRuntime | None = None,
    *,
    is_worker: bool,
) -> str:
    """Build a strictly read-only pure-POSIX /bin/sh probe script for a Spark node."""
    iface = cfg.socket_ifname
    gid_idx = cfg.rdma_gid_index
    hcas_space = " ".join(posix_quote(h) for h in cfg.rdma_hca_list)
    drm_card = posix_quote(cfg.drm_card)
    image_q = posix_quote(cfg.image)
    rt_resolve_snippet = _build_runtime_resolution_snippet(cfg, runtime)

    if is_worker:
        check_dirs = [
            cfg.r1_model_dir,
            cfg.r1_rank_cache_dir,
            cfg.r1_engram_dir,
            cfg.r1_kit_dir,
            cfg.tffpw_dir,
            cfg.tfq3_tables_dir,
        ]
        if cfg.nvme_spill_gib > 0:
            check_dirs.append(cfg.r1_spill_dir)
        primary_dir = cfg.r1_engram_dir
    else:
        check_dirs = [
            cfg.r0_model_dir,
            cfg.r0_rank_cache_dir,
            cfg.r0_engram_dir,
            cfg.r0_kit_dir,
            cfg.tffpw_dir,
            cfg.tfq3_tables_dir,
        ]
        if cfg.nvme_spill_gib > 0:
            check_dirs.append(cfg.r0_spill_dir)
        primary_dir = cfg.r0_engram_dir

    if cfg.experimental_looping and cfg.loop_adapter_dir:
        check_dirs.append(cfg.loop_adapter_dir)

    # Deduplicate preserving order
    uniq_dirs: list[str] = []
    for d in check_dirs:
        if d and d not in uniq_dirs:
            uniq_dirs.append(d)
    dirs_quoted = " ".join(posix_quote(d) for d in uniq_dirs)

    return f"""set -u
{rt_resolve_snippet}echo "===ARCH==="
uname -m 2>/dev/null || true
echo "===KERNEL==="
uname -r 2>/dev/null || true
echo "===DGX_RELEASE==="
cat /etc/dgx-release 2>/dev/null || true
echo "===OS_RELEASE==="
cat /etc/os-release 2>/dev/null || true
echo "===NVIDIA_SMI_QUERY==="
nvidia-smi --query-gpu=name,driver_version,compute_cap,clocks.current.sm,clocks.max.sm,pstate --format=csv,noheader,nounits 2>/dev/null | head -n 1 || true
echo "===NVIDIA_SMI_CUDA==="
nvidia-smi 2>/dev/null | grep -oE 'CUDA Version:[[:space:]]*[0-9]+\\.[0-9]+' | head -n 1 || true
echo "===SYSTEMD_TARGET==="
systemctl get-default 2>/dev/null || true
echo "===DISPLAY_MANAGERS==="
for dm in gdm gdm3 sddm lightdm; do
  if systemctl is-active --quiet "$dm" 2>/dev/null; then
    echo "$dm"
  fi
done
echo "===MEMINFO==="
grep -E '^(MemTotal|MemAvailable):' /proc/meminfo 2>/dev/null || true
echo "===DRM_MODESET==="
cat /sys/module/nvidia_drm/parameters/modeset 2>/dev/null || true
echo "===DRM_FBDEV==="
cat /sys/module/nvidia_drm/parameters/fbdev 2>/dev/null || true
echo "===DRM_CONNECTORS==="
for st in /sys/class/drm/card*-*/status; do
  [ -r "$st" ] || continue
  printf '%s=%s\\n' "$(basename "$(dirname "$st")")" "$(cat "$st" 2>/dev/null || true)"
done
echo "===DRM_CARD_READABLE==="
if [ -r {drm_card} ]; then echo "yes"; else echo "no"; fi
echo "===RUNTIME_FLAVOR==="
printf '%s\\n' "$NODE_RT_FLAVOR"
echo "===RUNTIME_EXECUTABLE==="
printf '%s\\n' "$NODE_RT_CMD"
echo "===RUNTIME_AVAILABLE==="
if command -v podman >/dev/null 2>&1; then
  printf 'podman=%s\\n' "$(podman --version 2>/dev/null | head -n 1 || true)"
fi
if command -v docker >/dev/null 2>&1; then
  printf 'docker=%s\\n' "$(docker --version 2>/dev/null | head -n 1 || true)"
fi
echo "===RUNTIME_VERSION==="
"$NODE_RT_CMD" --version 2>/dev/null | head -n 1 || true
echo "===RUNTIME_INFO==="
if rt_out=$("$NODE_RT_CMD" info 2>&1); then
  echo "OK"
  printf '%s\\n' "$rt_out" | grep -iE 'Runtimes|cdi|ociRuntime|rootless|Version' | head -n 30 || true
else
  echo "ERR"
  printf '%s\\n' "$rt_out" | head -n 10 || true
fi
echo "===ENGINE_IMAGE==="
printf 'IMAGE=%s\\n' {image_q}
if command -v "$NODE_RT_CMD" >/dev/null 2>&1 && "$NODE_RT_CMD" image inspect {image_q} >/dev/null 2>&1; then
  echo "PRESENT=yes"
else
  echo "PRESENT=no"
fi
echo "===NVIDIA_CTK==="
nvidia-ctk --version 2>/dev/null | head -n 1 || true
echo "===CDI_SPECS==="
for f in /etc/cdi/*.yaml /etc/cdi/*.yml /etc/cdi/*.json /var/run/cdi/*.yaml /var/run/cdi/*.yml /var/run/cdi/*.json; do
  [ -r "$f" ] || continue
  echo "---CDI_FILE:$f---"
  case "$f" in
    *.json)
      python3 -c 'import json,pathlib,sys; d=json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8")); print("cdiVersion:",d.get("cdiVersion","")); print("kind:",d.get("kind","")); [print("  - name:",dev["name"]) for dev in (d.get("devices") or []) if isinstance(dev,dict) and dev.get("name") is not None]' "$f" 2>/dev/null || grep -E '"(cdiVersion|kind|name)"[[:space:]]*:' "$f" 2>/dev/null | head -n 80 || true
      ;;
    *)
      grep -E '^[[:space:]]*(cdiVersion|kind|-[[:space:]]*name)[[:space:]]*:' "$f" 2>/dev/null | head -n 120 || true
      ;;
  esac
done
echo "===MEMLOCK_HARD==="
ulimit -H -l 2>/dev/null || true
echo "===INFINIBAND_DEV==="
if ls /dev/infiniband/uverbs* >/dev/null 2>&1 && [ -r /dev/infiniband/uverbs0 ]; then echo "yes"; else echo "no"; fi
echo "===DISCOVERED_HCAS==="
ls /sys/class/infiniband 2>/dev/null || true
echo "===HCA_DETAILS==="
for h in {hcas_space}; do
  p="/sys/class/infiniband/$h/ports/1"
  if [ -d "$p" ]; then
    st=$(cat "$p/state" 2>/dev/null || true)
    ll=$(cat "$p/link_layer" 2>/dev/null || true)
    rt=$(cat "$p/rate" 2>/dev/null || true)
    gv=$(cat "$p/gids/{gid_idx}" 2>/dev/null || true)
    gt=$(cat "$p/gid_attrs/types/{gid_idx}" 2>/dev/null || true)
    printf '%s|%s|%s|%s|%s|%s\\n' "$h" "$st" "$ll" "$rt" "$gv" "$gt"
  fi
done
echo "===ROCE_IFACE==="
if [ -d /sys/class/net/{posix_quote(iface)} ]; then
  printf 'OPERSTATE=%s\\n' "$(cat /sys/class/net/{posix_quote(iface)}/operstate 2>/dev/null || true)"
  printf 'MTU=%s\\n' "$(cat /sys/class/net/{posix_quote(iface)}/mtu 2>/dev/null || true)"
  ip -o -4 addr show dev {posix_quote(iface)} 2>/dev/null | awk '{{print "IPV4=" $4}}' || true
fi
echo "===STORAGE==="
target={posix_quote(primary_dir)}
probe="$target"
while [ ! -d "$probe" ] && [ "$probe" != "/" ]; do
  probe=$(dirname "$probe")
done
avail_kb=$(df -Pk "$probe" 2>/dev/null | awk 'NR==2 {{print $4}}' || true)
staged_kb=0
seen_real=":"
for d in {dirs_quoted}; do
  if [ -d "$d" ]; then
    real_d=$(cd "$d" 2>/dev/null && pwd -P || printf '%s' "$d")
    case "$seen_real" in
      *:"$real_d":*) continue ;;
    esac
    seen_real="${{seen_real}}${{real_d}}:"
    sz=$(du -skL "$d" 2>/dev/null | awk '{{print $1}}' || echo 0)
    staged_kb=$((staged_kb + sz))
  fi
done
printf 'TARGET=%s\\n' "$probe"
printf 'AVAIL_KB=%s\\n' "$avail_kb"
printf 'STAGED_KB=%s\\n' "$staged_kb"
echo "===PYTHON_TOOLING==="
py_ver=$(python3 --version 2>&1 | head -n 1 || true)
printf 'PYTHON=%s\\n' "$py_ver"
hf_ver=$(python3 -c 'import importlib.metadata as m; print(m.version("huggingface_hub"))' 2>/dev/null || true)
printf 'HUGGINGFACE_HUB=%s\\n' "$hf_ver"
"""


def parse_node_snapshot(text: str, *, node: str, runtime_flavor: str) -> NodeSnapshot:
    """Parse output from build_node_collector_script into a structured NodeSnapshot."""
    sections: dict[str, list[str]] = {}
    current = ""
    for raw in text.splitlines():
        m = re.match(r"^===([A-Z0-9_]+)===$", raw.strip())
        if m:
            current = m.group(1)
            sections.setdefault(current, [])
            continue
        if current:
            sections[current].append(raw)

    def sec_str(name: str) -> str:
        return "\n".join(sections.get(name, [])).strip()

    observed_flavor = sec_str("RUNTIME_FLAVOR").strip().lower()
    effective_flavor = observed_flavor if observed_flavor in ("podman", "docker") else runtime_flavor

    snap = NodeSnapshot(node=node, runtime_flavor=effective_flavor)
    snap.runtime_executable = sec_str("RUNTIME_EXECUTABLE")
    snap.available_runtimes = parse_kv_lines(sec_str("RUNTIME_AVAILABLE"))
    snap.arch = sec_str("ARCH")
    snap.kernel = sec_str("KERNEL")
    snap.dgx_release = parse_kv_lines(sec_str("DGX_RELEASE"))
    snap.os_release = parse_kv_lines(sec_str("OS_RELEASE"))

    smi_line = sec_str("NVIDIA_SMI_QUERY")
    if smi_line:
        parts = [p.strip() for p in smi_line.split(",")]
        if len(parts) >= 1:
            snap.gpu_name = parts[0]
        if len(parts) >= 2:
            snap.driver_version = parts[1]
        if len(parts) >= 3:
            snap.compute_cap = parts[2]
        if len(parts) >= 4 and parts[3].isdigit():
            snap.gpu_clock_current_mhz = int(parts[3])
        if len(parts) >= 5 and parts[4].isdigit():
            snap.gpu_clock_max_mhz = int(parts[4])
        if len(parts) >= 6:
            snap.gpu_pstate = parts[5]

    cuda_line = sec_str("NVIDIA_SMI_CUDA")
    m_cuda = re.search(r"(\d+\.\d+)", cuda_line)
    if m_cuda:
        snap.cuda_version = m_cuda.group(1)

    snap.systemd_default_target = sec_str("SYSTEMD_TARGET")
    snap.active_display_managers = [ln.strip() for ln in sections.get("DISPLAY_MANAGERS", []) if ln.strip()]
    snap.mem_total_gib, snap.mem_avail_gib = parse_meminfo(sec_str("MEMINFO"))

    snap.drm_modeset = sec_str("DRM_MODESET")
    snap.drm_fbdev = sec_str("DRM_FBDEV")
    for ln in sections.get("DRM_CONNECTORS", []):
        if "=" in ln:
            k, v = ln.split("=", 1)
            snap.drm_connectors[k.strip()] = v.strip()
    snap.drm_card_readable = sec_str("DRM_CARD_READABLE").lower() == "yes"

    snap.runtime_version = sec_str("RUNTIME_VERSION")
    rt_info_lines = sections.get("RUNTIME_INFO", [])
    if rt_info_lines:
        snap.runtime_info_ok = rt_info_lines[0].strip() == "OK"
        snap.runtime_info_text = "\n".join(rt_info_lines[1:]).strip()
    snap.nvidia_ctk_version = sec_str("NVIDIA_CTK")

    img_kv = parse_kv_lines(sec_str("ENGINE_IMAGE"))
    if img_kv:
        snap.engine_image_name = img_kv.get("IMAGE", "")
        pres = img_kv.get("PRESENT", "").lower()
        if pres in ("yes", "no"):
            snap.engine_image_present = pres == "yes"

    # Parse CDI specs
    cdi_lines = sections.get("CDI_SPECS", [])
    cur_cdi_path = ""
    cur_cdi_buf: list[str] = []
    for ln in cdi_lines:
        m_cdi = re.match(r"^---CDI_FILE:(.+)---$", ln.strip())
        if m_cdi:
            if cur_cdi_path:
                snap.cdi_specs.append(parse_cdi_spec_text(cur_cdi_path, "\n".join(cur_cdi_buf)))
            cur_cdi_path = m_cdi.group(1)
            cur_cdi_buf = []
        else:
            cur_cdi_buf.append(ln)
    if cur_cdi_path:
        snap.cdi_specs.append(parse_cdi_spec_text(cur_cdi_path, "\n".join(cur_cdi_buf)))

    snap.memlock_hard_kib = sec_str("MEMLOCK_HARD")
    snap.infiniband_dev_accessible = sec_str("INFINIBAND_DEV").lower() == "yes"
    snap.discovered_hcas = [ln.strip() for ln in sections.get("DISCOVERED_HCAS", []) if ln.strip()]

    for ln in sections.get("HCA_DETAILS", []):
        if "|" not in ln:
            continue
        fields = ln.split("|")
        while len(fields) < 6:
            fields.append("")
        hca_name = fields[0].strip()
        snap.hcas[hca_name] = HcaInfo(
            name=hca_name,
            state=fields[1].strip(),
            link_layer=fields[2].strip(),
            rate=fields[3].strip(),
            gid_value=fields[4].strip(),
            gid_type=fields[5].strip(),
        )

    for ln in sections.get("ROCE_IFACE", []):
        if ln.startswith("OPERSTATE="):
            snap.roce_iface_operstate = ln.split("=", 1)[1].strip()
        elif ln.startswith("MTU="):
            mtu_s = ln.split("=", 1)[1].strip()
            if mtu_s.isdigit():
                snap.roce_iface_mtu = int(mtu_s)
        elif ln.startswith("IPV4="):
            ip_cidr = ln.split("=", 1)[1].strip()
            snap.roce_iface_ipv4s.append(ip_cidr.split("/", 1)[0])

    st_kv = parse_kv_lines(sec_str("STORAGE"))
    if st_kv:
        avail_kb = int(st_kv["AVAIL_KB"]) if st_kv.get("AVAIL_KB", "").isdigit() else None
        staged_kb = int(st_kv["STAGED_KB"]) if st_kv.get("STAGED_KB", "").isdigit() else 0
        snap.storage = StorageProbe(
            target_path=st_kv.get("TARGET", "/"),
            avail_gib=round(avail_kb / (1024 * 1024), 2) if avail_kb is not None else None,
            staged_gib=round(staged_kb / (1024 * 1024), 2),
        )

    py_kv = parse_kv_lines(sec_str("PYTHON_TOOLING"))
    if py_kv or "PYTHON_TOOLING" in sections:
        snap.python_tooling_probed = True
        py_raw = py_kv.get("PYTHON", "")
        m_py = re.search(r"(\d+\.\d+(?:\.\d+)?)", py_raw)
        if m_py:
            snap.python_version = m_py.group(1)
        snap.huggingface_hub_version = py_kv.get("HUGGINGFACE_HUB", "").strip()

    return snap


def probe_ssh_worker(runner: CommandRunner, worker: str, *, connect_timeout: int = 8) -> SshProbeResult:
    """Test passwordless SSH to worker using shell-agnostic /bin/sh stdin execution."""
    sentinel = "a'b \"c\" $HOME x=1;echo_ok|pipe"
    script = build_shell_agnostic_probe_script(sentinel=sentinel)
    res = run_remote_posix(runner, worker, script, connect_timeout=connect_timeout, timeout=connect_timeout + 7)
    if res.returncode != 0:
        return SshProbeResult(
            ok=False,
            worker=worker,
            error=(res.stderr or res.stdout or f"ssh exited {res.returncode}").strip(),
        )
    login_shell = ""
    got_sentinel = ""
    for line in res.stdout.splitlines():
        if line.startswith("SHELL="):
            login_shell = line.split("=", 1)[1].strip()
        elif line.startswith("SENTINEL="):
            got_sentinel = line.split("=", 1)[1]
    return SshProbeResult(
        ok=True,
        worker=worker,
        login_shell=login_shell or "unknown",
        sentinel_matched=(got_sentinel == sentinel),
        error="" if got_sentinel == sentinel else f"Sentinel mismatch: got {got_sentinel!r}",
    )


def probe_peer_ping(runner: CommandRunner, peer_ip: str) -> tuple[bool, str]:
    """Ping worker IP over RoCEv2 link (1 packet, 2s timeout)."""
    res = runner.run(["ping", "-c", "1", "-W", "2", peer_ip], timeout=6.0)
    if res.returncode == 0:
        m = re.search(r"time=([0-9.]+\s*ms)", res.stdout)
        rtt = m.group(1) if m else "reachable"
        return True, rtt
    return False, (res.stderr or res.stdout or f"ping exited {res.returncode}").strip()


def probe_local_port(host: str, port: int) -> PortProbeResult:
    """Check whether local HOST:PORT is free or already serving /health (IPv4, IPv6, wildcard safe)."""
    probe_host = host.strip()
    if probe_host.startswith("[") and probe_host.endswith("]"):
        probe_host = probe_host[1:-1]
    if probe_host == "0.0.0.0":
        probe_host = "127.0.0.1"
    elif probe_host == "::":
        probe_host = "::1"

    try:
        addrinfos = socket.getaddrinfo(probe_host, port, type=socket.SOCK_STREAM)
    except OSError as exc:
        return PortProbeResult(host=host, port=port, available=True, detail=str(exc))

    listening = False
    for family, socktype, proto, _canonname, sockaddr in addrinfos:
        sock = socket.socket(family, socktype, proto)
        sock.settimeout(1.0)
        try:
            if sock.connect_ex(sockaddr) == 0:
                listening = True
                break
        except OSError:
            continue
        finally:
            sock.close()

    if not listening:
        return PortProbeResult(host=host, port=port, available=True, detail="port free")

    # Port is listening; do a read-only /health check to identify an existing server
    health_url = format_http_url(host, port, "/health", for_local_probe=True)
    try:
        with urllib.request.urlopen(health_url, timeout=2.0) as resp:
            if resp.status == 200:
                return PortProbeResult(
                    host=host,
                    port=port,
                    available=False,
                    health_ok=True,
                    detail="existing inference /health returned HTTP 200",
                )
    except (urllib.error.URLError, OSError, ValueError):
        pass
    return PortProbeResult(
        host=host,
        port=port,
        available=False,
        health_ok=False,
        detail="another process is bound to this port",
    )


def _check_env_profile(cfg: ClusterConfig, *, repo_root: Path | None = None) -> CheckResult:
    """Verify ENV_PROFILE exists and is readable (P0-10)."""
    if not cfg.env_profile or not cfg.env_profile.strip():
        return CheckResult(
            id="config.env_profile",
            node="cluster",
            status=STATUS_INFO if cfg.mode == "exl3" else STATUS_WARN,
            summary="ENV_PROFILE is empty (no checked-in production env profile configured)",
            details={"env_profile": "", "mode": cfg.mode},
            remediation="Set ENV_PROFILE=engine/env.direct-fp8-1214.example in scripts/config.env for direct-fp8 mode.",
        )

    prof_path = resolve_env_profile_path(cfg.env_profile, repo_root=repo_root)
    readable = prof_path is not None and prof_path.is_file() and os.access(prof_path, os.R_OK)
    details = {
        "env_profile": cfg.env_profile,
        "resolved_path": str(prof_path) if prof_path is not None else None,
        "readable": readable,
    }
    if not readable:
        return CheckResult(
            id="config.env_profile",
            node="cluster",
            status=STATUS_FAIL,
            summary=f"ENV_PROFILE missing or unreadable: {prof_path or cfg.env_profile}",
            details=details,
            remediation=(
                "Fix ENV_PROFILE in scripts/config.env to point to an existing readable file "
                "(default: engine/env.direct-fp8-1214.example); `start` refuses to launch without it."
            ),
        )
    return CheckResult(
        id="config.env_profile",
        node="cluster",
        status=STATUS_PASS,
        summary=f"ENV_PROFILE readable ({cfg.env_profile})",
        details=details,
    )


def _check_dgx_os(snap: NodeSnapshot) -> CheckResult:
    dgx_ver_str = (
        snap.dgx_release.get("DGX_OTA_VERSION")
        or snap.dgx_release.get("DGX_SWBUILD_VERSION")
        or snap.dgx_release.get("DGX_RELEASE")
        or ""
    )
    os_pretty = snap.os_release.get("PRETTY_NAME", "unknown OS")
    dgx_ver = parse_version_tuple(dgx_ver_str)
    kern_ver = parse_version_tuple(snap.kernel)
    details = {
        "dgx_os_version": dgx_ver_str or None,
        "os_pretty": os_pretty,
        "arch": snap.arch,
        "kernel": snap.kernel,
    }

    issues: list[str] = []
    status = STATUS_PASS
    remediation_parts: list[str] = []

    if snap.arch != "aarch64":
        status = STATUS_WARN
        issues.append(f"arch={snap.arch or 'unknown'} (expected aarch64 GB10)")

    if dgx_ver is None:
        status = STATUS_WARN if status != STATUS_FAIL else status
        issues.append(f"/etc/dgx-release missing ({os_pretty})")
        remediation_parts.append("Verify this host is running NVIDIA DGX OS >= 7.2.0 (recommended >= 7.6.0).")
    elif dgx_ver < MIN_DGX_OS_VERSION:
        status = STATUS_FAIL
        issues.append(f"DGX OS {dgx_ver_str} < minimum {'.'.join(map(str, MIN_DGX_OS_VERSION))}")
        remediation_parts.append("Upgrade both DGX Sparks together to DGX OS >= 7.6.0 before deploying.")
    elif dgx_ver < RECOMMENDED_DGX_OS_VERSION:
        status = STATUS_WARN if status != STATUS_FAIL else status
        issues.append(f"DGX OS {dgx_ver_str} (< recommended {'.'.join(map(str, RECOMMENDED_DGX_OS_VERSION))})")
        remediation_parts.append("Consider upgrading both Sparks together to DGX OS 7.6.0+.")

    if kern_ver is None or kern_ver < MIN_KERNEL_VERSION:
        status = STATUS_FAIL
        issues.append(f"kernel {snap.kernel or 'unknown'} < minimum {'.'.join(map(str, MIN_KERNEL_VERSION))}")
        remediation_parts.append("Update the NVIDIA DGX kernel package and reboot both Sparks together.")

    if status == STATUS_PASS:
        summary = f"DGX OS {dgx_ver_str} ({snap.arch}), kernel {snap.kernel}"
    else:
        summary = "; ".join(issues)
    return CheckResult(
        id="host.dgx_os",
        node=snap.node,
        status=status,
        summary=summary,
        details=details,
        remediation=" ".join(remediation_parts) or None,
    )


def _check_driver_cuda(snap: NodeSnapshot) -> CheckResult:
    details = {
        "gpu_name": snap.gpu_name or None,
        "driver_version": snap.driver_version or None,
        "compute_cap": snap.compute_cap or None,
        "cuda_version": snap.cuda_version or None,
    }
    if not snap.driver_version:
        return CheckResult(
            id="host.driver_cuda",
            node=snap.node,
            status=STATUS_FAIL,
            summary="nvidia-smi unavailable or no NVIDIA GPU detected",
            details=details,
            remediation="Verify NVIDIA driver >= 580 is loaded (`nvidia-smi`) on this Spark.",
        )

    drv_ver = parse_version_tuple(snap.driver_version)
    cuda_ver = parse_version_tuple(snap.cuda_version, max_parts=2)
    issues: list[str] = []
    status = STATUS_PASS
    remediation_parts: list[str] = []

    if drv_ver is None or drv_ver < MIN_DRIVER_VERSION:
        status = STATUS_FAIL
        issues.append(f"driver {snap.driver_version} < {MIN_DRIVER_VERSION[0]}")
        remediation_parts.append("Update NVIDIA driver to >= 580.x via DGX OS updates.")

    if cuda_ver is not None and cuda_ver < MIN_CUDA_VERSION:
        status = STATUS_FAIL
        issues.append(f"CUDA {snap.cuda_version} < {MIN_CUDA_VERSION[0]}.{MIN_CUDA_VERSION[1]}")
        remediation_parts.append("Update driver/CUDA compatibility to >= 12.8 for Blackwell sm_121.")

    if snap.compute_cap and snap.compute_cap != "12.1":
        status = STATUS_WARN if status != STATUS_FAIL else status
        issues.append(f"compute capability {snap.compute_cap} (expected 12.1 / GB10 sm_121)")

    if status == STATUS_PASS:
        summary = (
            f"{snap.gpu_name or 'GPU'} (sm_{snap.compute_cap.replace('.', '') or '?'}), "
            f"driver {snap.driver_version}, CUDA {snap.cuda_version or 'n/a'}"
        )
    else:
        summary = "; ".join(issues)
    return CheckResult(
        id="host.driver_cuda",
        node=snap.node,
        status=status,
        summary=summary,
        details=details,
        remediation=" ".join(remediation_parts) or None,
    )


def _check_python_tooling(snap: NodeSnapshot) -> CheckResult | None:
    """Verify Python >= 3.10 and huggingface_hub >= 0.34 when probed."""
    if not snap.python_tooling_probed and not snap.python_version and not snap.huggingface_hub_version:
        return None
    py_ver = parse_version_tuple(snap.python_version, max_parts=3)
    hf_ver = parse_version_tuple(snap.huggingface_hub_version, max_parts=3)
    details = {
        "python_version": snap.python_version or None,
        "huggingface_hub_version": snap.huggingface_hub_version or None,
    }
    if py_ver is None:
        return CheckResult(
            id="host.python_tooling",
            node=snap.node,
            status=STATUS_FAIL,
            summary="python3 not detected",
            details=details,
            remediation="Install Python >= 3.10 (certified 3.12.3).",
        )
    if py_ver[:2] < MIN_PYTHON_VERSION:
        return CheckResult(
            id="host.python_tooling",
            node=snap.node,
            status=STATUS_FAIL,
            summary=f"Python {snap.python_version} < minimum {MIN_PYTHON_VERSION[0]}.{MIN_PYTHON_VERSION[1]}",
            details=details,
            remediation="Upgrade Python to >= 3.10 (certified 3.12.3).",
        )
    if hf_ver is not None and hf_ver[:2] < MIN_HUGGINGFACE_HUB_VERSION:
        return CheckResult(
            id="host.python_tooling",
            node=snap.node,
            status=STATUS_WARN,
            summary=(
                f"Python {snap.python_version} OK, but huggingface_hub {snap.huggingface_hub_version} "
                f"< recommended {MIN_HUGGINGFACE_HUB_VERSION[0]}.{MIN_HUGGINGFACE_HUB_VERSION[1]}"
            ),
            details=details,
            remediation="Upgrade huggingface_hub (`pip install -U 'huggingface_hub>=0.34'`) for `hf` CLI support.",
        )
    if not snap.huggingface_hub_version:
        if snap.node == "head":
            return CheckResult(
                id="host.python_tooling",
                node=snap.node,
                status=STATUS_INFO,
                summary=f"Python {snap.python_version} OK; huggingface_hub not installed (needed on head for weight download)",
                details=details,
                remediation="Install huggingface_hub >= 0.34 (`pip install -U 'huggingface_hub>=0.34'`) before downloading weights.",
            )
        return CheckResult(
            id="host.python_tooling",
            node=snap.node,
            status=STATUS_PASS,
            summary=f"Python {snap.python_version} OK (huggingface_hub optional on worker)",
            details=details,
        )
    return CheckResult(
        id="host.python_tooling",
        node=snap.node,
        status=STATUS_PASS,
        summary=f"Python {snap.python_version}, huggingface_hub {snap.huggingface_hub_version}",
        details=details,
    )


def _check_headless_and_memory(snap: NodeSnapshot, *, require_carveout: bool) -> list[CheckResult]:
    results: list[CheckResult] = []

    # 1. Headless / display manager check
    gui_active = bool(snap.active_display_managers)
    target = snap.systemd_default_target or "unknown"
    headless_details = {
        "systemd_default_target": target,
        "active_display_managers": list(snap.active_display_managers),
    }
    if gui_active:
        mem_tight = snap.mem_avail_gib is not None and snap.mem_avail_gib < MIN_IDLE_MEM_AVAIL_GIB
        st = STATUS_FAIL if (require_carveout or mem_tight) else STATUS_WARN
        results.append(
            CheckResult(
                id="host.headless",
                node=snap.node,
                status=st,
                summary=f"Desktop GUI active ({', '.join(snap.active_display_managers)}, target={target})",
                details=headless_details,
                remediation=(
                    "Stop desktop GUI to reclaim ~3-5 GiB UMA memory and DRM framebuffers "
                    "(run over SSH or a local virtual TTY, not a desktop terminal; confirm with user first): "
                    "sudo systemctl set-default multi-user.target && sudo systemctl isolate multi-user.target"
                ),
            )
        )
    elif target == "graphical.target":
        results.append(
            CheckResult(
                id="host.headless",
                node=snap.node,
                status=STATUS_WARN,
                summary="Display manager stopped now, but boot default is graphical.target",
                details=headless_details,
                remediation="Persist headless boot (with user confirmation): sudo systemctl set-default multi-user.target",
            )
        )
    else:
        results.append(
            CheckResult(
                id="host.headless",
                node=snap.node,
                status=STATUS_PASS,
                summary=f"Headless confirmed (target={target}, 0 active display managers)",
                details=headless_details,
            )
        )

    # 2. UMA memory headroom check
    mem_details = {"mem_total_gib": snap.mem_total_gib, "mem_avail_gib": snap.mem_avail_gib}
    if snap.mem_total_gib is None or snap.mem_avail_gib is None:
        results.append(
            CheckResult(
                id="host.memory",
                node=snap.node,
                status=STATUS_FAIL,
                summary="Could not read /proc/meminfo",
                details=mem_details,
                remediation="Verify /proc/meminfo is readable on this host.",
            )
        )
    elif snap.mem_total_gib < MIN_UMA_TOTAL_GIB:
        results.append(
            CheckResult(
                id="host.memory",
                node=snap.node,
                status=STATUS_FAIL,
                summary=f"Total UMA {snap.mem_total_gib:.1f} GiB < {MIN_UMA_TOTAL_GIB:.0f} GiB required for DGX Spark",
                details=mem_details,
                remediation="This recipe requires two 128 GiB UMA DGX Spark nodes.",
            )
        )
    elif snap.mem_avail_gib < WARN_RUNNING_MEM_AVAIL_GIB:
        results.append(
            CheckResult(
                id="host.memory",
                node=snap.node,
                status=STATUS_FAIL,
                summary=f"Critically low MemAvailable: {snap.mem_avail_gib:.1f} / {snap.mem_total_gib:.1f} GiB",
                details=mem_details,
                remediation="Stop competing memory-heavy services or drop caches before launching 1214.",
            )
        )
    elif snap.mem_avail_gib < MIN_IDLE_MEM_AVAIL_GIB:
        results.append(
            CheckResult(
                id="host.memory",
                node=snap.node,
                status=STATUS_WARN,
                summary=(
                    f"MemAvailable {snap.mem_avail_gib:.1f} / {snap.mem_total_gib:.1f} GiB "
                    f"(< {MIN_IDLE_MEM_AVAIL_GIB:.0f} GiB cold-launch headroom; another GPU/LLM job may be running)"
                ),
                details=mem_details,
                remediation=(
                    "Verify whether an existing inference server is running. Direct-FP8 2.56 bpw uses ~98.3 GiB "
                    "CUDA + ~7.3-8.2 GiB OS/host per Spark at 1M ctx + 4.19M KV pool (leaving ~16.1 / 15.3 GiB clean idle UMA)."
                ),
            )
        )
    else:
        results.append(
            CheckResult(
                id="host.memory",
                node=snap.node,
                status=STATUS_PASS,
                summary=f"UMA headroom OK: {snap.mem_avail_gib:.1f} GiB available / {snap.mem_total_gib:.1f} GiB total",
                details=mem_details,
            )
        )

    # 3. Optional GB10 display-memory carveout (TF_CUDA_CARVEOUT) detection
    connected = [c for c, st in snap.drm_connectors.items() if st.lower() != "disconnected"]
    modeset_ok = snap.drm_modeset.upper() in ("Y", "1")
    fbdev_ok = snap.drm_fbdev.upper() in ("N", "0", "")
    attic_ready = modeset_ok and fbdev_ok and not connected and snap.drm_card_readable and not gui_active
    attic_details = {
        "modeset": snap.drm_modeset or None,
        "fbdev": snap.drm_fbdev or None,
        "connected_displays": connected,
        "drm_card_readable": snap.drm_card_readable,
        "ready": attic_ready,
    }
    if attic_ready:
        results.append(
            CheckResult(
                id="host.spark_attic",
                node=snap.node,
                status=STATUS_PASS,
                summary="Optional GB10 display-memory carveout (TF_CUDA_CARVEOUT=1, ~1.75 GiB) ready",
                details=attic_details,
            )
        )
    else:
        reasons = []
        if not modeset_ok:
            reasons.append(f"nvidia_drm.modeset={snap.drm_modeset or 'unset'} (need Y)")
        if not fbdev_ok:
            reasons.append(f"nvidia_drm.fbdev={snap.drm_fbdev} (need N/0)")
        if connected:
            reasons.append(f"connected display(s): {', '.join(connected)}")
        if gui_active:
            reasons.append("display manager active")
        if not snap.drm_card_readable:
            reasons.append("DRM card node not readable (add user to video group)")
        results.append(
            CheckResult(
                id="host.spark_attic",
                node=snap.node,
                status=STATUS_FAIL if require_carveout else STATUS_INFO,
                summary=f"Optional GB10 display-memory carveout unavailable ({'; '.join(reasons)})",
                details=attic_details,
                remediation=(
                    "Optional (~1.75 GiB extra UMA on headless GB10): create /etc/modprobe.d/nvidia-drm-headless.conf "
                    "containing 'options nvidia_drm modeset=1 fbdev=0', run 'sudo update-initramfs -u' and reboot "
                    "with no display attached under multi-user.target, add your user to the 'video' group "
                    "('sudo usermod -aG video $USER' and re-login), then verify inside the TensorFold container "
                    "with 'tf-cuda-test carveout'."
                ),
            )
        )

    return results


def _check_runtime_and_cdi(
    snap: NodeSnapshot,
    cfg: ClusterConfig,
    *,
    head_image_present: bool | None = None,
) -> list[CheckResult]:
    results: list[CheckResult] = []
    flavor = snap.runtime_flavor
    rt_ver = parse_version_tuple(snap.runtime_version)

    # 1. Runtime engine binary & daemon/rootless info
    rt_details: dict[str, Any] = {
        "flavor": flavor,
        "executable": snap.runtime_executable or flavor,
        "available_runtimes": dict(snap.available_runtimes),
    }
    if not snap.runtime_version:
        alt_hint = ""
        if snap.available_runtimes:
            alt_names = ", ".join(sorted(snap.available_runtimes.keys()))
            alt_hint = f" (detected available on {snap.node}: {alt_names})"
        results.append(
            CheckResult(
                id="runtime.engine",
                node=snap.node,
                status=STATUS_FAIL,
                summary=f"Container runtime '{snap.runtime_executable or flavor}' not installed{alt_hint}",
                details=rt_details,
                remediation=(
                    "Install Podman (default, `sudo apt install podman`) or re-run with `--runtime docker` "
                    "if using Docker on both Sparks."
                ),
            )
        )
    elif not snap.runtime_info_ok:
        rt_details["version"] = snap.runtime_version
        rt_details["error"] = snap.runtime_info_text
        results.append(
            CheckResult(
                id="runtime.engine",
                node=snap.node,
                status=STATUS_FAIL,
                summary=f"Container runtime '{flavor}' ({snap.runtime_version}) failed `info` check",
                details=rt_details,
                remediation=f"Check `{flavor} info` permissions (for Docker ensure user is in docker group; for Podman check subuid/subgid).",
            )
        )
    else:
        rt_details["version"] = snap.runtime_version
        results.append(
            CheckResult(
                id="runtime.engine",
                node=snap.node,
                status=STATUS_PASS,
                summary=f"{flavor} ready ({snap.runtime_version})",
                details=rt_details,
            )
        )

    # 2. NVIDIA Container Toolkit + CDI (Podman) or NVIDIA runtime (Docker)
    cdi_details: dict[str, Any] = {
        "flavor": flavor,
        "nvidia_ctk": snap.nvidia_ctk_version or None,
        "cdi_device": cfg.cdi_gpu_device,
        "cdi_specs": snap.cdi_specs,
    }
    if flavor == "podman":
        chosen_spec = _select_matched_cdi_spec(snap, cfg)
        if chosen_spec is None:
            results.append(
                CheckResult(
                    id="runtime.gpu_cdi",
                    node=snap.node,
                    status=STATUS_FAIL,
                    summary=f"Podman CDI GPU spec '{cfg.cdi_gpu_device}' not found under /etc/cdi or /var/run/cdi",
                    details=cdi_details,
                    remediation=(
                        "Install nvidia-container-toolkit and generate a CDI spec: "
                        "`sudo nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml` "
                        "(or pass `--cdi-device <kind>=<name>` matching your host CDI spec)."
                    ),
                )
            )
        else:
            spec_ver = parse_version_tuple(chosen_spec.get("cdi_version", ""))
            # Catch Ubuntu 24.04 Podman 4.9.x vs NVIDIA CTK CDI 0.7.0+ incompatibility
            if rt_ver is not None and rt_ver < (5, 0, 0) and spec_ver is not None and spec_ver >= (0, 7, 0):
                results.append(
                    CheckResult(
                        id="runtime.gpu_cdi",
                        node=snap.node,
                        status=STATUS_FAIL,
                        summary=(
                            f"Podman {snap.runtime_version} cannot parse CDI v{chosen_spec['cdi_version']} "
                            f"in {chosen_spec['path']} (Podman 4.9.x requires CDI <= 0.6.0)"
                        ),
                        details=cdi_details,
                        remediation=(
                            "Either upgrade Podman to >= 5.0, keep a CDI 0.6.0-compatible spec on disk "
                            "and point `--cdi-device` at it, or switch to `--runtime docker`."
                        ),
                    )
                )
            else:
                results.append(
                    CheckResult(
                        id="runtime.gpu_cdi",
                        node=snap.node,
                        status=STATUS_PASS,
                        summary=(
                            f"Podman CDI ready ({cfg.cdi_gpu_device}, "
                            f"cdiVersion={chosen_spec.get('cdi_version') or '?'}, "
                            f"nvidia-ctk={snap.nvidia_ctk_version or 'n/a'})"
                        ),
                        details=cdi_details,
                    )
                )
    else:
        has_nv_rt = "nvidia" in snap.runtime_info_text.lower()
        if not has_nv_rt and not snap.nvidia_ctk_version:
            results.append(
                CheckResult(
                    id="runtime.gpu_cdi",
                    node=snap.node,
                    status=STATUS_FAIL,
                    summary="Docker NVIDIA runtime / nvidia-container-toolkit not detected",
                    details=cdi_details,
                    remediation=(
                        "Install nvidia-container-toolkit and run: "
                        "`sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker`."
                    ),
                )
            )
        elif not has_nv_rt:
            results.append(
                CheckResult(
                    id="runtime.gpu_cdi",
                    node=snap.node,
                    status=STATUS_WARN,
                    summary=f"nvidia-ctk present ({snap.nvidia_ctk_version}) but 'nvidia' runtime not seen in `docker info`",
                    details=cdi_details,
                    remediation="Run `sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker`.",
                )
            )
        else:
            results.append(
                CheckResult(
                    id="runtime.gpu_cdi",
                    node=snap.node,
                    status=STATUS_PASS,
                    summary=f"Docker NVIDIA Container Toolkit ready ({snap.nvidia_ctk_version or 'runtime=nvidia'})",
                    details=cdi_details,
                )
            )

    # 3. Engine container image deployment-readiness check (non-blocking WARN if pre-build, P0-01)
    if snap.engine_image_present is not None:
        img_name = snap.engine_image_name or cfg.image
        img_details = {"image": img_name, "present": snap.engine_image_present, "flavor": flavor}
        if snap.engine_image_present:
            results.append(
                CheckResult(
                    id="runtime.engine_image",
                    node=snap.node,
                    status=STATUS_PASS,
                    summary=f"Engine image present: {img_name}",
                    details=img_details,
                )
            )
        else:
            if snap.node == "worker" and head_image_present is True:
                hint = (
                    "Image is present on head but missing on worker; stream it now with: "
                    "`./scripts/spark-setup build-engine --push-only`"
                )
            else:
                hint = (
                    "Build on head and stream to worker before `start`: "
                    "`./scripts/spark-setup build-engine` (use `--local-only` to skip worker push)"
                )
            results.append(
                CheckResult(
                    id="runtime.engine_image",
                    node=snap.node,
                    status=STATUS_WARN,
                    summary=f"Engine image '{img_name}' not found in {snap.node} {flavor} store (deployment readiness)",
                    details=img_details,
                    remediation=hint,
                )
            )

    # 4. RLIMIT_MEMLOCK check (critical for rootless Podman + RDMA/NCCL; catches Tailscale SSH 8 MiB trap)
    ml = snap.memlock_hard_kib.strip().lower()
    if ml == "unlimited":
        results.append(
            CheckResult(
                id="runtime.memlock",
                node=snap.node,
                status=STATUS_PASS,
                summary="Hard RLIMIT_MEMLOCK is unlimited (RDMA/NCCL ready)",
                details={"memlock_hard": "unlimited"},
            )
        )
    elif ml.isdigit() and int(ml) >= 64 * 1024 * 1024:
        results.append(
            CheckResult(
                id="runtime.memlock",
                node=snap.node,
                status=STATUS_WARN,
                summary=f"Hard RLIMIT_MEMLOCK is {int(ml) // 1024} MiB (prefer unlimited for RoCEv2 RDMA)",
                details={"memlock_hard_kib": int(ml)},
                remediation="Set `* hard memlock unlimited` in /etc/security/limits.d/99-rdma.conf or use systemd LimitMEMLOCK=infinity.",
            )
        )
    else:
        results.append(
            CheckResult(
                id="runtime.memlock",
                node=snap.node,
                status=STATUS_FAIL,
                summary=f"Hard RLIMIT_MEMLOCK too low ({snap.memlock_hard_kib or 'unknown'} KiB — RDMA/NCCL will fail)",
                details={"memlock_hard": snap.memlock_hard_kib or None},
                remediation=(
                    "Launch from OpenSSH (not Tailscale SSH, which caps memlock at 8 MiB) or a systemd unit "
                    "with `LimitMEMLOCK=infinity`, and configure `/etc/security/limits.d/99-rdma.conf`."
                ),
            )
        )

    return results


def _check_roce_network(snap: NodeSnapshot, cfg: ClusterConfig, *, expected_ip: str) -> list[CheckResult]:
    results: list[CheckResult] = []
    wanted_hcas = cfg.rdma_hca_list

    # 1. Dual-rail ConnectX-7 HCA check + /dev/infiniband
    missing_hcas = [h for h in wanted_hcas if h not in snap.hcas]
    bad_ports: list[str] = []
    slow_rails: list[str] = []
    hca_summary_parts: list[str] = []
    for h in wanted_hcas:
        info = snap.hcas.get(h)
        if info is None:
            continue
        if "ACTIVE" not in info.state.upper():
            bad_ports.append(f"{h} state={info.state or 'unknown'}")
        if info.link_layer and info.link_layer.lower() != "ethernet":
            bad_ports.append(f"{h} link_layer={info.link_layer} (expected Ethernet/RoCEv2)")
        rate_gbps = parse_rate_gbps(info.rate)
        if rate_gbps is not None and rate_gbps < MIN_ROCE_RATE_GBPS:
            slow_rails.append(f"{h}={rate_gbps:.0f} Gb/s")
        hca_summary_parts.append(f"{h}({info.rate or info.state})")

    hca_details = {
        "configured_hcas": wanted_hcas,
        "discovered_hcas": snap.discovered_hcas,
        "infiniband_dev_accessible": snap.infiniband_dev_accessible,
        "ports": {k: asdict(v) for k, v in snap.hcas.items()},
    }
    if missing_hcas or bad_ports or not snap.infiniband_dev_accessible:
        reasons = []
        if missing_hcas:
            reasons.append(f"missing HCA(s): {', '.join(missing_hcas)}")
        if bad_ports:
            reasons.append("; ".join(bad_ports))
        if not snap.infiniband_dev_accessible:
            reasons.append("/dev/infiniband/uverbs* missing or unreadable")
        results.append(
            CheckResult(
                id="network.roce_hcas",
                node=snap.node,
                status=STATUS_FAIL,
                summary=f"RoCEv2 HCA check failed ({'; '.join(reasons)})",
                details=hca_details,
                remediation=(
                    f"Verify ConnectX-7 QSFP DAC cable is seated (cold-reseat with both Sparks powered off if degraded), "
                    f"discovered HCAs: {', '.join(snap.discovered_hcas) or 'none'}. Pass `--rdma-hcas` to match host HCAs."
                ),
            )
        )
    elif slow_rails:
        results.append(
            CheckResult(
                id="network.roce_hcas",
                node=snap.node,
                status=STATUS_FAIL,
                summary=f"Degraded ConnectX-7 link speed: {', '.join(slow_rails)} (< {MIN_ROCE_RATE_GBPS:.0f} Gb/s/rail)",
                details=hca_details,
                remediation=(
                    "Hot-plugging the 200G QSFP DAC can wedge ConnectX-7 at ~13 Gb/s. "
                    "Power-cycle or reboot both Sparks together after reseating the QSFP cable."
                ),
            )
        )
    elif len(wanted_hcas) < 2:
        results.append(
            CheckResult(
                id="network.roce_hcas",
                node=snap.node,
                status=STATUS_WARN,
                summary=f"Single RoCE rail configured: {', '.join(hca_summary_parts)} (dual-rail 200 GbE recommended)",
                details=hca_details,
                remediation="Configure both ConnectX-7 dual-rail HCAs (e.g. `rocep1s0f1,roceP2p1s0f1`).",
            )
        )
    else:
        results.append(
            CheckResult(
                id="network.roce_hcas",
                node=snap.node,
                status=STATUS_PASS,
                summary=f"Dual-rail ConnectX-7 RoCEv2 ACTIVE: {', '.join(hca_summary_parts)}",
                details=hca_details,
            )
        )

    # 2. GID 3 (RoCEv2 IPv4) check
    gid_bad: list[str] = []
    gid_ok: list[str] = []
    for h in wanted_hcas:
        info = snap.hcas.get(h)
        if info is None:
            gid_bad.append(f"{h}: missing")
            continue
        gv = info.gid_value.strip()
        gt = info.gid_type.strip()
        if not gv or gv == _ZERO_GID:
            gid_bad.append(f"{h}: GID {cfg.rdma_gid_index} is empty/zero")
        elif gt and "roce v2" not in gt.lower():
            gid_bad.append(f"{h}: GID {cfg.rdma_gid_index} type={gt!r} (expected RoCE v2)")
        else:
            gid_ok.append(f"{h}({gt or 'RoCE v2'})")

    if gid_bad:
        results.append(
            CheckResult(
                id="network.roce_gid3",
                node=snap.node,
                status=STATUS_FAIL,
                summary=f"RoCEv2 GID {cfg.rdma_gid_index} invalid: {'; '.join(gid_bad)}",
                details={"gid_index": cfg.rdma_gid_index, "failures": gid_bad},
                remediation=(
                    f"Ensure IPv4 is assigned on {cfg.socket_ifname} so ConnectX-7 populates GID {cfg.rdma_gid_index} "
                    f"(verify with `show_gids` or `/sys/class/infiniband/*/ports/1/gids/{cfg.rdma_gid_index}`)."
                ),
            )
        )
    else:
        results.append(
            CheckResult(
                id="network.roce_gid3",
                node=snap.node,
                status=STATUS_PASS,
                summary=f"RoCEv2 GID {cfg.rdma_gid_index} verified on {', '.join(gid_ok)}",
                details={"gid_index": cfg.rdma_gid_index, "hcas": gid_ok},
            )
        )

    # 3. RoCE network interface & MTU check
    iface_details = {
        "interface": cfg.socket_ifname,
        "operstate": snap.roce_iface_operstate or None,
        "ipv4s": snap.roce_iface_ipv4s,
        "expected_ip": expected_ip,
        "mtu": snap.roce_iface_mtu,
    }
    if not snap.roce_iface_operstate:
        results.append(
            CheckResult(
                id="network.roce_iface",
                node=snap.node,
                status=STATUS_FAIL,
                summary=f"RoCE interface '{cfg.socket_ifname}' not found",
                details=iface_details,
                remediation="Check `ip -br addr` and pass `--socket-ifname <iface>` matching your 200G QSFP interface.",
            )
        )
    elif snap.roce_iface_operstate.lower() != "up":
        results.append(
            CheckResult(
                id="network.roce_iface",
                node=snap.node,
                status=STATUS_FAIL,
                summary=f"RoCE interface '{cfg.socket_ifname}' is {snap.roce_iface_operstate} (expected up)",
                details=iface_details,
                remediation=f"Bring up the QSFP interface (`sudo ip link set {cfg.socket_ifname} up`) and verify link cable.",
            )
        )
    elif expected_ip and expected_ip not in snap.roce_iface_ipv4s:
        results.append(
            CheckResult(
                id="network.roce_iface",
                node=snap.node,
                status=STATUS_FAIL,
                summary=(
                    f"Interface '{cfg.socket_ifname}' has IPv4 {snap.roce_iface_ipv4s or ['none']}, "
                    f"expected {expected_ip}"
                ),
                details=iface_details,
                remediation=(
                    f"Configure static IPv4 {expected_ip}/24 on {cfg.socket_ifname} or update "
                    "MASTER_ADDR / WORKER_ADDR in scripts/config.env."
                ),
            )
        )
    elif snap.roce_iface_mtu is not None and snap.roce_iface_mtu < RECOMMENDED_MTU:
        results.append(
            CheckResult(
                id="network.roce_iface",
                node=snap.node,
                status=STATUS_WARN,
                summary=(
                    f"{cfg.socket_ifname} UP ({expected_ip}), MTU={snap.roce_iface_mtu} "
                    f"(recommend >= {RECOMMENDED_MTU}, certified 4200 for 200G RoCEv2)"
                ),
                details=iface_details,
                remediation="Raise MTU to 4096/4200 on both Sparks' RoCE links (confirm with user before mutating network).",
            )
        )
    else:
        results.append(
            CheckResult(
                id="network.roce_iface",
                node=snap.node,
                status=STATUS_PASS,
                summary=f"{cfg.socket_ifname} UP ({expected_ip}, MTU={snap.roce_iface_mtu or '?'})",
                details=iface_details,
            )
        )

    return results


def _check_storage(snap: NodeSnapshot, cfg: ClusterConfig) -> CheckResult:
    check_id = "storage.nvme_worker" if snap.node == "worker" else "storage.nvme_head"
    min_free_guard = float(cfg.spill_min_free_gib) if (cfg.nvme_spill_gib > 0 and cfg.spill_min_free_gib is not None) else 0.0
    required_gib = round(
        WEIGHTS_FOOTPRINT_GIB + ENGRAM_FOOTPRINT_GIB + float(cfg.nvme_spill_gib) + STORAGE_HEADROOM_GIB,
        1,
    )
    if snap.storage is None or snap.storage.avail_gib is None:
        return CheckResult(
            id=check_id,
            node=snap.node,
            status=STATUS_FAIL,
            summary="Could not determine NVMe free space",
            details={"required_gib": required_gib},
            remediation="Ensure model storage paths exist or parent mount is readable.",
        )

    avail = snap.storage.avail_gib
    staged = snap.storage.staged_gib
    effective = round(avail + staged, 1)
    details = {
        "mount_probe_path": snap.storage.target_path,
        "avail_gib": avail,
        "already_staged_gib": staged,
        "effective_budget_gib": effective,
        "required_gib": required_gib,
        "spill_min_free_gib": cfg.spill_min_free_gib,
        "breakdown_gib": {
            "weights_and_rank_cache": WEIGHTS_FOOTPRINT_GIB,
            "engram_shards_47_48": ENGRAM_FOOTPRINT_GIB,
            "nvme_spill": cfg.nvme_spill_gib,
            "headroom": STORAGE_HEADROOM_GIB,
        },
    }
    if avail < STORAGE_HEADROOM_GIB:
        return CheckResult(
            id=check_id,
            node=snap.node,
            status=STATUS_FAIL,
            summary=f"Only {avail:.1f} GiB free on {snap.storage.target_path} (< {STORAGE_HEADROOM_GIB:.0f} GiB minimum headroom)",
            details=details,
            remediation="Free NVMe space before staging weights or enabling NVMe spill.",
        )
    if effective < required_gib:
        return CheckResult(
            id=check_id,
            node=snap.node,
            status=STATUS_FAIL,
            summary=(
                f"Insufficient NVMe space on {snap.storage.target_path}: "
                f"{avail:.1f} GiB free + {staged:.1f} GiB staged = {effective:.1f} GiB < {required_gib:.1f} GiB required"
            ),
            details=details,
            remediation=(
                f"Need ~{required_gib:.0f} GiB total (~90 GiB rank weights/cache/overlay/kit + 189.1 GiB Engram shards 47-48 + "
                f"{cfg.nvme_spill_gib} GiB NVMe spill + 20 GiB headroom). Free disk space or reduce `--spill-gib`."
            ),
        )
    if min_free_guard > 0 and avail < min_free_guard:
        return CheckResult(
            id=check_id,
            node=snap.node,
            status=STATUS_WARN,
            summary=(
                f"NVMe free space ({avail:.1f} GiB) is below configured SPILL_MIN_FREE_GIB={min_free_guard:.0f} GiB "
                f"(spill tier will throttle/evict immediately)"
            ),
            details=details,
            remediation="Free disk space or lower `--spill-min-free-gib` / `--spill-gib`.",
        )
    return CheckResult(
        id=check_id,
        node=snap.node,
        status=STATUS_PASS,
        summary=(
            f"NVMe OK on {snap.storage.target_path}: {avail:.1f} GiB free "
            f"(+{staged:.1f} GiB staged vs {required_gib:.0f} GiB required)"
        ),
        details=details,
    )


def _check_cluster_parity_and_clocks(
    head: NodeSnapshot,
    worker: NodeSnapshot | None,
) -> tuple[list[CheckResult], list[DriftItem]]:
    results: list[CheckResult] = []
    parity_drift: list[DriftItem] = []

    if worker is not None:
        mismatches: list[str] = []
        h_os = head.dgx_release.get("DGX_OTA_VERSION") or head.dgx_release.get("DGX_SWBUILD_VERSION") or ""
        w_os = worker.dgx_release.get("DGX_OTA_VERSION") or worker.dgx_release.get("DGX_SWBUILD_VERSION") or ""
        if h_os and w_os and h_os != w_os:
            mismatches.append(f"DGX OS head={h_os} vs worker={w_os}")
        if head.kernel and worker.kernel and head.kernel != worker.kernel:
            mismatches.append(f"kernel head={head.kernel} vs worker={worker.kernel}")
        if head.driver_version and worker.driver_version and head.driver_version != worker.driver_version:
            mismatches.append(f"driver head={head.driver_version} vs worker={worker.driver_version}")
        if head.cuda_version and worker.cuda_version and head.cuda_version != worker.cuda_version:
            mismatches.append(f"CUDA head={head.cuda_version} vs worker={worker.cuda_version}")
        if head.runtime_flavor != worker.runtime_flavor:
            mismatches.append(f"runtime head={head.runtime_flavor} vs worker={worker.runtime_flavor}")

        parity_details = {
            "head": {
                "dgx_os": h_os,
                "kernel": head.kernel,
                "driver": head.driver_version,
                "cuda": head.cuda_version,
                "runtime": head.runtime_flavor,
                "runtime_version": head.runtime_version,
            },
            "worker": {
                "dgx_os": w_os,
                "kernel": worker.kernel,
                "driver": worker.driver_version,
                "cuda": worker.cuda_version,
                "runtime": worker.runtime_flavor,
                "runtime_version": worker.runtime_version,
            },
            "mismatches": mismatches,
        }
        if mismatches:
            results.append(
                CheckResult(
                    id="cluster.version_parity",
                    node="cluster",
                    status=STATUS_WARN,
                    summary=f"Head/worker software skew: {'; '.join(mismatches)}",
                    details=parity_details,
                    remediation="Keep both DGX Sparks on the exact same DGX OS, kernel, NVIDIA driver, and container runtime.",
                )
            )
            parity_drift.append(
                DriftItem(
                    field="cluster.parity",
                    node="cluster",
                    status=DRIFT_WARN,
                    observed=mismatches,
                    certified="identical head & worker OS/kernel/driver/runtime",
                    summary=f"Head/worker skew: {'; '.join(mismatches)}",
                    remediation="Align DGX OS, kernel, driver, and container runtime across both Sparks.",
                )
            )
        else:
            results.append(
                CheckResult(
                    id="cluster.version_parity",
                    node="cluster",
                    status=STATUS_PASS,
                    summary=f"Head & worker versions matched (driver {head.driver_version or '?'}, kernel {head.kernel or '?'}, runtime {head.runtime_flavor})",
                    details=parity_details,
                )
            )
            parity_drift.append(
                DriftItem(
                    field="cluster.parity",
                    node="cluster",
                    status=DRIFT_MATCH,
                    observed="matched",
                    certified="identical head & worker OS/kernel/driver/runtime",
                    summary="Head and worker OS, kernel, driver, and runtime match",
                )
            )

    # Matched GPU clocks check
    h_cur, h_max = head.gpu_clock_current_mhz, head.gpu_clock_max_mhz
    if worker is None:
        clk_details = {"head_current_mhz": h_cur, "head_max_mhz": h_max, "head_pstate": head.gpu_pstate}
        if h_cur is None and h_max is None:
            results.append(
                CheckResult(
                    id="cluster.gpu_clocks",
                    node="head",
                    status=STATUS_WARN,
                    summary="Could not read GPU clocks via nvidia-smi",
                    details=clk_details,
                    remediation="Ensure both Sparks use matched GPU clock caps (`sudo nvidia-smi -lgc 0,2200`).",
                )
            )
        else:
            results.append(
                CheckResult(
                    id="cluster.gpu_clocks",
                    node="head",
                    status=STATUS_INFO,
                    summary=f"Head SM clock: cur={h_cur or '?'} MHz, max={h_max or '?'} MHz (worker skipped)",
                    details=clk_details,
                    remediation="Verify both Sparks share the same lock (`sudo nvidia-smi -lgc 0,2200` on both nodes).",
                )
            )
    else:
        w_cur, w_max = worker.gpu_clock_current_mhz, worker.gpu_clock_max_mhz
        clk_details = {
            "head_current_mhz": h_cur,
            "head_max_mhz": h_max,
            "worker_current_mhz": w_cur,
            "worker_max_mhz": w_max,
        }
        if h_max is None or w_max is None:
            results.append(
                CheckResult(
                    id="cluster.gpu_clocks",
                    node="cluster",
                    status=STATUS_WARN,
                    summary="Could not read SM clocks on both Sparks",
                    details=clk_details,
                    remediation="Confirm `nvidia-smi` clock readings and align both Sparks (`sudo nvidia-smi -lgc 0,2200`).",
                )
            )
        else:
            # Compare max SM clock cap first; if both are in active P0, also compare current SM clocks
            max_delta = abs(h_max - w_max)
            cur_delta = abs(h_cur - w_cur) if (h_cur is not None and w_cur is not None) else 0
            both_p0 = head.gpu_pstate == "P0" and worker.gpu_pstate == "P0"
            if max_delta > MAX_CLOCK_DELTA_MHZ or (both_p0 and cur_delta > MAX_CLOCK_DELTA_MHZ):
                results.append(
                    CheckResult(
                        id="cluster.gpu_clocks",
                        node="cluster",
                        status=STATUS_WARN,
                        summary=(
                            f"GPU clock mismatch: head cur={h_cur}/max={h_max} MHz vs "
                            f"worker cur={w_cur}/max={w_max} MHz (delta > {MAX_CLOCK_DELTA_MHZ} MHz)"
                        ),
                        details=clk_details,
                        remediation=(
                            "Match GPU clock caps on BOTH Sparks (confirm with user first; volatile across reboots): "
                            "`sudo nvidia-smi -lgc 0,2200` on both head and worker (or `-rgc` to unlock both)."
                        ),
                    )
                )
            else:
                results.append(
                    CheckResult(
                        id="cluster.gpu_clocks",
                        node="cluster",
                        status=STATUS_PASS,
                        summary=f"GPU clocks matched: head {h_cur}/{h_max} MHz, worker {w_cur}/{w_max} MHz",
                        details=clk_details,
                    )
                )

    return results, parity_drift


def _select_matched_cdi_spec(snap: NodeSnapshot, cfg: ClusterConfig) -> dict[str, Any] | None:
    """Select the active matching CDI spec for cfg.cdi_gpu_device (preferring <=0.6.0 on Podman <5)."""
    want_kind, _, want_name = cfg.cdi_gpu_device.partition("=")
    matched_specs = [
        s
        for s in snap.cdi_specs
        if s.get("kind") == want_kind and (not want_name or want_name in s.get("devices", []))
    ]
    if not matched_specs:
        return None
    rt_ver = parse_version_tuple(snap.runtime_version)
    if snap.runtime_flavor == "podman" and rt_ver is not None and rt_ver < (5, 0, 0):
        for spec in matched_specs:
            sv = parse_version_tuple(spec.get("cdi_version", ""))
            if sv is None or sv < (0, 7, 0):
                return spec
    return matched_specs[0]


def _snapshot_to_observed_dict(snap: NodeSnapshot, cfg: ClusterConfig) -> dict[str, Any]:
    """Translate a NodeSnapshot + ClusterConfig into the manifest comparison input dict."""
    dgx_ver = (
        snap.dgx_release.get("DGX_OTA_VERSION")
        or snap.dgx_release.get("DGX_SWBUILD_VERSION")
        or snap.dgx_release.get("DGX_RELEASE")
        or ""
    )
    cdi_ver = ""
    if snap.cdi_specs:
        chosen = _select_matched_cdi_spec(snap, cfg) or snap.cdi_specs[0]
        cdi_ver = str(chosen.get("cdi_version") or "")

    active_rails: int | None = None
    if snap.hcas:
        active_rails = sum(
            1
            for h in cfg.rdma_hca_list
            if h in snap.hcas
            and "ACTIVE" in snap.hcas[h].state.upper()
            and (not snap.hcas[h].link_layer or snap.hcas[h].link_layer.lower() == "ethernet")
        )

    return {
        "os_pretty": snap.os_release.get("PRETTY_NAME", ""),
        "dgx_os_version": dgx_ver,
        "kernel": snap.kernel,
        "driver_version": snap.driver_version,
        "cuda_version": snap.cuda_version,
        "gpu_clock_current_mhz": snap.gpu_clock_current_mhz,
        "gpu_clock_max_mhz": snap.gpu_clock_max_mhz,
        "gpu_pstate": snap.gpu_pstate,
        "systemd_default_target": snap.systemd_default_target,
        "active_display_managers": list(snap.active_display_managers),
        "runtime_flavor": snap.runtime_flavor,
        "runtime_version": snap.runtime_version,
        "cdi_version": cdi_ver,
        "memlock_hard_kib": snap.memlock_hard_kib,
        "roce_active_rails": active_rails,
        "roce_iface_mtu": snap.roce_iface_mtu,
        "rdma_gid_index": cfg.rdma_gid_index,
        "python_version": snap.python_version,
        "huggingface_hub_version": snap.huggingface_hub_version,
    }


def evaluate_doctor(
    cfg: ClusterConfig,
    head: NodeSnapshot,
    *,
    worker: NodeSnapshot | None = None,
    ssh_probe: SshProbeResult | None = None,
    peer_ping: tuple[bool, str] | None = None,
    port_probe: PortProbeResult | None = None,
    strict: bool = False,
    require_carveout: bool = False,
    skip_worker: bool = False,
    repo_root: Path | None = None,
    manifest: CertifiedEnvironmentManifest | None = None,
) -> DoctorReport:
    """Pure deterministic evaluation of all doctor checks and certified-baseline drift."""
    active_manifest = manifest if manifest is not None else load_manifest(repo_root=repo_root)
    checks: list[CheckResult] = []

    # Config-level readiness checks
    checks.append(_check_env_profile(cfg, repo_root=repo_root))

    # Head host & runtime & network & storage
    checks.append(_check_dgx_os(head))
    checks.append(_check_driver_cuda(head))
    py_head = _check_python_tooling(head)
    if py_head is not None:
        checks.append(py_head)
    checks.extend(_check_headless_and_memory(head, require_carveout=require_carveout))
    checks.extend(_check_runtime_and_cdi(head, cfg))
    checks.extend(_check_roce_network(head, cfg, expected_ip=cfg.master_addr))
    checks.append(_check_storage(head, cfg))

    # Port availability on head
    if port_probe is not None:
        if port_probe.available:
            checks.append(
                CheckResult(
                    id="network.port_available",
                    node="head",
                    status=STATUS_PASS,
                    summary=f"Serving port {port_probe.host}:{port_probe.port} is free",
                    details=asdict(port_probe),
                )
            )
        elif port_probe.health_ok:
            checks.append(
                CheckResult(
                    id="network.port_available",
                    node="head",
                    status=STATUS_WARN,
                    summary=f"Port {port_probe.host}:{port_probe.port} already serving an active /health endpoint",
                    details=asdict(port_probe),
                    remediation=(
                        "An inference server is already live on this port. Do NOT stop or restart it without "
                        "explicit user confirmation; use a different `--port` if testing side-by-side."
                    ),
                )
            )
        else:
            checks.append(
                CheckResult(
                    id="network.port_available",
                    node="head",
                    status=STATUS_FAIL,
                    summary=f"Port {port_probe.host}:{port_probe.port} is in use ({port_probe.detail})",
                    details=asdict(port_probe),
                    remediation=f"Check `ss -tlnp sport = :{port_probe.port}` and either free port {port_probe.port} or configure a different PORT.",
                )
            )

    # Peer RoCE IPv4 reachability
    if not skip_worker and peer_ping is not None:
        ok, detail = peer_ping
        if ok:
            checks.append(
                CheckResult(
                    id="network.peer_reachability",
                    node="cluster",
                    status=STATUS_PASS,
                    summary=f"Worker RoCE IPv4 {cfg.worker_addr} reachable ({detail})",
                    details={"peer_ip": cfg.worker_addr, "detail": detail},
                )
            )
        else:
            checks.append(
                CheckResult(
                    id="network.peer_reachability",
                    node="cluster",
                    status=STATUS_FAIL,
                    summary=f"Worker RoCE IPv4 {cfg.worker_addr} unreachable ({detail})",
                    details={"peer_ip": cfg.worker_addr, "detail": detail},
                    remediation=(
                        f"Verify QSFP DAC link and static IPv4s ({cfg.master_addr} <-> {cfg.worker_addr}) "
                        f"on {cfg.socket_ifname}."
                    ),
                )
            )

    # Passwordless shell-agnostic SSH check
    if skip_worker:
        checks.append(
            CheckResult(
                id="ssh.worker_shell_agnostic",
                node="cluster",
                status=STATUS_SKIP,
                summary="Worker checks skipped (--skip-worker)",
                details={"worker": cfg.worker},
            )
        )
    elif ssh_probe is not None:
        if ssh_probe.ok and ssh_probe.sentinel_matched:
            checks.append(
                CheckResult(
                    id="ssh.worker_shell_agnostic",
                    node="cluster",
                    status=STATUS_PASS,
                    summary=(
                        f"Passwordless SSH to {ssh_probe.worker} OK "
                        f"(worker login shell={ssh_probe.login_shell}; shell-agnostic POSIX quoting verified)"
                    ),
                    details=asdict(ssh_probe),
                )
            )
        elif ssh_probe.ok:
            checks.append(
                CheckResult(
                    id="ssh.worker_shell_agnostic",
                    node="cluster",
                    status=STATUS_FAIL,
                    summary=f"SSH connected to {ssh_probe.worker} but shell-agnostic quoting probe failed ({ssh_probe.error})",
                    details=asdict(ssh_probe),
                    remediation="Ensure /bin/sh exists on worker and login shell startup scripts do not print banners to stdout.",
                )
            )
        else:
            checks.append(
                CheckResult(
                    id="ssh.worker_shell_agnostic",
                    node="cluster",
                    status=STATUS_FAIL,
                    summary=f"Passwordless SSH to {ssh_probe.worker} failed: {ssh_probe.error}",
                    details=asdict(ssh_probe),
                    remediation=(
                        f"Verify SSH key auth without passphrase prompt: `ssh -o BatchMode=yes {ssh_probe.worker} true`. "
                        "Install your key with `ssh-copy-id` (only after user confirmation)."
                    ),
                )
            )

    # Worker node checks (when worker snapshot collected)
    if worker is not None:
        checks.append(_check_dgx_os(worker))
        checks.append(_check_driver_cuda(worker))
        py_worker = _check_python_tooling(worker)
        if py_worker is not None:
            checks.append(py_worker)
        checks.extend(_check_headless_and_memory(worker, require_carveout=require_carveout))
        checks.extend(_check_runtime_and_cdi(worker, cfg, head_image_present=head.engine_image_present))
        checks.extend(_check_roce_network(worker, cfg, expected_ip=cfg.worker_addr))
        checks.append(_check_storage(worker, cfg))

    # Cluster-wide parity & GPU clocks
    parity_checks, parity_drift = _check_cluster_parity_and_clocks(head, worker)
    checks.extend(parity_checks)

    # Non-blocking certified-baseline drift comparison
    drift_items: list[DriftItem] = []
    drift_items.extend(compare_node_to_baseline(_snapshot_to_observed_dict(head, cfg), active_manifest, node="head"))
    if worker is not None:
        drift_items.extend(
            compare_node_to_baseline(_snapshot_to_observed_dict(worker, cfg), active_manifest, node="worker")
        )
    drift_items.extend(parity_drift)
    drift_summary = summarize_drift(drift_items)

    warn_drifts = [item for item in drift_items if item.status == DRIFT_WARN]
    info_drifts = [item for item in drift_items if item.status == DRIFT_INFO]
    if warn_drifts:
        warn_names = ", ".join(f"{it.node}:{it.field}" for it in warn_drifts[:6])
        more = f" (+{len(warn_drifts) - 6} more)" if len(warn_drifts) > 6 else ""
        checks.append(
            CheckResult(
                id="cluster.certified_baseline",
                node="cluster",
                status=STATUS_WARN,
                summary=(
                    f"Non-blocking drift vs certified {active_manifest.release_id}: "
                    f"{len(warn_drifts)} WARN, {len(info_drifts)} INFO ({warn_names}{more})"
                ),
                details={
                    "release_id": active_manifest.release_id,
                    "certified_date": active_manifest.certified_date,
                    "counts": drift_summary["counts"],
                    "drifted_fields": drift_summary["drifted_fields"],
                },
                remediation="Review the Certified Baseline Drift section (or `--json` `.drift.items`) for non-blocking tuning hints.",
            )
        )
    elif info_drifts:
        info_names = ", ".join(f"{it.node}:{it.field}" for it in info_drifts[:6])
        more = f" (+{len(info_drifts) - 6} more)" if len(info_drifts) > 6 else ""
        checks.append(
            CheckResult(
                id="cluster.certified_baseline",
                node="cluster",
                status=STATUS_INFO,
                summary=(
                    f"Certified baseline {active_manifest.release_id}: 0 WARN, "
                    f"{len(info_drifts)} INFO note(s) ({info_names}{more})"
                ),
                details={
                    "release_id": active_manifest.release_id,
                    "certified_date": active_manifest.certified_date,
                    "counts": drift_summary["counts"],
                    "drifted_fields": drift_summary["drifted_fields"],
                },
            )
        )
    else:
        checks.append(
            CheckResult(
                id="cluster.certified_baseline",
                node="cluster",
                status=STATUS_PASS,
                summary=f"Observed environment matches certified {active_manifest.release_id} baseline",
                details={
                    "release_id": active_manifest.release_id,
                    "certified_date": active_manifest.certified_date,
                    "counts": drift_summary["counts"],
                    "drifted_fields": [],
                },
            )
        )

    counts = {STATUS_PASS: 0, STATUS_WARN: 0, STATUS_FAIL: 0, STATUS_INFO: 0, STATUS_SKIP: 0}
    for c in checks:
        counts[c.status] = counts.get(c.status, 0) + 1

    if counts[STATUS_FAIL] > 0:
        overall = STATUS_FAIL
        exit_code = EXIT_FAIL
    elif counts[STATUS_WARN] > 0:
        overall = STATUS_WARN
        exit_code = EXIT_WARN_STRICT if strict else EXIT_OK
    else:
        overall = STATUS_PASS
        exit_code = EXIT_OK

    return DoctorReport(
        schema_version="1.0",
        runtime=head.runtime_flavor,
        overall_status=overall,
        exit_code=exit_code,
        counts=counts,
        checks=checks,
        certified_baseline=active_manifest.baseline_summary(),
        drift=drift_summary,
    )


def run_doctor(
    cfg: ClusterConfig,
    *,
    runner: CommandRunner | None = None,
    port_probe_fn: Callable[[str, int], PortProbeResult] = probe_local_port,
    strict: bool = False,
    require_carveout: bool = False,
    skip_worker: bool = False,
    repo_root: Path | None = None,
    manifest: CertifiedEnvironmentManifest | None = None,
) -> DoctorReport:
    """Execute full read-only preflight checks against local head and optional SSH worker."""
    cmd_runner = runner or SubprocessRunner()
    runtime = resolve_runtime(cfg.container_runtime, explicit_cmd=cfg.container_cmd)

    # Collect head snapshot locally via pure POSIX /bin/sh
    head_script = build_node_collector_script(cfg, runtime, is_worker=False)
    head_res = cmd_runner.run(["/bin/sh"], stdin_text=head_script, timeout=25.0)
    head_snap = parse_node_snapshot(head_res.stdout, node="head", runtime_flavor=runtime.flavor)

    port_res = port_probe_fn(cfg.host, cfg.port)

    peer_ping: tuple[bool, str] | None = None
    ssh_res: SshProbeResult | None = None
    worker_snap: NodeSnapshot | None = None

    if not skip_worker:
        peer_ping = probe_peer_ping(cmd_runner, cfg.worker_addr)
        ssh_res = probe_ssh_worker(cmd_runner, cfg.worker)
        if ssh_res.ok and ssh_res.sentinel_matched:
            # Resolve worker runtime independently on the worker node (P1-02)
            worker_script = build_node_collector_script(cfg, None, is_worker=True)
            w_res = run_remote_posix(cmd_runner, cfg.worker, worker_script, timeout=30.0)
            if w_res.returncode == 0:
                worker_snap = parse_node_snapshot(w_res.stdout, node="worker", runtime_flavor=runtime.flavor)

    return evaluate_doctor(
        cfg,
        head_snap,
        worker=worker_snap,
        ssh_probe=ssh_res,
        peer_ping=peer_ping,
        port_probe=port_res,
        strict=strict,
        require_carveout=require_carveout,
        skip_worker=skip_worker,
        repo_root=repo_root,
        manifest=manifest,
    )


def format_doctor_report(report: DoctorReport) -> str:
    """Format a DoctorReport as crisp, human-readable terminal output with drift breakdown."""
    lines = [
        f"spark-setup doctor (runtime={report.runtime}, status={report.overall_status})",
        "=" * 78,
    ]
    for chk in report.checks:
        tag = f"[{chk.status:<4}]"
        lines.append(f"{tag} ({chk.node:<7}) {chk.id}: {chk.summary}")
        if chk.remediation and chk.status in (STATUS_FAIL, STATUS_WARN, STATUS_INFO):
            lines.append(f"         hint: {chk.remediation}")

    drift_items = [
        item
        for item in report.drift.get("items", [])
        if isinstance(item, dict) and item.get("status") in (DRIFT_INFO, DRIFT_WARN)
    ]
    if drift_items:
        rel_id = report.certified_baseline.get("release_id", "certified")
        cert_date = report.certified_baseline.get("certified_date", "")
        date_suffix = f", certified {cert_date}" if cert_date else ""
        lines.append("-" * 78)
        lines.append(f"Certified Baseline Drift (non-blocking vs {rel_id}{date_suffix}):")
        for item in drift_items:
            st = str(item.get("status", DRIFT_INFO))
            node = str(item.get("node", "head"))
            fld = str(item.get("field", ""))
            obs = item.get("observed")
            cert = item.get("certified")
            lines.append(f"  [{st:<4}] ({node:<7}) {fld}: observed={obs} | certified={cert}")
            if item.get("remediation"):
                lines.append(f"           hint: {item['remediation']}")

    lines.append("-" * 78)
    c = report.counts
    lines.append(
        f"Summary: {c[STATUS_PASS]} PASS, {c[STATUS_WARN]} WARN, {c[STATUS_FAIL]} FAIL, "
        f"{c[STATUS_INFO]} INFO, {c[STATUS_SKIP]} SKIP (exit={report.exit_code})"
    )
    return "\n".join(lines)
