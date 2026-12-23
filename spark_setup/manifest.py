"""Versioned, strictly non-sensitive Certified Environment & Release Manifest module.

Deep module owning:
  - Manifest pointer resolution (`manifests/latest.json` or explicit release/path)
  - Schema & non-sensitive leak validation
  - Immutable `CertifiedEnvironmentManifest`, `FatbinSpec`, `ParameterTradeoff`, and `DriftItem` types
  - Deterministic observed-vs-certified baseline drift comparison for `doctor`, `plan`, and `wizard`
"""
from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

MANIFEST_SCHEMA_VERSION = "1.0"

DRIFT_MATCH = "MATCH"
DRIFT_INFO = "INFO"
DRIFT_WARN = "WARN"

_REQUIRED_TOP_SECTIONS = (
    "schema_version",
    "release_id",
    "certified_date",
    "model",
    "engine",
    "weights",
    "storage_budgets_gib",
    "certified_environment",
    "minimum_requirements",
    "recommended_defaults",
    "parameter_tradeoffs",
)

# Strictly non-sensitive guard: manifests must never embed private paths, tailnet names,
# private/CGNAT/LAN IPs, tokens, MAC addresses, or hardware serial fields.
_FORBIDDEN_MANIFEST_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("home-path", re.compile(r"/home/[A-Za-z0-9._-]+/")),
    ("tailnet-fqdn", re.compile(r"\.ts\.net\b", re.IGNORECASE)),
    ("cgnat-ip", re.compile(r"\b100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d+\.\d+\b")),
    ("rfc1918-ip", re.compile(r"\b(?:10\.\d+\.\d+\.\d+|192\.168\.\d+\.\d+|172\.(?:1[6-9]|2\d|3[01])\.\d+\.\d+)\b")),
    ("ula-ipv6", re.compile(r"\bfd[0-9a-f]{2}:[0-9a-f]{4}:[0-9a-f]{4}:", re.IGNORECASE)),
    ("mac-address", re.compile(r"\b(?:[0-9a-f]{2}:){5}[0-9a-f]{2}\b", re.IGNORECASE)),
    ("private-spark-host", re.compile(r"\bspark[12]\b", re.IGNORECASE)),
    ("github-token", re.compile(r"ghp_[A-Za-z0-9]{20,}")),
    ("openai-key", re.compile(r"sk-[A-Za-z0-9]{20,}")),
    ("hf-token", re.compile(r"hf_[A-Za-z0-9]{20,}")),
    ("issue-id", re.compile(r"\bGDE-\d+\b")),
)

_FORBIDDEN_MANIFEST_KEYS = frozenset(
    {
        "serial",
        "serial_number",
        "board_serial",
        "chassis_serial",
        "product_uuid",
        "machine_id",
        "mac",
        "mac_address",
        "hostname",
        "private_ip",
        "tailnet_ip",
        "username",
        "ssh_user",
        "token",
        "api_key",
    }
)


@dataclass(frozen=True)
class FatbinSpec:
    """Single audited external CUDA sm_121 fatbin entry."""

    name: str
    env_var: str | None
    role: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ParameterTradeoff:
    """Structured serving parameter recommendation and tradeoff note."""

    key: str
    env_var: str | None
    cli_flag: str | None
    default: Any
    recommended_range: str
    summary: str
    tradeoff: str
    when_to_change: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class DriftItem:
    """Single non-blocking comparison between an observed host value and certified baseline."""

    field: str
    node: str  # "head" | "worker" | "cluster"
    status: str  # "MATCH" | "INFO" | "WARN"
    observed: Any
    certified: Any
    summary: str
    remediation: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CertifiedEnvironmentManifest:
    """Validated, immutable single source of truth for release spec & certified hardware/OS baseline."""

    schema_version: str
    release_id: str
    certified_date: str
    source_path: str | None
    model: dict[str, Any]
    engine: dict[str, Any]
    weights: dict[str, Any]
    storage_budgets_gib: dict[str, float]
    certified_environment: dict[str, Any]
    minimum_requirements: dict[str, Any]
    recommended_defaults: dict[str, Any]
    parameter_tradeoffs: tuple[ParameterTradeoff, ...]
    audited_fatbins: tuple[FatbinSpec, ...]
    storage_math_note: str = ""
    cli_command: str = "./scripts/spark-setup"
    recommended_defaults_notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "schema_version": self.schema_version,
            "release_id": self.release_id,
            "certified_date": self.certified_date,
            "cli_command": self.cli_command,
            "model": dict(self.model),
            "engine": dict(self.engine),
            "weights": dict(self.weights),
            "storage_budgets_gib": dict(self.storage_budgets_gib),
            "certified_environment": dict(self.certified_environment),
            "minimum_requirements": dict(self.minimum_requirements),
            "recommended_defaults": dict(self.recommended_defaults),
            "parameter_tradeoffs": [t.to_dict() for t in self.parameter_tradeoffs],
        }
        if self.storage_math_note:
            d["storage_math_note"] = self.storage_math_note
        if self.recommended_defaults_notes:
            d["recommended_defaults_notes"] = self.recommended_defaults_notes
        return d

    def tradeoff_for(self, key: str) -> ParameterTradeoff | None:
        key_l = key.strip().lower()
        for item in self.parameter_tradeoffs:
            if item.key.lower() == key_l or (item.env_var is not None and item.env_var.lower() == key_l):
                return item
        return None

    def baseline_summary(self) -> dict[str, Any]:
        """Compact non-sensitive summary suitable for `doctor --json` and `plan --json`."""
        env = self.certified_environment
        return {
            "schema_version": self.schema_version,
            "release_id": self.release_id,
            "certified_date": self.certified_date,
            "hardware": dict(env.get("hardware", {})),
            "os": dict(env.get("os", {})),
            "gpu_stack": dict(env.get("gpu_stack", {})),
            "container_stack": dict(env.get("container_stack", {})),
            "network": dict(env.get("network", {})),
            "headless": dict(env.get("headless", {})),
            "python": dict(env.get("python", {})),
        }


def default_manifests_dir(repo_root: Path | None = None) -> Path:
    """Return the checked-in `manifests/` directory."""
    root = repo_root if repo_root is not None else Path(__file__).resolve().parent.parent
    return root / "manifests"


def resolve_manifest_path(
    manifest: str | Path | None = None,
    *,
    repo_root: Path | None = None,
) -> Path:
    """Resolve `manifests/latest.json`, a release ID, or an explicit manifest path safely."""
    manifests_dir = default_manifests_dir(repo_root)
    if manifest is None or str(manifest).strip() == "":
        latest_path = manifests_dir / "latest.json"
        if not latest_path.is_file():
            raise FileNotFoundError(f"Missing manifest pointer: {latest_path}")
        pointer = json.loads(latest_path.read_text(encoding="utf-8"))
        if not isinstance(pointer, dict) or not isinstance(pointer.get("manifest"), str):
            raise ValueError(f"Invalid manifest pointer file: {latest_path}")
        rel = pointer["manifest"].strip()
        if not rel or "/" in rel or "\\" in rel or ".." in rel:
            raise ValueError(f"Unsafe manifest pointer target {rel!r} in {latest_path}")
        resolved = (manifests_dir / rel).resolve()
        if resolved.parent != manifests_dir.resolve():
            raise ValueError(f"Manifest pointer escapes manifests directory: {rel!r}")
        if not resolved.is_file():
            raise FileNotFoundError(f"Manifest target {resolved} referenced by {latest_path} does not exist")
        return resolved

    candidate = Path(manifest)
    if candidate.is_file():
        return candidate
    if isinstance(manifest, str) and "/" not in manifest and "\\" not in manifest and ".." not in manifest:
        by_release = manifests_dir / f"certified-{manifest}.json"
        if by_release.is_file():
            return by_release
        by_name = manifests_dir / manifest
        if by_name.is_file():
            return by_name
    raise FileNotFoundError(f"Certified environment manifest not found: {manifest}")


def _scan_sensitive_content(obj: Any, path: str, errors: list[str]) -> None:
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            k_str = str(k)
            if k_str.lower() in _FORBIDDEN_MANIFEST_KEYS:
                errors.append(f"Manifest contains forbidden sensitive key {path}.{k_str}")
            _scan_sensitive_content(v, f"{path}.{k_str}" if path else k_str, errors)
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            _scan_sensitive_content(item, f"{path}[{idx}]", errors)
    elif isinstance(obj, str):
        for label, rx in _FORBIDDEN_MANIFEST_PATTERNS:
            m = rx.search(obj)
            if m is not None:
                errors.append(f"Manifest contains forbidden {label} pattern ({m.group(0)!r}) at {path}")


def validate_manifest_dict(data: Mapping[str, Any]) -> list[str]:
    """Validate manifest schema, invariants, and strict non-sensitive hygiene."""
    errors: list[str] = []
    if not isinstance(data, Mapping):
        return ["Manifest root must be a JSON object"]

    for sec in _REQUIRED_TOP_SECTIONS:
        if sec not in data:
            errors.append(f"Missing required manifest section: {sec!r}")

    if data.get("schema_version") != MANIFEST_SCHEMA_VERSION:
        errors.append(
            f"Unsupported manifest schema_version {data.get('schema_version')!r} "
            f"(expected {MANIFEST_SCHEMA_VERSION!r})"
        )

    if not isinstance(data.get("release_id"), str) or not str(data.get("release_id")).strip():
        errors.append("release_id must be a non-empty string")

    engine = data.get("engine")
    if isinstance(engine, Mapping):
        for k in ("fork_url", "fork_tag", "image_tag", "env_profile"):
            if not isinstance(engine.get(k), str) or not str(engine.get(k)).strip():
                errors.append(f"engine.{k} must be a non-empty string")
        fatbins = engine.get("audited_fatbins")
        if not isinstance(fatbins, list) or not fatbins:
            errors.append("engine.audited_fatbins must be a non-empty list")
        else:
            total = engine.get("audited_fatbins_total")
            if isinstance(total, int) and total != len(fatbins):
                errors.append(
                    f"engine.audited_fatbins_total ({total}) != len(engine.audited_fatbins) ({len(fatbins)})"
                )
            mapped = sum(1 for f in fatbins if isinstance(f, Mapping) and f.get("env_var"))
            mapped_declared = engine.get("containerfile_env_mapped_fatbins")
            if isinstance(mapped_declared, int) and mapped_declared != mapped:
                errors.append(
                    f"engine.containerfile_env_mapped_fatbins ({mapped_declared}) != mapped count ({mapped})"
                )
    else:
        errors.append("engine must be a JSON object")

    weights = data.get("weights")
    if isinstance(weights, Mapping):
        for k in ("weight_profile", "hf_weights_repo", "engram_repo", "checksum_file"):
            if not isinstance(weights.get(k), str) or not str(weights.get(k)).strip():
                errors.append(f"weights.{k} must be a non-empty string")
        if not isinstance(weights.get("engram_required_files"), list) or not weights.get("engram_required_files"):
            errors.append("weights.engram_required_files must be a non-empty list")
    else:
        errors.append("weights must be a JSON object")

    cert_env = data.get("certified_environment")
    if isinstance(cert_env, Mapping):
        for sub in ("hardware", "os", "gpu_stack", "container_stack", "network", "headless", "python"):
            if not isinstance(cert_env.get(sub), Mapping):
                errors.append(f"certified_environment.{sub} must be a JSON object")
    else:
        errors.append("certified_environment must be a JSON object")

    tradeoffs = data.get("parameter_tradeoffs")
    if not isinstance(tradeoffs, list) or not tradeoffs:
        errors.append("parameter_tradeoffs must be a non-empty list")
    else:
        for idx, item in enumerate(tradeoffs):
            if not isinstance(item, Mapping):
                errors.append(f"parameter_tradeoffs[{idx}] must be a JSON object")
                continue
            for k in ("key", "recommended_range", "summary", "tradeoff", "when_to_change"):
                if not isinstance(item.get(k), str) or not str(item.get(k)).strip():
                    errors.append(f"parameter_tradeoffs[{idx}].{k} must be a non-empty string")
            for opt_k in ("env_var", "cli_flag"):
                val = item.get(opt_k)
                if val is not None and (not isinstance(val, str) or not val.strip()):
                    errors.append(f"parameter_tradeoffs[{idx}].{opt_k} must be null or a non-empty string")

    _scan_sensitive_content(data, "", errors)
    return errors


def load_manifest(
    manifest: str | Path | None = None,
    *,
    repo_root: Path | None = None,
) -> CertifiedEnvironmentManifest:
    """Load, schema-validate, leak-check, and parse a CertifiedEnvironmentManifest."""
    path = resolve_manifest_path(manifest, repo_root=repo_root)
    raw = json.loads(path.read_text(encoding="utf-8"))
    errors = validate_manifest_dict(raw)
    if errors:
        raise ValueError(f"Invalid manifest {path}:\n- " + "\n- ".join(errors))

    fatbins = tuple(
        FatbinSpec(
            name=str(item["name"]),
            env_var=str(item["env_var"]) if item.get("env_var") else None,
            role=str(item.get("role", "")),
        )
        for item in raw["engine"]["audited_fatbins"]
    )
    tradeoffs = tuple(
        ParameterTradeoff(
            key=str(item["key"]),
            env_var=str(item["env_var"]) if item.get("env_var") is not None else None,
            cli_flag=str(item["cli_flag"]) if item.get("cli_flag") is not None else None,
            default=item.get("default"),
            recommended_range=str(item["recommended_range"]),
            summary=str(item["summary"]),
            tradeoff=str(item["tradeoff"]),
            when_to_change=str(item["when_to_change"]),
        )
        for item in raw["parameter_tradeoffs"]
    )
    return CertifiedEnvironmentManifest(
        schema_version=str(raw["schema_version"]),
        release_id=str(raw["release_id"]),
        certified_date=str(raw["certified_date"]),
        source_path=str(path),
        model=dict(raw["model"]),
        engine=dict(raw["engine"]),
        weights=dict(raw["weights"]),
        storage_budgets_gib={k: float(v) for k, v in raw["storage_budgets_gib"].items()},
        certified_environment=dict(raw["certified_environment"]),
        minimum_requirements=dict(raw["minimum_requirements"]),
        recommended_defaults=dict(raw["recommended_defaults"]),
        parameter_tradeoffs=tradeoffs,
        audited_fatbins=fatbins,
        storage_math_note=str(raw.get("storage_math_note", "")),
        cli_command=str(raw.get("cli_command", "./scripts/spark-setup")),
        recommended_defaults_notes=str(raw.get("recommended_defaults_notes", "")),
    )


def _ver_tuple(raw: Any, max_parts: int = 4) -> tuple[int, ...] | None:
    if raw is None:
        return None
    m = re.search(r"(\d+(?:\.\d+)*)", str(raw))
    if not m:
        return None
    return tuple(int(p) for p in m.group(1).split(".")[:max_parts])


def _pad_compare(a: tuple[int, ...], b: tuple[int, ...]) -> int:
    width = max(len(a), len(b))
    pa = a + (0,) * (width - len(a))
    pb = b + (0,) * (width - len(b))
    if pa < pb:
        return -1
    if pa > pb:
        return 1
    return 0


def compare_node_to_baseline(
    observed: Mapping[str, Any],
    manifest: CertifiedEnvironmentManifest,
    *,
    node: str = "head",
) -> list[DriftItem]:
    """Compare observed host facts against the certified environment baseline (always non-blocking).

    Returns a list of `DriftItem` entries with status `MATCH`, `INFO`, or `WARN`.
    Hard deployment blockers remain owned by `doctor` blocker checks; drift items give
    transparent certified-vs-observed visibility and remediation hints.
    """
    env = manifest.certified_environment
    mins = manifest.minimum_requirements
    items: list[DriftItem] = []

    # 1. OS / DGX OS version
    cert_os = env.get("os", {})
    cert_dgx = str(cert_os.get("dgx_os_version", ""))
    obs_dgx = observed.get("dgx_os_version") or ""
    if obs_dgx:
        ov, cv = _ver_tuple(obs_dgx, 3), _ver_tuple(cert_dgx, 3)
        if ov and cv:
            cmp_res = _pad_compare(ov, cv)
            if cmp_res == 0:
                items.append(DriftItem("os.dgx_os", node, DRIFT_MATCH, obs_dgx, cert_dgx, f"DGX OS matches certified {cert_dgx}"))
            elif cmp_res > 0:
                items.append(DriftItem("os.dgx_os", node, DRIFT_INFO, obs_dgx, cert_dgx, f"DGX OS {obs_dgx} is newer than certified {cert_dgx}"))
            else:
                items.append(
                    DriftItem(
                        "os.dgx_os",
                        node,
                        DRIFT_WARN,
                        obs_dgx,
                        cert_dgx,
                        f"DGX OS {obs_dgx} trails certified baseline {cert_dgx}",
                        f"Consider upgrading both Sparks together to DGX OS {cert_dgx}+.",
                    )
                )
    elif observed.get("os_pretty"):
        items.append(
            DriftItem(
                "os.dgx_os",
                node,
                DRIFT_INFO,
                observed.get("os_pretty"),
                f"{cert_os.get('distro_pretty', 'Ubuntu 24.04')} / DGX OS {cert_dgx}",
                f"DGX OS version absent; observed {observed.get('os_pretty')}",
            )
        )

    # 2. Distro
    cert_distro = str(cert_os.get("distro_pretty", ""))
    obs_distro = str(observed.get("os_pretty") or "")
    if obs_distro and cert_distro:
        if cert_os.get("distro_version", "24.04") in obs_distro:
            st = DRIFT_MATCH if obs_distro == cert_distro else DRIFT_INFO
            items.append(DriftItem("os.distro", node, st, obs_distro, cert_distro, f"OS {obs_distro} (certified {cert_distro})"))
        else:
            items.append(
                DriftItem(
                    "os.distro",
                    node,
                    DRIFT_WARN,
                    obs_distro,
                    cert_distro,
                    f"OS {obs_distro} differs from certified {cert_distro}",
                    f"Certified baseline runs {cert_distro} (DGX OS {cert_dgx}).",
                )
            )

    # 3. Kernel
    cert_kernel = str(cert_os.get("kernel", ""))
    obs_kernel = str(observed.get("kernel") or "")
    if obs_kernel and cert_kernel:
        if obs_kernel == cert_kernel:
            items.append(DriftItem("os.kernel", node, DRIFT_MATCH, obs_kernel, cert_kernel, f"Kernel matches certified {cert_kernel}"))
        else:
            okv, ckv = _ver_tuple(obs_kernel, 3), _ver_tuple(cert_kernel, 3)
            if okv and ckv and _pad_compare(okv, ckv) < 0:
                items.append(
                    DriftItem(
                        "os.kernel",
                        node,
                        DRIFT_WARN,
                        obs_kernel,
                        cert_kernel,
                        f"Kernel {obs_kernel} is older than certified {cert_kernel}",
                        "Keep both Sparks updated to the matching NVIDIA DGX kernel release.",
                    )
                )
            else:
                items.append(
                    DriftItem(
                        "os.kernel",
                        node,
                        DRIFT_INFO,
                        obs_kernel,
                        cert_kernel,
                        f"Kernel {obs_kernel} differs from certified {cert_kernel}",
                    )
                )

    # 4. NVIDIA driver & CUDA
    cert_gpu = env.get("gpu_stack", {})
    cert_drv = str(cert_gpu.get("driver_version", ""))
    obs_drv = str(observed.get("driver_version") or "")
    if obs_drv and cert_drv:
        odv, cdv = _ver_tuple(obs_drv, 3), _ver_tuple(cert_drv, 3)
        if obs_drv == cert_drv:
            items.append(DriftItem("gpu.driver", node, DRIFT_MATCH, obs_drv, cert_drv, f"NVIDIA driver matches certified {cert_drv}"))
        elif odv and cdv and _pad_compare(odv, cdv) > 0:
            items.append(DriftItem("gpu.driver", node, DRIFT_INFO, obs_drv, cert_drv, f"NVIDIA driver {obs_drv} is newer than certified {cert_drv}"))
        else:
            items.append(
                DriftItem(
                    "gpu.driver",
                    node,
                    DRIFT_WARN,
                    obs_drv,
                    cert_drv,
                    f"NVIDIA driver {obs_drv} is older than certified {cert_drv}",
                    f"Certified baseline uses NVIDIA driver {cert_drv} (minimum >= {mins.get('driver_min', '580.0.0')}).",
                )
            )

    cert_cuda = str(cert_gpu.get("cuda_version", ""))
    obs_cuda = str(observed.get("cuda_version") or "")
    if obs_cuda and cert_cuda:
        ocv, ccv = _ver_tuple(obs_cuda, 2), _ver_tuple(cert_cuda, 2)
        if ocv and ccv:
            cmp_c = _pad_compare(ocv, ccv)
            if cmp_c == 0:
                items.append(DriftItem("gpu.cuda", node, DRIFT_MATCH, obs_cuda, cert_cuda, f"CUDA matches certified {cert_cuda}"))
            elif cmp_c > 0:
                items.append(DriftItem("gpu.cuda", node, DRIFT_INFO, obs_cuda, cert_cuda, f"CUDA {obs_cuda} is newer than certified {cert_cuda}"))
            else:
                items.append(
                    DriftItem(
                        "gpu.cuda",
                        node,
                        DRIFT_WARN,
                        obs_cuda,
                        cert_cuda,
                        f"CUDA {obs_cuda} is below certified {cert_cuda} (minimum {mins.get('cuda_min', '12.8')} for sm_121)",
                        f"Upgrade NVIDIA driver/CUDA stack toward certified CUDA {cert_cuda}.",
                    )
                )

    # 5. GPU SM clock cap
    # On NVIDIA GB10, `clocks.max.sm` always reports the stock boost ceiling (~3003 MHz)
    # even when `nvidia-smi -lgc 0,2200` is active; when pstate is P0, `clocks.current.sm`
    # reflects the effective active lock (~2184-2190 MHz for a 2200 MHz cap).
    cert_cap = int(cert_gpu.get("recommended_clock_cap_mhz", 2200))
    clock_lock_cmd = str(cert_gpu.get("clock_lock_command", "sudo nvidia-smi -lgc 0,2200"))
    obs_max_clk = observed.get("gpu_clock_max_mhz")
    obs_cur_clk = observed.get("gpu_clock_current_mhz")
    obs_pstate = str(observed.get("gpu_pstate") or "").strip().upper()
    has_max = isinstance(obs_max_clk, int) and not isinstance(obs_max_clk, bool)
    has_cur = isinstance(obs_cur_clk, int) and not isinstance(obs_cur_clk, bool)
    if has_max and abs(obs_max_clk - cert_cap) <= 100:
        items.append(
            DriftItem(
                "gpu.clock_cap",
                node,
                DRIFT_MATCH,
                obs_max_clk,
                cert_cap,
                f"GPU max SM clock {obs_max_clk} MHz aligns with certified ~{cert_cap} MHz cap",
            )
        )
    elif obs_pstate == "P0" and has_cur and abs(obs_cur_clk - cert_cap) <= 100:
        ceiling_note = f" (hardware boost ceiling {obs_max_clk} MHz)" if has_max else ""
        items.append(
            DriftItem(
                "gpu.clock_cap",
                node,
                DRIFT_MATCH,
                obs_cur_clk,
                cert_cap,
                f"Active P0 SM clock {obs_cur_clk} MHz aligns with certified ~{cert_cap} MHz cap{ceiling_note}",
            )
        )
    elif obs_pstate == "P0" and has_cur:
        items.append(
            DriftItem(
                "gpu.clock_cap",
                node,
                DRIFT_INFO,
                obs_cur_clk,
                cert_cap,
                f"Active P0 SM clock {obs_cur_clk} MHz vs certified {cert_cap} MHz lock (unlocked boost raises power ~35% & thermals ~12 C)",
                f"Recommended (confirm with user; volatile across reboots): {clock_lock_cmd}",
            )
        )
    elif has_max:
        if obs_pstate and has_cur:
            summary = (
                f"GPU max SM clock {obs_max_clk} MHz (pstate={obs_pstate}, cur={obs_cur_clk} MHz) "
                f"vs certified {cert_cap} MHz lock (GB10 reports stock boost ceiling when idle)"
            )
        else:
            summary = (
                f"GPU max SM clock {obs_max_clk} MHz vs certified {cert_cap} MHz lock "
                "(unlocked boost raises power ~35% & thermals ~12 C)"
            )
        items.append(
            DriftItem(
                "gpu.clock_cap",
                node,
                DRIFT_INFO,
                obs_max_clk,
                cert_cap,
                summary,
                f"Recommended (confirm with user; volatile across reboots): {clock_lock_cmd}",
            )
        )

    # 6. Headless target / GUI / optional GB10 display-memory carveout note
    cert_headless = env.get("headless", {})
    obs_target = str(observed.get("systemd_default_target") or "")
    obs_dms = list(observed.get("active_display_managers") or [])
    carveout_remediation = (
        cert_headless.get("display_carveout_remediation")
        or cert_headless.get("spark_attic_remediation")
        or ""
    )
    if obs_dms:
        items.append(
            DriftItem(
                "host.headless",
                node,
                DRIFT_WARN,
                {"target": obs_target or "unknown", "active_display_managers": obs_dms},
                {"target": cert_headless.get("systemd_default_target", "multi-user.target"), "active_display_managers": []},
                f"Desktop GUI active ({', '.join(obs_dms)}) vs certified headless multi-user.target (~3-5 GiB UMA overhead)",
                f"Switch to headless over SSH/TTY (confirm first): {cert_headless.get('headless_command')}. {carveout_remediation}".strip(),
            )
        )
    elif obs_target and obs_target != cert_headless.get("systemd_default_target", "multi-user.target"):
        items.append(
            DriftItem(
                "host.headless",
                node,
                DRIFT_WARN,
                obs_target,
                cert_headless.get("systemd_default_target", "multi-user.target"),
                f"systemd default target is {obs_target} (certified: multi-user.target)",
                "Persist headless boot (confirm first): sudo systemctl set-default multi-user.target",
            )
        )
    elif obs_target:
        items.append(
            DriftItem(
                "host.headless",
                node,
                DRIFT_MATCH,
                obs_target,
                cert_headless.get("systemd_default_target", "multi-user.target"),
                "Headless multi-user.target with 0 active display managers matches certified baseline",
            )
        )

    # 7. Container runtime & CDI compatibility
    cert_ct = env.get("container_stack", {})
    obs_rt = str(observed.get("runtime_flavor") or "")
    obs_rt_ver = str(observed.get("runtime_version") or "")
    if obs_rt:
        if obs_rt == cert_ct.get("primary_runtime", "podman"):
            cert_pv = str(cert_ct.get("podman_version", ""))
            ov, cv = _ver_tuple(obs_rt_ver, 3), _ver_tuple(cert_pv, 3)
            st = DRIFT_MATCH if (ov and cv and _pad_compare(ov, cv) == 0) else DRIFT_INFO
            items.append(
                DriftItem(
                    "runtime.engine",
                    node,
                    st,
                    f"{obs_rt} ({obs_rt_ver or 'unknown'})",
                    f"{cert_ct.get('primary_runtime', 'podman')} {cert_pv}",
                    f"Runtime {obs_rt} ({obs_rt_ver or 'unknown'}) vs certified podman {cert_pv}",
                )
            )
        else:
            cert_dv = str(cert_ct.get("optional_docker_version", ""))
            items.append(
                DriftItem(
                    "runtime.engine",
                    node,
                    DRIFT_INFO,
                    f"{obs_rt} ({obs_rt_ver or 'unknown'})",
                    f"podman {cert_ct.get('podman_version', '')} (optional docker {cert_dv})",
                    f"Using optional {obs_rt} runtime ({obs_rt_ver or 'unknown'}); primary certified default is rootless podman",
                )
            )

    obs_cdi_ver = str(observed.get("cdi_version") or "")
    if obs_rt == "podman" and obs_cdi_ver:
        pv = _ver_tuple(obs_rt_ver, 3)
        cdv = _ver_tuple(obs_cdi_ver, 3)
        max_cdi = _ver_tuple(cert_ct.get("podman_49_max_cdi_version", "0.6.0"), 3)
        if pv and pv < (5, 0, 0) and cdv and max_cdi and _pad_compare(cdv, max_cdi) > 0:
            items.append(
                DriftItem(
                    "runtime.cdi_compat",
                    node,
                    DRIFT_WARN,
                    obs_cdi_ver,
                    f"<= {cert_ct.get('podman_49_max_cdi_version', '0.6.0')} on podman 4.9.x",
                    f"CDI spec v{obs_cdi_ver} exceeds podman 4.9.x max v{cert_ct.get('podman_49_max_cdi_version', '0.6.0')}",
                    str(cert_ct.get("cdi_compatibility_note", "")),
                )
            )
        else:
            items.append(
                DriftItem(
                    "runtime.cdi_compat",
                    node,
                    DRIFT_MATCH,
                    obs_cdi_ver,
                    f"<= {cert_ct.get('podman_49_max_cdi_version', '0.6.0')} on podman 4.9.x",
                    f"Podman CDI spec v{obs_cdi_ver} compatible with installed runtime",
                )
            )

    # 8. RLIMIT_MEMLOCK
    obs_ml = str(observed.get("memlock_hard_kib") or "").strip().lower()
    if obs_ml:
        if obs_ml == "unlimited":
            items.append(DriftItem("runtime.memlock", node, DRIFT_MATCH, "unlimited", "unlimited", "Hard memlock is unlimited"))
        else:
            items.append(
                DriftItem(
                    "runtime.memlock",
                    node,
                    DRIFT_WARN,
                    obs_ml,
                    "unlimited (container --ulimit memlock=-1)",
                    f"Hard memlock is {obs_ml} KiB (certified container uses --ulimit memlock=-1 with unlimited host limit)",
                    "Launch from OpenSSH (not Tailscale SSH) or configure /etc/security/limits.d/99-rdma.conf.",
                )
            )

    # 9. RoCEv2 network rails, MTU, GID index
    cert_net = env.get("network", {})
    obs_rails = observed.get("roce_active_rails")
    cert_rails = int(cert_net.get("active_rails", 2))
    if isinstance(obs_rails, int):
        if obs_rails >= cert_rails:
            items.append(DriftItem("network.roce_rails", node, DRIFT_MATCH, obs_rails, cert_rails, f"{obs_rails} active RoCEv2 rail(s) matches certified dual-rail"))
        elif obs_rails == 1:
            items.append(
                DriftItem(
                    "network.roce_rails",
                    node,
                    DRIFT_INFO,
                    obs_rails,
                    cert_rails,
                    "1 active RoCEv2 rail vs certified dual-rail (single-rail works as non-blocking fallback)",
                )
            )
        else:
            items.append(
                DriftItem(
                    "network.roce_rails",
                    node,
                    DRIFT_WARN,
                    obs_rails,
                    cert_rails,
                    f"{obs_rails} active RoCEv2 rails (certified: {cert_rails})",
                    "Verify ConnectX-7 QSFP DAC links on both Sparks.",
                )
            )

    obs_mtu = observed.get("roce_iface_mtu")
    cert_mtu = int(cert_net.get("mtu", 4200))
    min_mtu = int(mins.get("mtu_min_recommended", 4096))
    if isinstance(obs_mtu, int):
        if obs_mtu >= cert_mtu:
            items.append(DriftItem("network.mtu", node, DRIFT_MATCH, obs_mtu, cert_mtu, f"MTU {obs_mtu} meets certified {cert_mtu}"))
        elif obs_mtu >= min_mtu:
            items.append(
                DriftItem(
                    "network.mtu",
                    node,
                    DRIFT_INFO,
                    obs_mtu,
                    cert_mtu,
                    f"MTU {obs_mtu} meets minimum {min_mtu} (certified baseline uses {cert_mtu})",
                )
            )
        else:
            items.append(
                DriftItem(
                    "network.mtu",
                    node,
                    DRIFT_WARN,
                    obs_mtu,
                    cert_mtu,
                    f"MTU {obs_mtu} is below recommended minimum {min_mtu} (certified: {cert_mtu})",
                    f"Raise RoCE interface MTU to >= {min_mtu} (certified {cert_mtu}) on both Sparks.",
                )
            )

    obs_gid = observed.get("rdma_gid_index")
    cert_gid = int(cert_net.get("gid_index", 3))
    if isinstance(obs_gid, int):
        st = DRIFT_MATCH if obs_gid == cert_gid else DRIFT_INFO
        items.append(DriftItem("network.gid_index", node, st, obs_gid, cert_gid, f"RoCEv2 GID index {obs_gid} (certified: {cert_gid})"))

    # 10. Python & huggingface_hub versions
    cert_py = env.get("python", {})
    obs_py = str(observed.get("python_version") or "")
    cert_py_ver = str(cert_py.get("version", "3.12.3"))
    min_py_ver = str(mins.get("python_min", "3.10"))
    if obs_py:
        opv, cpv, mpv = _ver_tuple(obs_py, 3), _ver_tuple(cert_py_ver, 3), _ver_tuple(min_py_ver, 2)
        if opv and mpv and _pad_compare(opv, mpv) < 0:
            items.append(
                DriftItem(
                    "python.version",
                    node,
                    DRIFT_WARN,
                    obs_py,
                    cert_py_ver,
                    f"Python {obs_py} is below minimum {min_py_ver} (certified: {cert_py_ver})",
                    f"Upgrade Python to >= {min_py_ver} (certified {cert_py_ver}).",
                )
            )
        elif opv and cpv and _pad_compare(opv, cpv) == 0:
            items.append(DriftItem("python.version", node, DRIFT_MATCH, obs_py, cert_py_ver, f"Python matches certified {cert_py_ver}"))
        else:
            items.append(
                DriftItem(
                    "python.version",
                    node,
                    DRIFT_INFO,
                    obs_py,
                    cert_py_ver,
                    f"Python {obs_py} meets minimum >= {min_py_ver} (certified: {cert_py_ver})",
                )
            )

    obs_hf = str(observed.get("huggingface_hub_version") or "")
    min_hf = str(cert_py.get("huggingface_hub_min", mins.get("huggingface_hub_min", "0.34")))
    if obs_hf:
        ohv, mhv = _ver_tuple(obs_hf, 3), _ver_tuple(min_hf, 2)
        if ohv and mhv and _pad_compare(ohv, mhv) < 0:
            items.append(
                DriftItem(
                    "python.huggingface_hub",
                    node,
                    DRIFT_WARN,
                    obs_hf,
                    f">= {min_hf}",
                    f"huggingface_hub {obs_hf} is below recommended >= {min_hf}",
                    f"Upgrade huggingface_hub (`pip install -U 'huggingface_hub>={min_hf}'`) for `hf` CLI support.",
                )
            )
        else:
            items.append(
                DriftItem(
                    "python.huggingface_hub",
                    node,
                    DRIFT_MATCH,
                    obs_hf,
                    f">= {min_hf}",
                    f"huggingface_hub {obs_hf} meets >= {min_hf}",
                )
            )

    return items


def summarize_drift(items: Sequence[DriftItem]) -> dict[str, Any]:
    """Aggregate DriftItems into a structured dict for `doctor --json`."""
    counts = {DRIFT_MATCH: 0, DRIFT_INFO: 0, DRIFT_WARN: 0}
    drifted_fields: list[str] = []
    for item in items:
        counts[item.status] = counts.get(item.status, 0) + 1
        if item.status != DRIFT_MATCH:
            drifted_fields.append(f"{item.node}:{item.field}")
    return {
        "counts": counts,
        "drifted_fields": drifted_fields,
        "items": [item.to_dict() for item in items],
    }
