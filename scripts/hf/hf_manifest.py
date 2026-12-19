#!/usr/bin/env python3
"""Build, stage, and verify SHA-256 manifests for HuggingFace weight uploads.

Pure Python stdlib (no third-party dependencies) so it runs identically on
DGX Spark nodes, staging workstations, and CI runners.

Canonical plug-and-play package layout (DeepSeek-V4.1-Flash-1214 Direct-FP8):
  - README.md          HuggingFace Model Card (copied from docs/HF_MODEL_CARD.md)
  - manifest.json      Structured manifest (groups, sizes, SHA-256, external refs)
  - SHA256SUMS.txt     Standard `sha256sum -c` compatible checksums
  - tables/            pw_fp8_tables.bin (E-Means 4b LUT) + pw_v3_tables.bin (K=5 shared)
  - kit/               dsv41_token_map.json, RoPE tables, AOT/CUDA cubins, vision/gate_bias_vl.safetensors, LICENSES/
  - dense-overlay/     model-vision.safetensors + config/tokenizer/chat_template.jinja/encoding (mounted as /model:ro)
  - rank-cache/        Pre-built TP2 EXL3 rank caches (rank0of2-*.bin, rank1of2-*.bin; ~12.98 GiB/rank, zero offline build)
  - tfpw/              74 Direct-FP8 shards (L00-L19, L23-L39 x rank0/rank1, ~75.29 GiB/rank)
  - adapters/          Optional adapters: sushi-dsv41-loop-v1/ (~135 MiB FP32) + litetree_dspark_v1.bin (457.7 KiB BF16)

Explicitly EXCLUDED (kept external to avoid ~189 GiB duplicate uploads/downloads):
  - Official DeepSeek Engram shards: model-00047-of-00048.safetensors,
    model-00048-of-00048.safetensors (fetched directly from
    deepseek-ai/DeepSeek-V4.1-Flash-1214).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import struct
import sys
from collections.abc import Iterable
from datetime import datetime, timezone
from pathlib import Path

SCHEMA_VERSION = "1.0"
DEFAULT_WEIGHT_TAG = "direct-fp8-1214-37L-emeans4b"
DEFAULT_BASE_MODEL = "deepseek-ai/DeepSeek-V4.1-Flash-1214"
EXTERNAL_ENGRAM_SHARDS = (
    "model-00047-of-00048.safetensors",
    "model-00048-of-00048.safetensors",
)
EXPECTED_37_LAYERS = tuple(list(range(20)) + list(range(23, 40)))
EXPECTED_TFPW_FILES = tuple(
    f"tfpw/layer_{layer:02d}.rank{rank}.fp8.tffpw"
    for layer in EXPECTED_37_LAYERS
    for rank in (0, 1)
)
EXPECTED_FP8_TABLES_MAGIC = 0x54385046  # "FP8T"
EXPECTED_FP8_TABLES_SIZE = 13328
EXPECTED_PWV3_TABLES_MAGIC = 0x33565750  # "PWV3"
EXPECTED_PWV3_TABLES_MIN_SIZE = 10816
EMEANS_FP8_TABLES_SHA256_PREFIX = "0a51fc71"
STOCK_PWV3_TABLES_SHA256_PREFIX = "18f891cf"

# Files that must NEVER enter a staged HF upload directory.
EXCLUDED_NAME_PATTERNS = (
    re.compile(r"^model-0004[78]-of-00048\.safetensors$"),
    re.compile(r".*\.part$"),
    re.compile(r".*\.tmp$"),
    re.compile(r".*\.log$"),
    re.compile(r".*\.pid$"),
    re.compile(r"^\.env(\..+)?$"),
    re.compile(r".*\.(pem|key)$"),
    re.compile(r"^api[-_]?key$", re.IGNORECASE),
    re.compile(r"^checkpoint.*\.json$", re.IGNORECASE),
)

# Manifest metadata files excluded from self-hashing inside SHA256SUMS.txt / manifest.json.
MANIFEST_META_FILES = {"manifest.json", "SHA256SUMS.txt"}

# Priority order for resumable uploads (small/critical files first, large shards last).
GROUP_UPLOAD_PRIORITY: dict[str, int] = {
    "metadata": 10,
    "tables": 20,
    "kit": 30,
    "adapters": 40,
    "dense-overlay": 50,
    "rank-cache": 55,
    "tfpw-rank0": 60,
    "tfpw-rank1": 70,
    "other": 80,
}


def classify_group(rel_posix: str) -> str:
    """Assign a canonical upload priority group from a repo-relative POSIX path."""
    if rel_posix in {"README.md", "LICENSE", "NOTICE", "CREDITS.md"}:
        return "metadata"
    if rel_posix.startswith("tables/"):
        return "tables"
    if rel_posix.startswith("kit/"):
        return "kit"
    if rel_posix.startswith("adapters/"):
        return "adapters"
    if rel_posix.startswith("dense-overlay/"):
        return "dense-overlay"
    if rel_posix.startswith("rank-cache/"):
        return "rank-cache"
    if rel_posix.startswith("tfpw/"):
        if ".rank0." in rel_posix:
            return "tfpw-rank0"
        if ".rank1." in rel_posix:
            return "tfpw-rank1"
        return "tfpw-rank0"
    return "other"


def is_excluded_path(rel_path: Path) -> bool:
    """Return True if a path must never be staged or uploaded."""
    parts = rel_path.parts
    if any(part in {".git", "__pycache__", ".work", ".hf-cache"} for part in parts):
        return True
    name = rel_path.name
    return any(rx.match(name) for rx in EXCLUDED_NAME_PATTERNS)


def sha256_file(path: Path, chunk_size: int = 8 << 20) -> tuple[str, int]:
    """Stream SHA-256 and exact byte count for a regular file."""
    digest = hashlib.sha256()
    total = 0
    with path.open("rb") as fh:
        while True:
            buf = fh.read(chunk_size)
            if not buf:
                break
            digest.update(buf)
            total += len(buf)
    return digest.hexdigest(), total


def validate_table_header(rel_posix: str, path: Path) -> list[str]:
    """Check binary headers for known TFPW lookup table files."""
    errors: list[str] = []
    size = path.stat().st_size
    if rel_posix == "tables/pw_fp8_tables.bin":
        if size != EXPECTED_FP8_TABLES_SIZE:
            errors.append(
                f"{rel_posix}: expected {EXPECTED_FP8_TABLES_SIZE} bytes, got {size}"
            )
            return errors
        magic, ver = struct.unpack_from("<II", path.read_bytes()[:8], 0)
        if magic != EXPECTED_FP8_TABLES_MAGIC or ver != 1:
            errors.append(
                f"{rel_posix}: invalid header magic={magic:#x} ver={ver} "
                f"(expected {EXPECTED_FP8_TABLES_MAGIC:#x} ver=1)"
            )
    elif rel_posix == "tables/pw_v3_tables.bin":
        if size < EXPECTED_PWV3_TABLES_MIN_SIZE:
            errors.append(
                f"{rel_posix}: expected >= {EXPECTED_PWV3_TABLES_MIN_SIZE} bytes, got {size}"
            )
            return errors
        magic, ver = struct.unpack_from("<II", path.read_bytes()[:8], 0)
        if magic != EXPECTED_PWV3_TABLES_MAGIC or ver != 3:
            errors.append(
                f"{rel_posix}: invalid header magic={magic:#x} ver={ver} "
                f"(expected {EXPECTED_PWV3_TABLES_MAGIC:#x} ver=3)"
            )
    return errors


def _iter_stage_files(stage_dir: Path) -> list[tuple[str, Path]]:
    """Return sorted (repo_rel_posix, abs_path) entries under stage_dir."""
    entries: list[tuple[str, Path]] = []
    for root, dirs, files in os.walk(stage_dir, followlinks=True):
        dirs[:] = sorted(d for d in dirs if d not in {".git", "__pycache__", ".work", ".hf-cache"})
        root_p = Path(root)
        for fname in sorted(files):
            full = root_p / fname
            rel = full.relative_to(stage_dir)
            rel_posix = rel.as_posix()
            if rel_posix in MANIFEST_META_FILES:
                continue
            if is_excluded_path(rel):
                continue
            if full.is_file():
                entries.append((rel_posix, full))
    entries.sort(key=lambda item: (GROUP_UPLOAD_PRIORITY.get(classify_group(item[0]), 99), item[0]))
    return entries


def check_forbidden_engram_present(stage_dir: Path) -> list[str]:
    """Detect if external 189 GiB Engram shards were accidentally placed in stage_dir."""
    found: list[str] = []
    for root, _dirs, files in os.walk(stage_dir, followlinks=True):
        for fname in files:
            if fname in EXTERNAL_ENGRAM_SHARDS:
                rel = (Path(root) / fname).relative_to(stage_dir).as_posix()
                found.append(rel)
    return sorted(found)


def validate_package_layout(
    file_entries: list[dict[str, object]],
    *,
    require_complete_37l: bool = False,
    require_emeans_lut: bool = False,
) -> list[str]:
    """Validate structural invariants of a staged package."""
    errors: list[str] = []
    by_path = {str(e["path"]): e for e in file_entries}

    for shard in EXTERNAL_ENGRAM_SHARDS:
        for p in by_path:
            if Path(p).name == shard:
                errors.append(
                    f"External Engram shard must not be bundled in HF upload: {p} "
                    f"(fetch directly from {DEFAULT_BASE_MODEL})"
                )

    if require_complete_37l:
        missing_tfpw = [p for p in EXPECTED_TFPW_FILES if p not in by_path]
        if missing_tfpw:
            sample = ", ".join(missing_tfpw[:6])
            extra = f" (+{len(missing_tfpw) - 6} more)" if len(missing_tfpw) > 6 else ""
            errors.append(
                f"Missing {len(missing_tfpw)}/74 required Direct-FP8 shards: {sample}{extra}"
            )
        for req in ("README.md", "tables/pw_fp8_tables.bin", "tables/pw_v3_tables.bin"):
            if req not in by_path:
                errors.append(f"Missing required release file: {req}")

    if require_emeans_lut:
        fp8_tbl = by_path.get("tables/pw_fp8_tables.bin")
        if fp8_tbl is None:
            errors.append("Missing tables/pw_fp8_tables.bin for E-Means validation")
        elif not str(fp8_tbl["sha256"]).startswith(EMEANS_FP8_TABLES_SHA256_PREFIX):
            errors.append(
                "tables/pw_fp8_tables.bin SHA-256 prefix mismatch: "
                f"got {str(fp8_tbl['sha256'])[:12]}, expected {EMEANS_FP8_TABLES_SHA256_PREFIX} "
                "(Meta FAIR E-Means 4-bit LUT)"
            )
    return errors


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def build_manifest(
    stage_dir: Path,
    *,
    weight_tag: str = DEFAULT_WEIGHT_TAG,
    repo_id: str = "",
    base_model: str = DEFAULT_BASE_MODEL,
    check_headers: bool = True,
    require_complete_37l: bool = False,
    require_emeans_lut: bool = False,
    allow_engram_present: bool = False,
) -> dict[str, object]:
    """Hash all uploadable files in stage_dir and write manifest.json + SHA256SUMS.txt."""
    stage_dir = stage_dir.resolve()
    if not stage_dir.is_dir():
        raise FileNotFoundError(f"Staging directory does not exist: {stage_dir}")

    if not allow_engram_present:
        bad_engram = check_forbidden_engram_present(stage_dir)
        if bad_engram:
            raise ValueError(
                "Refusing to build manifest: 189 GiB external Engram shard(s) found in stage_dir: "
                + ", ".join(bad_engram)
            )

    discovered = _iter_stage_files(stage_dir)
    if not discovered:
        raise ValueError(f"No uploadable files found under {stage_dir}")

    files_out: list[dict[str, object]] = []
    group_totals: dict[str, dict[str, int]] = {}
    header_errors: list[str] = []

    for rel_posix, full_path in discovered:
        if check_headers:
            header_errors.extend(validate_table_header(rel_posix, full_path))
        digest, size_bytes = sha256_file(full_path)
        group = classify_group(rel_posix)
        files_out.append(
            {
                "path": rel_posix,
                "group": group,
                "priority": GROUP_UPLOAD_PRIORITY.get(group, 99),
                "size_bytes": size_bytes,
                "sha256": digest,
            }
        )
        gt = group_totals.setdefault(group, {"file_count": 0, "total_bytes": 0})
        gt["file_count"] += 1
        gt["total_bytes"] += size_bytes

    layout_errors = header_errors + validate_package_layout(
        files_out,
        require_complete_37l=require_complete_37l,
        require_emeans_lut=require_emeans_lut,
    )
    if layout_errors:
        raise ValueError("Manifest validation failed:\n  - " + "\n  - ".join(layout_errors))

    total_bytes = sum(int(e["size_bytes"]) for e in files_out)
    manifest: dict[str, object] = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "weight_tag": weight_tag,
        "repo_id": repo_id,
        "base_model": base_model,
        "external_dependencies": [
            {
                "name": "engram-tables",
                "source_repo": base_model,
                "files": list(EXTERNAL_ENGRAM_SHARDS),
                "approx_gib": 189,
                "reason": "Keep official DeepSeek Engram tables external instead of duplicating 189 GiB.",
            }
        ],
        "summary": {
            "file_count": len(files_out),
            "total_bytes": total_bytes,
            "total_gib": round(total_bytes / (1024**3), 4),
            "groups": group_totals,
        },
        "files": files_out,
    }

    # Standard sha256sum format sorted deterministically by relative path.
    sha_lines = [
        f"{entry['sha256']}  {entry['path']}"
        for entry in sorted(files_out, key=lambda e: str(e["path"]))
    ]
    _atomic_write_text(stage_dir / "SHA256SUMS.txt", "\n".join(sha_lines) + "\n")
    _atomic_write_text(stage_dir / "manifest.json", json.dumps(manifest, indent=2) + "\n")
    return manifest


def parse_sha256sums(path: Path) -> dict[str, str]:
    """Parse a standard `sha256sum` file into {rel_posix: hex_digest}."""
    parsed: dict[str, str] = {}
    for lineno, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        m = re.match(r"^([0-9a-fA-F]{64})\s+\*?(.+)$", line)
        if not m:
            raise ValueError(f"{path}:{lineno}: malformed SHA256SUMS line: {raw!r}")
        digest, rel = m.group(1).lower(), m.group(2).strip()
        parsed[rel] = digest
    return parsed


def verify_stage(
    stage_dir: Path,
    *,
    manifest_path: Path | None = None,
    sha256sums_path: Path | None = None,
    strict: bool = False,
) -> tuple[bool, list[str], dict[str, int]]:
    """Verify staged/downloaded files against manifest.json and/or SHA256SUMS.txt."""
    stage_dir = stage_dir.resolve()
    errors: list[str] = []
    expected_hashes: dict[str, str] = {}
    expected_sizes: dict[str, int] = {}

    mpath = manifest_path or (stage_dir / "manifest.json")
    spath = sha256sums_path or (stage_dir / "SHA256SUMS.txt")

    if mpath.is_file():
        data = json.loads(mpath.read_text(encoding="utf-8"))
        for entry in data.get("files", []):
            rel = str(entry["path"])
            expected_hashes[rel] = str(entry["sha256"]).lower()
            expected_sizes[rel] = int(entry["size_bytes"])
    if spath.is_file():
        sums = parse_sha256sums(spath)
        if expected_hashes:
            if set(sums) != set(expected_hashes):
                missing_in_sums = sorted(set(expected_hashes) - set(sums))
                extra_in_sums = sorted(set(sums) - set(expected_hashes))
                errors.append(
                    f"manifest.json vs SHA256SUMS.txt file mismatch "
                    f"(missing={missing_in_sums[:4]}, extra={extra_in_sums[:4]})"
                )
            for rel, sha in sums.items():
                if rel in expected_hashes and expected_hashes[rel] != sha:
                    errors.append(f"manifest.json vs SHA256SUMS.txt digest mismatch for {rel}")
        else:
            expected_hashes = sums

    if not expected_hashes:
        errors.append(f"Neither {mpath} nor {spath} found in {stage_dir}")
        return False, errors, {"checked": 0, "ok": 0, "failed": 0}

    ok_count = 0
    failed_count = 0
    for rel, want_sha in sorted(expected_hashes.items()):
        target = stage_dir / rel
        if not target.is_file():
            errors.append(f"MISSING: {rel}")
            failed_count += 1
            continue
        actual_size = target.stat().st_size
        if rel in expected_sizes and actual_size != expected_sizes[rel]:
            errors.append(
                f"SIZE MISMATCH: {rel} (got {actual_size}, expected {expected_sizes[rel]})"
            )
            failed_count += 1
            continue
        got_sha, _ = sha256_file(target)
        if got_sha != want_sha:
            errors.append(f"SHA256 MISMATCH: {rel} (got {got_sha}, expected {want_sha})")
            failed_count += 1
            continue
        ok_count += 1

    if strict:
        actual_files = {rel for rel, _ in _iter_stage_files(stage_dir)}
        extras = sorted(actual_files - set(expected_hashes))
        for rel in extras:
            errors.append(f"UNEXPECTED FILE (strict): {rel}")

    stats = {"checked": len(expected_hashes), "ok": ok_count, "failed": failed_count}
    return len(errors) == 0, errors, stats


def _link_or_copy(src: Path, dst: Path, mode: str) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if mode == "symlink":
        dst.symlink_to(src.resolve())
    elif mode == "hardlink":
        os.link(src, dst)
    elif mode == "copy":
        shutil.copy2(src, dst)
    else:
        raise ValueError(f"Unsupported link mode: {mode}")


def _stage_tree(src_dir: Path, dst_subdir: Path, mode: str) -> int:
    count = 0
    for root, dirs, files in os.walk(src_dir, followlinks=True):
        dirs[:] = sorted(d for d in dirs if d not in {".git", "__pycache__", ".work"})
        root_p = Path(root)
        for fname in sorted(files):
            full = root_p / fname
            rel = full.relative_to(src_dir)
            if is_excluded_path(rel) or fname in MANIFEST_META_FILES:
                continue
            if full.is_file():
                _link_or_copy(full, dst_subdir / rel, mode)
                count += 1
    return count


def stage_components(
    stage_dir: Path,
    *,
    mode: str = "symlink",
    model_card: Path | None = None,
    tfpw_dirs: Iterable[Path] = (),
    tables_dir: Path | None = None,
    dense_dir: Path | None = None,
    rank_cache_dir: Path | None = None,
    kit_dir: Path | None = None,
    adapter_dir: Path | None = None,
    adapter_name: str = "sushi-dsv41-loop-v1",
    litetree_file: Path | None = None,
) -> dict[str, int]:
    """Assemble a zero-copy (symlink/hardlink) HuggingFace staging tree from component dirs."""
    stage_dir.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}

    if model_card is not None:
        if not model_card.is_file():
            raise FileNotFoundError(f"Model card not found: {model_card}")
        _link_or_copy(model_card, stage_dir / "README.md", mode)
        counts["metadata"] = 1

    if tables_dir is not None:
        if not tables_dir.is_dir():
            raise FileNotFoundError(f"Tables dir not found: {tables_dir}")
        tcount = 0
        for name in ("pw_fp8_tables.bin", "pw_v3_tables.bin"):
            cand = tables_dir / name
            if cand.is_file():
                _link_or_copy(cand, stage_dir / "tables" / name, mode)
                tcount += 1
        counts["tables"] = tcount

    tfpw_count = 0
    for tdir in tfpw_dirs:
        if not tdir.is_dir():
            raise FileNotFoundError(f"TFPW dir not found: {tdir}")
        for item in sorted(tdir.iterdir()):
            if item.is_file() and item.name.endswith(".fp8.tffpw"):
                _link_or_copy(item, stage_dir / "tfpw" / item.name, mode)
                tfpw_count += 1
            elif item.is_file() and item.name in {"pw_fp8_tables.bin", "pw_v3_tables.bin"}:
                if not (stage_dir / "tables" / item.name).exists():
                    _link_or_copy(item, stage_dir / "tables" / item.name, mode)
                    counts["tables"] = counts.get("tables", 0) + 1
    if tfpw_dirs:
        counts["tfpw"] = tfpw_count

    if dense_dir is not None:
        if not dense_dir.is_dir():
            raise FileNotFoundError(f"Dense overlay dir not found: {dense_dir}")
        counts["dense-overlay"] = _stage_tree(dense_dir, stage_dir / "dense-overlay", mode)

    if rank_cache_dir is not None:
        if not rank_cache_dir.is_dir():
            raise FileNotFoundError(f"Rank-cache dir not found: {rank_cache_dir}")
        rc_count = 0
        for item in sorted(rank_cache_dir.iterdir()):
            if item.is_file() and re.match(r"^rank[01]of2-.*\.bin$", item.name):
                _link_or_copy(item, stage_dir / "rank-cache" / item.name, mode)
                rc_count += 1
        counts["rank-cache"] = rc_count

    if kit_dir is not None:
        if not kit_dir.is_dir():
            raise FileNotFoundError(f"Kit dir not found: {kit_dir}")
        counts["kit"] = _stage_tree(kit_dir, stage_dir / "kit", mode)

    if adapter_dir is not None:
        if not adapter_dir.is_dir():
            raise FileNotFoundError(f"Adapter dir not found: {adapter_dir}")
        counts["adapters"] = counts.get("adapters", 0) + _stage_tree(
            adapter_dir, stage_dir / "adapters" / adapter_name, mode
        )

    if litetree_file is not None:
        if not litetree_file.is_file():
            raise FileNotFoundError(f"LiteTree rescorer file not found: {litetree_file}")
        _link_or_copy(litetree_file, stage_dir / "adapters" / litetree_file.name, mode)
        counts["adapters"] = counts.get("adapters", 0) + 1
        meta_json = litetree_file.with_suffix(".json")
        if meta_json.is_file():
            _link_or_copy(meta_json, stage_dir / "adapters" / meta_json.name, mode)
            counts["adapters"] = counts.get("adapters", 0) + 1

    return counts


def estimate_upload_hours(total_bytes: int, rate_mbps: float) -> float:
    """Return estimated upload duration in hours at a given Mbps rate (decimal megabits/s)."""
    if rate_mbps <= 0:
        raise ValueError("rate_mbps must be positive")
    bytes_per_sec = (rate_mbps * 1_000_000.0) / 8.0
    return total_bytes / bytes_per_sec / 3600.0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_stage = sub.add_parser("stage", help="Assemble zero-copy HF staging directory from components")
    p_stage.add_argument("--stage-dir", type=Path, required=True)
    p_stage.add_argument("--mode", choices=("symlink", "hardlink", "copy"), default="symlink")
    p_stage.add_argument("--model-card", type=Path, default=None)
    p_stage.add_argument("--tfpw-dir", type=Path, action="append", default=[])
    p_stage.add_argument("--tables-dir", type=Path, default=None)
    p_stage.add_argument("--dense-dir", type=Path, default=None)
    p_stage.add_argument("--rank-cache-dir", type=Path, default=None)
    p_stage.add_argument("--kit-dir", type=Path, default=None)
    p_stage.add_argument("--adapter-dir", type=Path, default=None)
    p_stage.add_argument("--adapter-name", default="sushi-dsv41-loop-v1")
    p_stage.add_argument("--litetree-file", type=Path, default=None)

    p_build = sub.add_parser("build", help="Generate manifest.json and SHA256SUMS.txt")
    p_build.add_argument("--stage-dir", type=Path, required=True)
    p_build.add_argument("--weight-tag", default=DEFAULT_WEIGHT_TAG)
    p_build.add_argument("--repo-id", default="")
    p_build.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    p_build.add_argument("--no-header-check", action="store_true")
    p_build.add_argument("--require-complete-37l", action="store_true")
    p_build.add_argument("--require-emeans-lut", action="store_true")
    p_build.add_argument("--estimate-mbps", type=float, default=20.0)

    p_verify = sub.add_parser("verify", help="Verify staged or downloaded files against manifest/SHA256SUMS")
    p_verify.add_argument("--stage-dir", type=Path, required=True)
    p_verify.add_argument("--manifest", type=Path, default=None)
    p_verify.add_argument("--sha256sums", type=Path, default=None)
    p_verify.add_argument("--strict", action="store_true")

    args = ap.parse_args(argv)

    if args.cmd == "stage":
        counts = stage_components(
            args.stage_dir,
            mode=args.mode,
            model_card=args.model_card,
            tfpw_dirs=args.tfpw_dir,
            tables_dir=args.tables_dir,
            dense_dir=args.dense_dir,
            rank_cache_dir=args.rank_cache_dir,
            kit_dir=args.kit_dir,
            adapter_dir=args.adapter_dir,
            adapter_name=args.adapter_name,
            litetree_file=args.litetree_file,
        )
        print(json.dumps({"stage_dir": str(args.stage_dir), "mode": args.mode, "staged": counts}, indent=2))
        return 0

    if args.cmd == "build":
        manifest = build_manifest(
            args.stage_dir,
            weight_tag=args.weight_tag,
            repo_id=args.repo_id,
            base_model=args.base_model,
            check_headers=not args.no_header_check,
            require_complete_37l=args.require_complete_37l,
            require_emeans_lut=args.require_emeans_lut,
        )
        summary = manifest["summary"]
        assert isinstance(summary, dict)
        eta_h = estimate_upload_hours(int(summary["total_bytes"]), args.estimate_mbps)
        print(
            f"[hf_manifest] Wrote manifest.json + SHA256SUMS.txt in {args.stage_dir}: "
            f"{summary['file_count']} files, {summary['total_gib']:.2f} GiB "
            f"(~{eta_h:.1f} h @ {args.estimate_mbps:.1f} Mbps)"
        )
        return 0

    if args.cmd == "verify":
        ok, errors, stats = verify_stage(
            args.stage_dir,
            manifest_path=args.manifest,
            sha256sums_path=args.sha256sums,
            strict=args.strict,
        )
        if ok:
            print(f"[hf_manifest] VERIFY OK: {stats['ok']}/{stats['checked']} files matched SHA-256")
            return 0
        print(f"[hf_manifest] VERIFY FAILED ({len(errors)} error(s)):", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
