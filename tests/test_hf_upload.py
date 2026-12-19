"""Unit and --dry-run tests for HuggingFace manifest & resumable upload scripts (stdlib-only)."""
from __future__ import annotations

import hashlib
import json
import os
import stat
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HF_DIR = ROOT / "scripts" / "hf"
sys.path.insert(0, str(HF_DIR))

import hf_manifest
import hf_upload


def _make_valid_fp8_tables() -> bytes:
    buf = bytearray(hf_manifest.EXPECTED_FP8_TABLES_SIZE)
    struct.pack_into("<IIff", buf, 0, hf_manifest.EXPECTED_FP8_TABLES_MAGIC, 1, 1.0, 1.0)
    return bytes(buf)


def _make_valid_pwv3_tables() -> bytes:
    buf = bytearray(16384)
    struct.pack_into("<II", buf, 0, hf_manifest.EXPECTED_PWV3_TABLES_MAGIC, 3)
    return bytes(buf)


def _populate_sample_stage(stage: Path) -> None:
    (stage / "tables").mkdir(parents=True, exist_ok=True)
    (stage / "kit" / "vision").mkdir(parents=True, exist_ok=True)
    (stage / "dense-overlay").mkdir(parents=True, exist_ok=True)
    (stage / "rank-cache").mkdir(parents=True, exist_ok=True)
    (stage / "tfpw").mkdir(parents=True, exist_ok=True)

    (stage / "README.md").write_text("# Sample Model Card\n", encoding="utf-8")
    (stage / "tables" / "pw_fp8_tables.bin").write_bytes(_make_valid_fp8_tables())
    (stage / "tables" / "pw_v3_tables.bin").write_bytes(_make_valid_pwv3_tables())
    (stage / "kit" / "dsv41_token_map.json").write_text('{"ok": true}\n', encoding="utf-8")
    (stage / "kit" / "vision" / "gate_bias_vl.safetensors").write_bytes(b"VL_BIAS" * 128)
    (stage / "dense-overlay" / "config.json").write_text('{"model_type": "deepseek_v41"}\n', encoding="utf-8")
    (stage / "dense-overlay" / "model-vision.safetensors").write_bytes(b"VISION_WT" * 256)
    (stage / "rank-cache" / "rank0of2-test0000.bin").write_bytes(b"RC0_" * 512)
    (stage / "rank-cache" / "rank1of2-test1111.bin").write_bytes(b"RC1_" * 512)
    (stage / "tfpw" / "layer_00.rank0.fp8.tffpw").write_bytes(b"TFPW_R0_L00_" * 1024)
    (stage / "tfpw" / "layer_00.rank1.fp8.tffpw").write_bytes(b"TFPW_R1_L00_" * 1024)


class FakeBackend:
    """In-memory HuggingFace backend for deterministic resumable & retry tests."""

    def __init__(
        self,
        *,
        fail_times_by_path: dict[str, int] | None = None,
        remote_oids: dict[str, tuple[str, int]] | None = None,
    ) -> None:
        self.ensured: list[tuple[str, bool, str]] = []
        self.commits: list[tuple[str, list[str], str]] = []
        self._fail_left = dict(fail_times_by_path or {})
        self._remote_oids = dict(remote_oids or {})
        self.throttled_bytes_read = 0

    def ensure_repo(self, repo_id: str, *, private: bool, revision: str) -> None:
        self.ensured.append((repo_id, private, revision))

    def remote_file_oids(self, repo_id: str, *, revision: str) -> dict[str, tuple[str, int]]:
        return dict(self._remote_oids)

    def commit_batch(
        self,
        repo_id: str,
        items: list[hf_upload.UploadItem],
        *,
        revision: str,
        commit_message: str,
        bucket: hf_upload.TokenBucket | None,
    ) -> str:
        paths = [it.path_in_repo for it in items]
        for p in paths:
            if self._fail_left.get(p, 0) > 0:
                self._fail_left[p] -= 1
                fake_tok = "hf_" + "TestSecretToken" + "1234567890"
                raise ConnectionError(f"Simulated 503 with leaked Bearer {fake_tok} on {p}")
        for it in items:
            with hf_upload.ThrottledBinaryFile(it.local_path, bucket, throttle_enabled=True, chunk_bytes=4096) as fh:
                data = fh.read()
                self.throttled_bytes_read += fh.bytes_throttled
                assert hashlib.sha256(data).hexdigest() == it.sha256
        oid = f"deadbeef{len(self.commits):04d}"
        self.commits.append((repo_id, paths, commit_message))
        return oid


class HfManifestTests(unittest.TestCase):
    def test_build_and_verify_manifest_and_tamper_detection(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            stage = Path(td) / "stage"
            _populate_sample_stage(stage)

            manifest = hf_manifest.build_manifest(stage, repo_id="mordor-forge/test-fp8")
            self.assertEqual(manifest["weight_tag"], hf_manifest.DEFAULT_WEIGHT_TAG)
            self.assertIn("rank-cache", manifest["summary"]["groups"])
            self.assertEqual(manifest["summary"]["groups"]["rank-cache"]["file_count"], 2)
            self.assertTrue((stage / "manifest.json").is_file())
            self.assertTrue((stage / "SHA256SUMS.txt").is_file())

            ok, errors, stats = hf_manifest.verify_stage(stage, strict=True)
            self.assertTrue(ok, errors)
            self.assertEqual(stats["ok"], stats["checked"])
            self.assertEqual(stats["failed"], 0)

            # Tamper a file with identical byte size -> SHA-256 must catch it
            target = stage / "tfpw" / "layer_00.rank0.fp8.tffpw"
            orig = bytearray(target.read_bytes())
            orig[0] ^= 0xFF
            target.write_bytes(bytes(orig))

            ok2, errors2, stats2 = hf_manifest.verify_stage(stage)
            self.assertFalse(ok2)
            self.assertEqual(stats2["failed"], 1)
            self.assertTrue(any("SHA256 MISMATCH" in e for e in errors2))

    def test_rejects_external_engram_shards(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            stage = Path(td) / "stage"
            _populate_sample_stage(stage)
            (stage / "dense-overlay" / "model-00047-of-00048.safetensors").write_bytes(b"ENGRAM")

            with self.assertRaises(ValueError) as ctx:
                hf_manifest.build_manifest(stage)
            self.assertIn("189 GiB external Engram", str(ctx.exception))

    def test_stage_components_symlink_excludes_engram_and_temps(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            tfpw_src = root / "src_tfpw"
            dense_src = root / "src_dense"
            rc_src = root / "src_rc"
            adapter_src = root / "src_adapter"
            lt_file = root / "litetree_dspark_v1.bin"
            lt_json = root / "litetree_dspark_v1.json"
            card = root / "HF_MODEL_CARD.md"
            stage = root / "staged"

            tfpw_src.mkdir()
            dense_src.mkdir()
            rc_src.mkdir()
            adapter_src.mkdir()
            card.write_text("# Card\n", encoding="utf-8")
            (tfpw_src / "pw_fp8_tables.bin").write_bytes(_make_valid_fp8_tables())
            (tfpw_src / "pw_v3_tables.bin").write_bytes(_make_valid_pwv3_tables())
            (tfpw_src / "layer_00.rank0.fp8.tffpw").write_bytes(b"SHARD0")
            (dense_src / "config.json").write_text("{}", encoding="utf-8")
            (dense_src / "model-00048-of-00048.safetensors").write_bytes(b"SKIP_ME")
            (dense_src / "scratch.part").write_bytes(b"TEMP")
            (rc_src / "rank0of2-abc.bin").write_bytes(b"RC0")
            (rc_src / "rank1of2-def.bin").write_bytes(b"RC1")
            (adapter_src / "adapter.bin").write_bytes(b"ADAPTER")
            lt_file.write_bytes(b"LITETREE")
            lt_json.write_text('{"v":1}\n', encoding="utf-8")

            counts = hf_manifest.stage_components(
                stage,
                mode="symlink",
                model_card=card,
                tfpw_dirs=[tfpw_src],
                dense_dir=dense_src,
                rank_cache_dir=rc_src,
                adapter_dir=adapter_src,
                adapter_name="sushi-dsv41-loop-v1",
                litetree_file=lt_file,
            )
            self.assertEqual(counts["tfpw"], 1)
            self.assertEqual(counts["tables"], 2)
            self.assertEqual(counts["rank-cache"], 2)
            self.assertEqual(counts["adapters"], 3)
            self.assertTrue((stage / "tfpw" / "layer_00.rank0.fp8.tffpw").is_symlink())
            self.assertTrue((stage / "rank-cache" / "rank0of2-abc.bin").is_symlink())
            self.assertFalse((stage / "dense-overlay" / "model-00048-of-00048.safetensors").exists())
            self.assertFalse((stage / "dense-overlay" / "scratch.part").exists())
            self.assertTrue((stage / "adapters" / "sushi-dsv41-loop-v1" / "adapter.bin").is_symlink())
            self.assertTrue((stage / "adapters" / "litetree_dspark_v1.bin").is_symlink())
            self.assertTrue((stage / "adapters" / "litetree_dspark_v1.json").is_symlink())

    def test_validates_bad_table_header(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            stage = Path(td) / "stage"
            _populate_sample_stage(stage)
            (stage / "tables" / "pw_fp8_tables.bin").write_bytes(b"\x00" * 100)
            with self.assertRaises(ValueError) as ctx:
                hf_manifest.build_manifest(stage)
            self.assertIn("pw_fp8_tables.bin", str(ctx.exception))


class HfUploadTests(unittest.TestCase):
    def test_token_bucket_rate_limit_math(self) -> None:
        now = [0.0]
        sleeps: list[float] = []

        def fake_clock() -> float:
            return now[0]

        def fake_sleep(dt: float) -> None:
            sleeps.append(dt)
            now[0] += dt

        # 1 MB/s with 256 KB burst; consuming 1.256 MB should sleep ~1.0s
        bucket = hf_upload.TokenBucket(
            rate_bytes_per_sec=1_000_000.0,
            burst_bytes=256_000.0,
            monotonic_fn=fake_clock,
            sleep_fn=fake_sleep,
        )
        slept = bucket.consume(1_256_000)
        self.assertAlmostEqual(slept, 1.0, places=3)
        self.assertAlmostEqual(sum(sleeps), 1.0, places=3)

    def test_throttled_binary_file_seek_tell_and_toggle(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "blob.bin"
            payload = bytes(range(256)) * 200  # 51,200 bytes
            p.write_bytes(payload)

            now = [0.0]
            bucket = hf_upload.TokenBucket(
                rate_bytes_per_sec=50_000.0,
                burst_bytes=16_384.0,
                monotonic_fn=lambda: now[0],
                sleep_fn=lambda dt: now.__setitem__(0, now[0] + dt),
            )
            with hf_upload.ThrottledBinaryFile(p, bucket, throttle_enabled=False, chunk_bytes=16384) as tf:
                # Unthrottled hash pass
                self.assertEqual(tf.read(), payload)
                self.assertEqual(tf.bytes_throttled, 0)
                self.assertEqual(now[0], 0.0)
                # Rewind and enable throttling for upload pass
                tf.seek(0)
                self.assertEqual(tf.tell(), 0)
                tf.throttle_enabled = True
                self.assertEqual(tf.read(), payload)
                self.assertEqual(tf.bytes_throttled, len(payload))
                self.assertGreater(now[0], 0.5)

    def test_token_redaction_and_cli_rejection(self) -> None:
        fake_hf = "hf_" + "AbCdEfGhIj" + "KlMnOpQrSt"
        fake_bearer = "tok_" + "1234567890" + "abcdef"
        redacted = hf_upload.redact_secrets(f"err {fake_hf} Bearer {fake_bearer}")
        self.assertNotIn("AbCdEfGhIj", redacted)
        self.assertNotIn("1234567890", redacted)
        self.assertIn("hf_" + "[REDACTED]", redacted)

        fake_cli_tok = "hf_" + "1234567890" + "abcdef"
        with self.assertRaises(SystemExit) as ctx1:
            hf_upload.main(["--stage-dir", "/tmp", "--repo-id", "a/b", "--token", fake_cli_tok])
        self.assertIn("Refusing", str(ctx1.exception))

        with self.assertRaises(SystemExit) as ctx2:
            hf_upload.main(["--stage-dir", "/tmp", "--repo-id", f"a/{fake_cli_tok}"])
        self.assertIn("Refusing", str(ctx2.exception))

    def test_resumable_upload_retries_and_checkpoint_skip(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            stage = Path(td) / "stage"
            ckpt_path = Path(td) / "ckpt.json"
            _populate_sample_stage(stage)
            hf_manifest.build_manifest(stage, repo_id="mordor-forge/test-fp8")

            # Simulate 2 transient failures on layer_00.rank1 + 1 already-remote file
            r0_sha, r0_sz = hf_manifest.sha256_file(stage / "tfpw" / "layer_00.rank0.fp8.tffpw")
            backend = FakeBackend(
                fail_times_by_path={"tfpw/layer_00.rank1.fp8.tffpw": 2},
                remote_oids={"tfpw/layer_00.rank0.fp8.tffpw": (r0_sha, r0_sz)},
            )
            sleeps: list[float] = []

            res1 = hf_upload.run_upload(
                stage_dir=stage,
                manifest_path=stage / "manifest.json",
                repo_id="mordor-forge/test-fp8",
                revision="main",
                checkpoint_path=ckpt_path,
                rate_limit_mbps=0.0,
                dry_run=False,
                private=True,
                max_retries=3,
                backoff_base=1.0,
                backoff_max=10.0,
                backend=backend,
                sleep_fn=sleeps.append,
                jitter_fn=lambda a, b: 1.0,
            )
            self.assertEqual(res1["skipped_remote"], 1)
            self.assertEqual(res1["skipped_checkpoint"], 0)
            self.assertEqual(len(sleeps), 2)
            self.assertGreater(res1["uploaded_files"], 5)

            # Verify manifest.json & SHA256SUMS.txt were uploaded in the FINAL commit batch
            final_paths = backend.commits[-1][1]
            self.assertEqual(set(final_paths), {"manifest.json", "SHA256SUMS.txt"})

            # Verify no secret leaked into checkpoint JSON
            ckpt_text = ckpt_path.read_text(encoding="utf-8")
            self.assertNotIn("TestSecretToken", ckpt_text)

            # Second run must skip 100% of files from checkpoint (0 commits!)
            backend2 = FakeBackend()
            res2 = hf_upload.run_upload(
                stage_dir=stage,
                manifest_path=stage / "manifest.json",
                repo_id="mordor-forge/test-fp8",
                revision="main",
                checkpoint_path=ckpt_path,
                rate_limit_mbps=0.0,
                dry_run=False,
                private=True,
                backend=backend2,
            )
            self.assertEqual(res2["uploaded_files"], 0)
            self.assertEqual(len(backend2.commits), 0)
            self.assertEqual(res2["skipped_checkpoint"], res1["total_files"])

            # Mutating one file + rebuilding manifest must re-upload ONLY changed files (+ meta)
            (stage / "README.md").write_text("# Updated Model Card v2\n", encoding="utf-8")
            hf_manifest.build_manifest(stage, repo_id="mordor-forge/test-fp8")
            backend3 = FakeBackend()
            res3 = hf_upload.run_upload(
                stage_dir=stage,
                manifest_path=stage / "manifest.json",
                repo_id="mordor-forge/test-fp8",
                revision="main",
                checkpoint_path=ckpt_path,
                rate_limit_mbps=0.0,
                dry_run=False,
                private=True,
                backend=backend3,
            )
            uploaded_paths = [p for _repo, ps, _msg in backend3.commits for p in ps]
            self.assertEqual(set(uploaded_paths), {"README.md", "manifest.json", "SHA256SUMS.txt"})
            self.assertEqual(res3["uploaded_files"], 3)

    def test_dry_run_cli_and_shell_wrapper(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            stage = Path(td) / "stage"
            ckpt_path = Path(td) / "ckpt.json"
            _populate_sample_stage(stage)

            # Ensure shell script is executable and runs end-to-end --dry-run with zero token/network
            sh_path = HF_DIR / "hf_upload.sh"
            self.assertTrue(sh_path.is_file())
            mode = sh_path.stat().st_mode
            if not (mode & stat.S_IXUSR):
                os.chmod(sh_path, mode | stat.S_IXUSR)

            clean_env = {k: v for k, v in os.environ.items() if "HF_TOKEN" not in k and "HUGGING_FACE" not in k}
            proc = subprocess.run(
                [
                    "bash",
                    str(sh_path),
                    "--stage-dir",
                    str(stage),
                    "--repo-id",
                    "mordor-forge/DeepSeek-V4.1-Flash-1214-2xSpark-FP8",
                    "--checkpoint-file",
                    str(ckpt_path),
                    "--rate-limit-mbps",
                    "20",
                    "--build-manifest",
                    "--private",
                    "--dry-run",
                ],
                env=clean_env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f"stderr={proc.stderr}\nstdout={proc.stdout}")
            plan = json.loads(proc.stdout)
            self.assertEqual(plan["mode"], "dry-run")
            self.assertEqual(plan["rate_limit_mbps"], 20.0)
            self.assertTrue(plan["private"])
            self.assertEqual(plan["skipped_checkpoint"], 0)
            self.assertGreaterEqual(plan["pending_files"], 8)
            self.assertFalse(ckpt_path.exists(), "Dry-run must not mutate checkpoint file")


if __name__ == "__main__":
    unittest.main()
