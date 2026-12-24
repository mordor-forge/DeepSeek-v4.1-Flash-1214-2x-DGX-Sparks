"""Tests for shell-agnostic SSH (bash/zsh/fish) and Podman/Docker runtime plumbing."""
from __future__ import annotations

import os
import shlex
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from spark_setup.config import ClusterConfig
from spark_setup.defaults import SPILL_DISABLE_CLEAR_KEYS
from spark_setup.runtime import (
    build_engine_image_argv,
    build_image_transfer_spec,
    build_posix_stop_script,
    build_rank0_run_argv,
    build_rank1_run_argv,
    build_rank_cache_argv,
    build_serving_env_map,
    evaluate_stop_results,
    format_http_url,
    resolve_runtime,
)
from spark_setup.ssh import (
    CommandResult,
    SubprocessRunner,
    build_posix_exec_script,
    build_shell_agnostic_probe_script,
    build_ssh_argv,
    build_ssh_raw_argv,
)


class ShellAgnosticSshTests(unittest.TestCase):
    def test_ssh_argv_uses_bare_bin_sh_and_batchmode(self) -> None:
        argv = build_ssh_argv("ubuntu@198.51.100.11", connect_timeout=7)
        self.assertEqual(argv[-3:], ["--", "ubuntu@198.51.100.11", "/bin/sh"])
        self.assertIn("BatchMode=yes", argv)
        self.assertIn("-T", argv)
        # Ensure zero shell metacharacters are passed as the remote ssh command
        remote_cmd = argv[-1]
        self.assertEqual(remote_cmd, "/bin/sh")

    def test_real_bash_zsh_fish_login_shells_preserve_tricky_arguments(self) -> None:
        """Simulate sshd executing `<login_shell> -c '/bin/sh'` across bash, zsh, and fish."""
        tricky_args = [
            "simple",
            "with spaces and   tabs",
            "single'quote'inside",
            'double"quotes"inside',
            "$HOME_NOT_EXPANDED",
            "FOO=bar;echo_not_run|cat",
            "`not_backtick`",
            "--flag=a'b\"c$1",
        ]
        probe_argv = [
            "python3",
            "-c",
            "import json, sys; print(json.dumps(sys.argv[1:]))",
            *tricky_args,
        ]
        script = build_posix_exec_script(probe_argv, env={"TEST_EQ": "a=b c'd"})

        tested_shells = 0
        for shell_name in ("bash", "zsh", "fish", "sh"):
            shell_bin = shutil.which(shell_name)
            if not shell_bin:
                continue
            tested_shells += 1
            # sshd invokes the user's login shell as: <login_shell> -c "<command>"
            # Our SSH command is literally "/bin/sh", reading the POSIX script from stdin!
            proc = subprocess.run(
                [shell_bin, "-c", "/bin/sh"],
                input=script,
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            self.assertEqual(
                proc.returncode,
                0,
                f"Login shell {shell_name} failed: stdout={proc.stdout!r} stderr={proc.stderr!r}",
            )
            import json

            got = json.loads(proc.stdout.strip())
            self.assertEqual(got, tricky_args, f"Argument corruption under login shell {shell_name}")

        self.assertGreaterEqual(tested_shells, 2, "Expected at least bash/sh installed to verify login shells")

    def test_shell_agnostic_probe_script_under_bash_zsh_fish(self) -> None:
        sentinel = "a'b \"c\" $HOME x=1;echo_ok|pipe"
        script = build_shell_agnostic_probe_script(sentinel=sentinel)
        for shell_name in ("bash", "zsh", "fish"):
            shell_bin = shutil.which(shell_name)
            if not shell_bin:
                continue
            proc = subprocess.run(
                [shell_bin, "-c", "/bin/sh"],
                input=script,
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f"{shell_name} failed: {proc.stderr}")
            lines = dict(ln.split("=", 1) for ln in proc.stdout.splitlines() if "=" in ln)
            self.assertIn("SHELL", lines)
            self.assertEqual(lines.get("SENTINEL"), sentinel, f"Sentinel mismatch under {shell_name}")

    def test_start_and_stop_sh_dry_run_posix_script_valid_under_sh_zsh_fish(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cfg_path = Path(td) / "config.env"
            cfg = ClusterConfig(ssh_user="sparkuser", worker_addr="198.51.100.11")
            cfg.save_env(cfg_path)

            res_start = subprocess.run(
                [str(ROOT / "scripts" / "start_1214.sh"), "--config", str(cfg_path), "--runtime", "podman", "--dry-run"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res_start.returncode, 0, res_start.stderr)
            import shlex

            tokens_podman = shlex.split(res_start.stdout, comments=True)
            self.assertIn("nvidia.com/gpu=all", tokens_podman)
            self.assertNotIn("--gpus", tokens_podman)
            self.assertIn("1048576", tokens_podman)
            self.assertIn("4194304", tokens_podman)
            self.assertIn("TF_DS_PROMPT_CACHE_GIB=3", tokens_podman)
            self.assertIn("TF_DS_SPILL_GIB=128", tokens_podman)
            self.assertIn("TF_DS_SPILL_MIN_TOKENS=4096", tokens_podman)
            self.assertIn("--spill-min-tokens", tokens_podman)
            self.assertIn("TF_DS_SLAB_INIT_HEADROOM=16384", tokens_podman)
            self.assertIn("TF_DS_DECODE_CACHE_COMMIT=1", tokens_podman)
            self.assertIn("TF_DS_PROMPT_CACHE_GRID=512", tokens_podman)
            self.assertIn("TF_DS_VISION_PREP_CACHE=1", tokens_podman)
            self.assertIn("TF_DS_VISION_PREP_CACHE_MIB=256", tokens_podman)
            self.assertIn("TF_DS_PREFILL_INTERLEAVE_CHUNK=1024", tokens_podman)
            self.assertIn("TF_DS_PREFILL_INTERLEAVE_MS=50", tokens_podman)
            self.assertIn("NCCL_MAX_NCHANNELS=4", tokens_podman)
            self.assertIn("NCCL_BUFFSIZE=2097152", tokens_podman)
            self.assertIn("NCCL_PROTO=Simple", tokens_podman)
            self.assertIn("MALLOC_ARENA_MAX=2", tokens_podman)
            self.assertIn("MALLOC_MMAP_THRESHOLD_=131072", tokens_podman)
            self.assertIn("MALLOC_TRIM_THRESHOLD_=131072", tokens_podman)
            self.assertIn("TF_DS_ENGRAM_AIO_TIMEOUT_MS=30000", tokens_podman)
            self.assertIn("TF_SERVER_KEEP_NONE_TOOLS=1", tokens_podman)
            self.assertIn("TF_SERVER_DSML_NESTED=1", tokens_podman)
            self.assertIn("TF_DS_PREIMAGE_MARK=1", tokens_podman)
            for rc25_flag in (
                "TF_DS_TOPK_RADIX_V2=1",
                "TF_DS_TOPK_FUSED_GATHER=1",
                "TF_DS_INDEX_SCORE_U32=1",
                "TF_DS_L2_PERSIST=1",
                "TF_DS_TREE_PDL=1",
                "TF_DS_LOOP_PDL=1",
                "TF_DS_PROMPT_CACHE_TRIE=1",
                "TF_DS_SPILL_TRIE=1",
                "TF_DS_SLAB_FAST_PLACE=1",
                "TF_DS_TOK_FAST=1",
                "TF_DS_VISION_FAST=1",
                "TF_DS_SUFFIX_FLAT=1",
                "TF_DS_DENSE_V4=1",
                "TF_DS_SPARSE_MLA_EF=1",
                "TF_DS_VISION_PAR_PREP=1",
                "TF_DS_VISION_ASYNC=1",
                "TF_DS_VISION_DP2=1",
                "TF_DS_ENGRAM_ASYNC_COMM=1",
                "TF_DS_TFQ3_FP8_GU_OPT=1",
                "TF_DS_GRAMMAR_SPEC=1",
                "TF_DS_GRAMMAR_SPEC_PRUNE=1",
                "TF_SERVER_DSML_HOLD_MAX_BYTES=131072",
                "TF_SERVER_SSE_DATA_KEEPALIVE_S=15",
                "TF_DS_REP_GUARD=1",
            ):
                self.assertIn(rc25_flag, tokens_podman)
            for dropped in (
                "TF_DS_WEIGHT_ARENA_PACK",
                "TF_DS_COPY_RING",
                "TF_DS_TREE_INDIRECT_LEAVES",
                "TF_DS_DENSE_EF",
                "TF_DS_TFQ3_PERSISTENT",
                "TF_DS_TFQ3_LPT_SORT",
                "TF_DS_TFQ3_FP8_EF",
                "TF_DS_TFQ3_FP8_DN_OPT",
                "TF_DS_TFQ3_FP8_PDL",
                "TF_DS_GRAMMAR_SPEC_FORCED",
            ):
                self.assertFalse(any(dropped in tok for tok in tokens_podman))

            res_docker = subprocess.run(
                [str(ROOT / "scripts" / "start_1214.sh"), "--config", str(cfg_path), "--runtime", "docker", "--dry-run"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res_docker.returncode, 0, res_docker.stderr)
            tokens_docker = shlex.split(res_docker.stdout, comments=True)
            self.assertIn("--gpus", tokens_docker)
            self.assertNotIn("nvidia.com/gpu=all", tokens_docker)

            res_stop = subprocess.run(
                [str(ROOT / "scripts" / "stop_1214.sh"), "--config", str(cfg_path), "--runtime", "podman", "--dry-run"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res_stop.returncode, 0, res_stop.stderr)
            self.assertIn("podman", res_stop.stdout)

            # Verify rc2.4, rc2.5, rc2.6, rc2.8, and rc2.9 knobs can be cleanly disabled in start_1214.sh
            cfg_off = ClusterConfig(
                engine_nccl_trim=False,
                engine_malloc_tuning=False,
                tf_ds_engram_aio_timeout_ms=0,
                tf_server_keep_none_tools=False,
                tf_server_dsml_nested=False,
                tf_ds_preimage_mark=False,
                tf_ds_topk_radix_v2=False,
                tf_ds_topk_fused_gather=False,
                tf_ds_index_score_u32=False,
                tf_ds_l2_persist=False,
                tf_ds_tree_pdl=False,
                tf_ds_loop_pdl=False,
                tf_ds_prompt_cache_trie=False,
                tf_ds_spill_trie=False,
                tf_ds_slab_fast_place=False,
                tf_ds_tok_fast=False,
                tf_ds_vision_fast=False,
                tf_ds_suffix_flat=False,
                tf_ds_dense_v4=False,
                tf_ds_sparse_mla_ef=False,
                tf_ds_vision_par_prep=False,
                tf_ds_vision_async=False,
                tf_ds_vision_dp2=False,
                tf_ds_engram_async_comm=False,
                tf_ds_spill_chunk_engine=False,
                tf_ds_spill_chunk_aio=False,
                tf_ds_spill_chunk_compact=False,
                tf_ds_tfq3_fp8_gu_opt=False,
                tf_ds_grammar_spec=False,
                tf_ds_grammar_spec_prune=False,
                tf_server_dsml_hold_max_bytes=0,
                tf_server_sse_data_keepalive_s=0,
                tf_ds_rep_guard=False,
            )
            cfg_off_path = Path(td) / "config_off.env"
            cfg_off.save_env(cfg_off_path)
            res_off = subprocess.run(
                [str(ROOT / "scripts" / "start_1214.sh"), "--config", str(cfg_off_path), "--runtime", "podman", "--dry-run"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res_off.returncode, 0, res_off.stderr)
            toks_off = shlex.split(res_off.stdout, comments=True)
            for absent in (
                "NCCL_MAX_NCHANNELS=4",
                "NCCL_BUFFSIZE=2097152",
                "NCCL_PROTO=Simple",
                "MALLOC_ARENA_MAX=2",
                "MALLOC_MMAP_THRESHOLD_=131072",
                "MALLOC_TRIM_THRESHOLD_=131072",
            ):
                self.assertNotIn(absent, toks_off)
            for zero_flag in (
                "TF_DS_ENGRAM_AIO_TIMEOUT_MS=0",
                "TF_SERVER_KEEP_NONE_TOOLS=0",
                "TF_SERVER_DSML_NESTED=0",
                "TF_DS_PREIMAGE_MARK=0",
                "TF_DS_TOPK_RADIX_V2=0",
                "TF_DS_TOPK_FUSED_GATHER=0",
                "TF_DS_INDEX_SCORE_U32=0",
                "TF_DS_L2_PERSIST=0",
                "TF_DS_TREE_PDL=0",
                "TF_DS_LOOP_PDL=0",
                "TF_DS_PROMPT_CACHE_TRIE=0",
                "TF_DS_SPILL_TRIE=0",
                "TF_DS_SLAB_FAST_PLACE=0",
                "TF_DS_TOK_FAST=0",
                "TF_DS_VISION_FAST=0",
                "TF_DS_SUFFIX_FLAT=0",
                "TF_DS_DENSE_V4=0",
                "TF_DS_SPARSE_MLA_EF=0",
                "TF_DS_VISION_PAR_PREP=0",
                "TF_DS_VISION_ASYNC=0",
                "TF_DS_VISION_DP2=0",
                "TF_DS_ENGRAM_ASYNC_COMM=0",
                "TF_DS_SPILL_CHUNK_ENGINE=0",
                "TF_DS_SPILL_CHUNK_AIO=0",
                "TF_DS_SPILL_CHUNK_COMPACT=0",
                "TF_DS_TFQ3_FP8_GU_OPT=0",
                "TF_DS_GRAMMAR_SPEC=0",
                "TF_DS_GRAMMAR_SPEC_PRUNE=0",
                "TF_SERVER_DSML_HOLD_MAX_BYTES=0",
                "TF_SERVER_SSE_DATA_KEEPALIVE_S=0",
                "TF_DS_REP_GUARD=0",
            ):
                self.assertIn(zero_flag, toks_off)

            # Verify no spill mount/dir when NVME_SPILL_GIB=0, and looping D=3 + carveout + LiteTree in start_1214.sh
            cfg_loop = ClusterConfig(
                nvme_spill_gib=0,
                experimental_looping=True,
                loop_mode="auto",
                loop_depth=3,
                loop_adapter_dir="/srv/models/sushi-dsv41-loop-v1",
                litetree_path="/srv/models/litetree_dspark_v1.bin",
                enable_carveout=True,
            )
            cfg_loop_path = Path(td) / "config_loop.env"
            cfg_loop.save_env(cfg_loop_path)
            res_loop = subprocess.run(
                [str(ROOT / "scripts" / "start_1214.sh"), "--config", str(cfg_loop_path), "--runtime", "podman", "--dry-run"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res_loop.returncode, 0, res_loop.stderr)
            toks_loop = shlex.split(res_loop.stdout, comments=True)
            self.assertIn("TF_DS_SPILL_GIB=0", toks_loop)
            self.assertNotIn("TF_DS_SPILL_DIR=/spill", toks_loop)
            self.assertIn("TF_DS_LOOP_DEPTH=3", toks_loop)
            self.assertIn("TF_DS_LOOP_AUTO_ONLY=1", toks_loop)
            self.assertIn("TF_DS_LOOP_THINK_ONLY=1", toks_loop)
            self.assertIn("TF_DS_LOOP_MIN_THINK_TOKENS=128", toks_loop)
            self.assertIn("TF_DS_R63B_TREE3=1", toks_loop)
            self.assertIn("TF_DS_R66_LITETREE_PATH=/litetree/litetree_dspark_v1.bin", toks_loop)
            self.assertIn("TF_CUDA_CARVEOUT=1", toks_loop)


class RuntimeCommandGenerationTests(unittest.TestCase):
    def test_resolve_runtime_podman_default_docker_optional_and_auto(self) -> None:
        self.assertEqual(resolve_runtime("podman").flavor, "podman")
        self.assertEqual(resolve_runtime("docker").flavor, "docker")
        # Auto prefers podman when both exist
        rt_both = resolve_runtime("auto", which_fn=lambda name: f"/usr/bin/{name}")
        self.assertEqual(rt_both.flavor, "podman")
        # Auto falls back to docker when podman is absent
        rt_docker_only = resolve_runtime("auto", which_fn=lambda name: "/usr/bin/docker" if name == "docker" else None)
        self.assertEqual(rt_docker_only.flavor, "docker")
        # Auto defaults to podman when neither is installed locally
        rt_none = resolve_runtime("auto", which_fn=lambda _name: None)
        self.assertEqual(rt_none.flavor, "podman")

    def test_podman_vs_docker_rank0_and_rank1_flags_and_rc25_defaults(self) -> None:
        cfg = ClusterConfig()
        rt_podman = resolve_runtime("podman")
        r0_p = build_rank0_run_argv(cfg, rt_podman, api_key_host_path="/tmp/fake-api-key", repo_root=ROOT)
        r1_p = build_rank1_run_argv(cfg, rt_podman, repo_root=ROOT)

        self.assertEqual(r0_p[0], "podman")
        self.assertIn("nvidia.com/gpu=all", r0_p)
        self.assertIn("label=disable", r0_p)
        self.assertNotIn("--gpus", r0_p)

        # Verify v1214-spark-rc2.5+ 1M ctx, 4.19M KV pool, 3 GiB RAM cache, slab headroom, grid, vision cache, interleave, symmetric spill, rc2.4 hardening/UMA reclaim, and all certified flags
        for cmd in (r0_p, r1_p):
            self.assertIn("TF_DS_WINDOW=1048576", cmd)
            self.assertIn("TF_DS_POOL=4194304", cmd)
            self.assertIn("TF_DS_KV_SHARD=0", cmd)
            self.assertIn("TF_DS_PROMPT_CACHE_GIB=3", cmd)
            self.assertIn("TF_DS_PROMPT_CACHE_GRID=512", cmd)
            self.assertIn("TF_DS_DECODE_CACHE_COMMIT=1", cmd)
            self.assertIn("TF_DS_SLAB_INIT_HEADROOM=16384", cmd)
            self.assertIn("TF_DS_PREFILL_INTERLEAVE_CHUNK=1024", cmd)
            self.assertIn("TF_DS_PREFILL_INTERLEAVE_MS=50", cmd)
            self.assertIn("TF_DS_VISION_PREP_CACHE=1", cmd)
            self.assertIn("TF_DS_VISION_PREP_CACHE_MIB=256", cmd)
            self.assertIn("NCCL_MAX_NCHANNELS=4", cmd)
            self.assertIn("NCCL_BUFFSIZE=2097152", cmd)
            self.assertIn("NCCL_PROTO=Simple", cmd)
            self.assertIn("MALLOC_ARENA_MAX=2", cmd)
            self.assertIn("MALLOC_MMAP_THRESHOLD_=131072", cmd)
            self.assertIn("MALLOC_TRIM_THRESHOLD_=131072", cmd)
            self.assertIn("TF_DS_ENGRAM_AIO_TIMEOUT_MS=30000", cmd)
            self.assertIn("TF_SERVER_KEEP_NONE_TOOLS=1", cmd)
            self.assertIn("TF_SERVER_DSML_NESTED=1", cmd)
            self.assertIn("TF_DS_PREIMAGE_MARK=1", cmd)
            for rc25_flag in (
                "TF_DS_TOPK_RADIX_V2=1",
                "TF_DS_TOPK_FUSED_GATHER=1",
                "TF_DS_INDEX_SCORE_U32=1",
                "TF_DS_L2_PERSIST=1",
                "TF_DS_TREE_PDL=1",
                "TF_DS_LOOP_PDL=1",
                "TF_DS_PROMPT_CACHE_TRIE=1",
                "TF_DS_SPILL_TRIE=1",
                "TF_DS_SLAB_FAST_PLACE=1",
                "TF_DS_TOK_FAST=1",
                "TF_DS_VISION_FAST=1",
                "TF_DS_SUFFIX_FLAT=1",
                "TF_DS_DENSE_V4=1",
                "TF_DS_SPARSE_MLA_EF=1",
                "TF_DS_VISION_PAR_PREP=1",
                "TF_DS_VISION_ASYNC=1",
                "TF_DS_VISION_DP2=1",
                "TF_DS_ENGRAM_ASYNC_COMM=1",
                "TF_DS_SPILL_CHUNK_ENGINE=1",
                "TF_DS_SPILL_CHUNK_AIO=1",
                "TF_DS_SPILL_CHUNK_COMPACT=1",
                "TF_DS_TFQ3_FP8_GU_OPT=1",
                "TF_DS_GRAMMAR_SPEC=1",
                "TF_DS_GRAMMAR_SPEC_PRUNE=1",
                "TF_SERVER_DSML_HOLD_MAX_BYTES=131072",
                "TF_SERVER_SSE_DATA_KEEPALIVE_S=15",
                "TF_DS_REP_GUARD=1",
            ):
                self.assertIn(rc25_flag, cmd)
            self.assertIn("TF_DS_SPILL_DIR=/spill", cmd)
            self.assertIn("TF_DS_SPILL_GIB=128", cmd)
            self.assertIn("TF_DS_SPILL_MIN_TOKENS=4096", cmd)
            self.assertIn("TF_DS_ENGINE_ID=tensorfold@v1214-spark-rc2.9", cmd)
            self.assertIn("TF_DS_TFQ3_FP8_DIR=/tfpw", cmd)
            self.assertIn("--spill-min-tokens", cmd)
            self.assertIn("4096", cmd)
            self.assertIn("/srv/models/dsv41-1214-spill:/spill:rw", cmd)
            self.assertFalse(any("TF_DS_EXPERT_TOPP" in tok for tok in cmd))
            self.assertFalse(any("TF_DS_LOOP_DIR" in tok for tok in cmd))
            for dropped in (
                "TF_DS_WEIGHT_ARENA_PACK",
                "TF_DS_COPY_RING",
                "TF_DS_TREE_INDIRECT_LEAVES",
                "TF_DS_DENSE_EF",
                "TF_DS_TFQ3_PERSISTENT",
                "TF_DS_TFQ3_LPT_SORT",
                "TF_DS_TFQ3_FP8_EF",
                "TF_DS_TFQ3_FP8_DN_OPT",
                "TF_DS_TFQ3_FP8_PDL",
                "TF_DS_GRAMMAR_SPEC_FORCED",
            ):
                self.assertFalse(any(dropped in tok for tok in cmd))

        self.assertIn("--spill-dir", r0_p)
        self.assertIn("--spill-gib", r0_p)
        self.assertIn("1048576", r0_p)
        self.assertIn("4194304", r1_p)
        # API key mounted as secret file, never inline
        self.assertIn("/tmp/fake-api-key:/run/secrets/tensorfold-api-key:ro", r0_p)
        self.assertIn("/run/secrets/tensorfold-api-key", r0_p)

        # Docker flavor switches GPU flags cleanly
        rt_docker = resolve_runtime("docker")
        r0_d = build_rank0_run_argv(cfg, rt_docker, api_key_host_path="/tmp/fake-api-key", repo_root=ROOT)
        self.assertEqual(r0_d[0], "docker")
        self.assertIn("--gpus", r0_d)
        self.assertNotIn("nvidia.com/gpu=all", r0_d)

    def test_experimental_looping_d2_and_d3_litetree_and_carveout(self) -> None:
        cfg = ClusterConfig(
            experimental_looping=True,
            loop_mode="auto",
            loop_depth=3,
            loop_adapter_dir="/srv/models/sushi-dsv41-loop-v1",
            litetree_path="/srv/models/litetree_dspark_v1.bin",
            enable_carveout=True,
        )
        self.assertEqual(cfg.validate(), [])
        rt = resolve_runtime("podman")
        r0 = build_rank0_run_argv(cfg, rt, api_key_host_path="/tmp/k", repo_root=ROOT)
        r1 = build_rank1_run_argv(cfg, rt, repo_root=ROOT)

        for cmd in (r0, r1):
            self.assertIn("/srv/models/sushi-dsv41-loop-v1:/loop-adapter:ro", cmd)
            self.assertIn("/srv/models/litetree_dspark_v1.bin:/litetree/litetree_dspark_v1.bin:ro", cmd)
            self.assertIn("TF_DS_R66_LITETREE_PATH=/litetree/litetree_dspark_v1.bin", cmd)
            self.assertIn("TF_DS_LOOP_DIR=/loop-adapter", cmd)
            self.assertIn("TF_DS_LOOP_MODE=auto", cmd)
            self.assertIn("TF_DS_LOOP_DEPTH=3", cmd)
            self.assertIn("TF_DS_LOOP_AUTO_ONLY=1", cmd)
            self.assertIn("TF_DS_LOOP_THINK_ONLY=1", cmd)
            self.assertIn("TF_DS_LOOP_MIN_THINK_TOKENS=128", cmd)
            self.assertIn("TF_DS_R63B_TREE3=1", cmd)
            self.assertIn("TF_DS_TREE_MVT_DEPTH=1", cmd)
            self.assertIn("TF_DS_TREE_MVT_KEYED=0", cmd)
            self.assertIn("TF_DS_TREE_MVT_T3_BASE=3848", cmd)
            self.assertIn("TF_DS_TREE_MVT_T3_DELTA=600", cmd)
            self.assertIn("/dev/dri/card0", cmd)
            self.assertIn("TF_CUDA_CARVEOUT=1", cmd)

        # Verify TF_DS_TREE_MAX_STREAMS is always capped at 4 even when STREAMS > 4 (tree_spec.zig max_tree_streams = 4)
        cfg_6 = ClusterConfig(streams=6)
        env_6 = build_serving_env_map(cfg_6, repo_root=ROOT)
        self.assertEqual(env_6["TF_DS_STREAMS"], "6")
        self.assertEqual(env_6["TF_DS_TREE_MAX_STREAMS"], "4")
        cfg_6_loop = ClusterConfig(
            streams=6,
            experimental_looping=True,
            loop_mode="auto",
            loop_depth=2,
            loop_adapter_dir="/srv/models/sushi-dsv41-loop-v1",
        )
        env_6_loop = build_serving_env_map(cfg_6_loop, repo_root=ROOT)
        self.assertEqual(env_6_loop["TF_DS_STREAMS"], "6")
        self.assertEqual(env_6_loop["TF_DS_TREE_MAX_STREAMS"], "4")
        with tempfile.TemporaryDirectory() as td:
            p6 = Path(td) / "streams6.env"
            cfg_6.save_env(p6)
            res_6 = subprocess.run(
                [str(ROOT / "scripts" / "start_1214.sh"), "--config", str(p6), "--runtime", "podman", "--dry-run"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res_6.returncode, 0, res_6.stderr)
            toks_6 = shlex.split(res_6.stdout, comments=True)
            self.assertIn("TF_DS_STREAMS=6", toks_6)
            self.assertIn("TF_DS_TREE_MAX_STREAMS=4", toks_6)

    def test_build_engine_and_rank_cache_commands_podman_and_docker(self) -> None:
        for flavor in ("podman", "docker"):
            rt = resolve_runtime(flavor)
            bld = build_engine_image_argv(
                rt,
                containerfile=ROOT / "engine" / "Containerfile",
                context_dir=ROOT / "engine",
                image_tag="localhost/tensorfold-dsv41:v1214-spark-rc2.9",
                fork_url="https://github.com/Gdetrane/TensorFold.git",
                fork_tag="v1214-spark-rc2.9",
            )
            self.assertEqual(bld[:2], [flavor, "build"])
            self.assertIn("TENSORFOLD_FORK_TAG=v1214-spark-rc2.9", bld)

            rc = build_rank_cache_argv(
                rt,
                image="localhost/tensorfold-dsv41:v1214-spark-rc2.9",
                model_dir="/srv/models/ckpt",
                out_dir="/srv/models/rc",
                rank=0,
            )
            self.assertEqual(rc[0], flavor)
            if flavor == "podman":
                self.assertIn("--security-opt", rc)
            else:
                self.assertNotIn("--security-opt", rc)

    def test_engine_containerfile_matches_audited_v1214_spark_rc25_build_contract(self) -> None:
        text = (ROOT / "engine" / "Containerfile").read_text(encoding="utf-8")
        # Pinned Zig 0.17.0 with SHA-256 verification and repo-root zig build
        self.assertIn("ARG ZIG_VERSION=0.17.0", text)
        self.assertIn("9e8d11661d4ae3bd57702a3832781e23ad151dde5798e16a5ccd503f65234ff8", text)
        self.assertIn("1cbe9df9f27e6b78d14ccbca43b6703a404ef79ef1c463de901d7f088d4e2026", text)
        self.assertIn("ARG TENSORFOLD_FORK_URL=https://github.com/Gdetrane/TensorFold.git", text)
        self.assertIn("ARG TENSORFOLD_FORK_TAG=v1214-spark-rc2.9", text)
        self.assertIn('TF_DS_DENSE3_FATBIN="/opt/tensorfold/kernels/dsv41_dense3_v4.fatbin"', text)
        env_fp8 = (ROOT / "engine" / "env.direct-fp8-1214.example").read_text(encoding="utf-8")
        for expected_line in (
            "TF_DS_R66_HEDGE=1",
            "TF_DS_R66_HEDGE_W=0.50",
            "TF_DS_MARKOV_Q8=1",
            "TF_DS_DECODE_CACHE_COMMIT=1",
            "TF_DS_PROMPT_CACHE_GRID=512",
            "TF_DS_VISION_PREP_CACHE=1",
            "TF_DS_VISION_PREP_CACHE_MIB=256",
            "TF_DS_PREFILL_INTERLEAVE_CHUNK=1024",
            "TF_DS_PREFILL_INTERLEAVE_MS=50",
            "TF_DS_SLAB_INIT_HEADROOM=16384",
            "TF_DS_LOOP_AUTO_ONLY=1",
            "TF_DS_LOOP_THINK_ONLY=1",
            "TF_DS_LOOP_MIN_THINK_TOKENS=128",
            "TF_DS_SPILL_MIN_TOKENS=4096",
            "NCCL_MAX_NCHANNELS=4",
            "NCCL_BUFFSIZE=2097152",
            "NCCL_PROTO=Simple",
            "MALLOC_ARENA_MAX=2",
            "MALLOC_MMAP_THRESHOLD_=131072",
            "MALLOC_TRIM_THRESHOLD_=131072",
            "TF_DS_ENGRAM_AIO_TIMEOUT_MS=30000",
            "TF_SERVER_KEEP_NONE_TOOLS=1",
            "TF_SERVER_DSML_NESTED=1",
            "TF_DS_PREIMAGE_MARK=1",
            "TF_DS_TOPK_RADIX_V2=1",
            "TF_DS_TOPK_FUSED_GATHER=1",
            "TF_DS_INDEX_SCORE_U32=1",
            "TF_DS_L2_PERSIST=1",
            "TF_DS_TREE_PDL=1",
            "TF_DS_LOOP_PDL=1",
            "TF_DS_PROMPT_CACHE_TRIE=1",
            "TF_DS_SPILL_TRIE=1",
            "TF_DS_SLAB_FAST_PLACE=1",
            "TF_DS_TOK_FAST=1",
            "TF_DS_VISION_FAST=1",
            "TF_DS_SUFFIX_FLAT=1",
            "TF_DS_DENSE_V4=1",
            "TF_DS_SPARSE_MLA_EF=1",
            "TF_DS_VISION_PAR_PREP=1",
            "TF_DS_VISION_ASYNC=1",
            "TF_DS_VISION_DP2=1",
            "TF_DS_ENGRAM_ASYNC_COMM=1",
            "TF_DS_SPILL_CHUNK_ENGINE=1",
            "TF_DS_SPILL_CHUNK_AIO=1",
            "TF_DS_SPILL_CHUNK_COMPACT=1",
            "TF_DS_TFQ3_FP8_GU_OPT=1",
            "TF_DS_GRAMMAR_SPEC=1",
            "TF_DS_GRAMMAR_SPEC_PRUNE=1",
            "TF_SERVER_DSML_HOLD_MAX_BYTES=131072",
            "TF_SERVER_SSE_DATA_KEEPALIVE_S=15",
            "TF_DS_REP_GUARD=1",
        ):
            self.assertIn(expected_line, env_fp8)
        for dropped in (
            "TF_DS_WEIGHT_ARENA_PACK",
            "TF_DS_COPY_RING",
            "TF_DS_TREE_INDIRECT_LEAVES",
            "TF_DS_DENSE_EF",
            "TF_DS_TFQ3_PERSISTENT",
            "TF_DS_TFQ3_LPT_SORT",
            "TF_DS_TFQ3_FP8_EF",
            "TF_DS_TFQ3_FP8_DN_OPT",
            "TF_DS_TFQ3_FP8_PDL",
            "TF_DS_GRAMMAR_SPEC_FORCED",
        ):
            self.assertNotIn(dropped, env_fp8)
        self.assertIn("-Dnvcc=/usr/local/cuda/bin/nvcc", text)
        self.assertIn('-Dsm="${SM}"', text)
        self.assertIn("-Doptimize=fast", text)
        self.assertIn("install native", text)
        self.assertNotIn("zig/build.zig", text)
        self.assertNotIn("-Dcuda-arch", text)
        self.assertIn("build_spark_kernels.sh /opt/tensorfold/kernels", text)
        # All 11 audited external runtime sm_121 fatbin env defaults baked in (dsv41_dense3_v4.fatbin bundles v3+v4)
        for fatbin_env in (
            "TF_DS_TFQ3_FATBIN",
            "TF_DS_TFQ3_JOIN_FATBIN",
            "TF_DS_DENSE3_FATBIN",
            "TF_DS_PFDENSE_FATBIN",
            "TF_DS_X3PF_FATBIN",
            "TF_DS_PREFILL_MOE_FATBIN",
            "TF_DS_MHC_PF_FATBIN",
            "TF_DS_INDEX_SCORE_FATBIN",
            "TF_DS_SPARSE_MLA_FATBIN",
            "TF_DS_ENGRAM_FATBIN",
            "TF_DS_TREE_FATBIN",
        ):
            self.assertIn(f'{fatbin_env}="/opt/tensorfold/kernels/', text)

    def test_runtime_hardening_spill_min_free_rep_guard_profile_overrides_and_clean_disable(self) -> None:
        # P0-04 / P0-05: SPILL_MIN_FREE_GIB, rep-guard thresholds, and extra env_overrides on BOTH ranks
        cfg = ClusterConfig(
            nvme_spill_gib=512,
            spill_min_free_gib=100,
            tf_ds_rep_guard=True,
            tf_ds_rep_guard_min_tokens=256,
            tf_ds_rep_guard_min_reps=10,
            env_overrides={
                "TF_DS_DENSE_V3": "0",
                "TF_DS_R66_HEDGE": "0",
                "TF_DS_ROUND_MS": "21.60,22.00",
            },
        )
        rt = resolve_runtime("podman")
        r0 = build_rank0_run_argv(cfg, rt, api_key_host_path="/tmp/k", repo_root=ROOT)
        r1 = build_rank1_run_argv(cfg, rt, repo_root=ROOT)

        for cmd in (r0, r1):
            self.assertIn("TF_DS_SPILL_MIN_FREE_GIB=100", cmd)
            self.assertIn("--spill-min-free-gib", cmd)
            self.assertIn("100", cmd)
            self.assertIn("TF_DS_REP_GUARD=1", cmd)
            self.assertIn("TF_DS_REP_GUARD_MIN_TOKENS=256", cmd)
            self.assertIn("TF_DS_REP_GUARD_MIN_REPS=10", cmd)
            self.assertIn("TF_DS_DENSE_V3=0", cmd)
            self.assertIn("TF_DS_R66_HEDGE=0", cmd)
            self.assertIn("TF_DS_ROUND_MS=21.60,22.00", cmd)

        # Default spill_min_free_gib=None omits --spill-min-free-gib & TF_DS_SPILL_MIN_FREE_GIB
        cfg_default = ClusterConfig()
        r0_def = build_rank0_run_argv(cfg_default, rt, api_key_host_path="/tmp/k", repo_root=ROOT)
        self.assertNotIn("--spill-min-free-gib", r0_def)
        self.assertFalse(any(t.startswith("TF_DS_SPILL_MIN_FREE_GIB=") for t in r0_def))

        # P1-06: NVME_SPILL_GIB=0 cleanly omits ALL 16 SPILL_DISABLE_CLEAR_KEYS and rep-guard OFF omits min_tokens/reps
        cfg_zero = ClusterConfig(nvme_spill_gib=0, tf_ds_rep_guard=False)
        env_zero = build_serving_env_map(cfg_zero, repo_root=ROOT)
        self.assertEqual(env_zero["TF_DS_SPILL_GIB"], "0")
        for cleared in SPILL_DISABLE_CLEAR_KEYS:
            self.assertNotIn(cleared, env_zero, f"Residual spill key {cleared} must be cleared when NVME_SPILL_GIB=0")
        self.assertEqual(env_zero["TF_DS_REP_GUARD"], "0")
        self.assertNotIn("TF_DS_REP_GUARD_MIN_TOKENS", env_zero)
        self.assertNotIn("TF_DS_REP_GUARD_MIN_REPS", env_zero)

        # P0-10: Missing ENV_PROFILE fails fast with FileNotFoundError
        cfg_bad_prof = ClusterConfig(env_profile="engine/nonexistent-profile.example")
        with self.assertRaises(FileNotFoundError):
            build_serving_env_map(cfg_bad_prof, repo_root=ROOT)

    def test_unified_runtime_resolution_rejects_conflicts_and_infers_cmd_flavor(self) -> None:
        # P0-09: auto + /usr/bin/docker resolves docker even when podman is installed
        rt_auto_doc = resolve_runtime(
            "auto",
            explicit_cmd="/usr/bin/docker",
            which_fn=lambda n: f"/usr/bin/{n}",
        )
        self.assertEqual(rt_auto_doc.flavor, "docker")
        self.assertEqual(rt_auto_doc.executable, "/usr/bin/docker")

        # Contradictory explicit flavor + cmd fails fast
        with self.assertRaises(ValueError):
            resolve_runtime("docker", explicit_cmd="/usr/bin/podman")
        with self.assertRaises(ValueError):
            resolve_runtime("podman", explicit_cmd="/usr/bin/docker")
        with self.assertRaises(ValueError):
            resolve_runtime("podman", explicit_cmd="podman --remote")

        # Opaque custom wrapper preserves explicit flavor
        rt_wrap = resolve_runtime("docker", explicit_cmd="/opt/custom-rt")
        self.assertEqual(rt_wrap.flavor, "docker")
        self.assertEqual(rt_wrap.executable, "/opt/custom-rt")

    def test_image_transfer_spec_streaming_pipeline_and_ipv6_urls(self) -> None:
        rt = resolve_runtime("podman")
        spec = build_image_transfer_spec(
            rt,
            image_tag="localhost/tensorfold-dsv41:v1214-spark-rc2.9",
            worker="ops@198.51.100.11",
        )
        self.assertEqual(spec.save_argv, ("podman", "save", "localhost/tensorfold-dsv41:v1214-spark-rc2.9"))
        self.assertEqual(spec.load_ssh_argv[-3:], ("ops@198.51.100.11", "podman", "load"))
        self.assertIn("podman save", spec.pipeline_display)
        self.assertIn("| ssh ", spec.pipeline_display)

        # Unsafe remote token rejected by build_ssh_raw_argv
        with self.assertRaises(ValueError):
            build_ssh_raw_argv("ops@198.51.100.11", ["podman;rm -rf /"])

        # Real SubprocessRunner.run_pipeline streams stdout -> stdin and propagates both source & dest failures
        runner = SubprocessRunner()
        res_ok = runner.run_pipeline(
            [sys.executable, "-c", "import sys; sys.stdout.write('hello-stream\\n')"],
            [sys.executable, "-c", "import sys; data = sys.stdin.read(); sys.stdout.write(data.upper())"],
        )
        self.assertEqual(res_ok.returncode, 0)
        self.assertEqual(res_ok.stdout.strip(), "HELLO-STREAM")

        res_src_fail = runner.run_pipeline(
            [sys.executable, "-c", "import sys; sys.stderr.write('save boom\\n'); sys.exit(7)"],
            [sys.executable, "-c", "import sys; sys.stdin.read()"],
        )
        self.assertEqual(res_src_fail.returncode, 7)
        self.assertIn("save boom", res_src_fail.stderr)

        # IPv6 & wildcard URL formatting (P2-10)
        self.assertEqual(format_http_url("::1", 8888, "/health"), "http://[::1]:8888/health")
        self.assertEqual(format_http_url("::", 8888, "/health", for_local_probe=True), "http://[::1]:8888/health")
        self.assertEqual(format_http_url("0.0.0.0", 8888, "/health", for_local_probe=True), "http://127.0.0.1:8888/health")

    def test_posix_stop_script_under_real_bash_zsh_fish_tolerates_missing_and_fails_on_error(self) -> None:
        # P0-08: real execution of build_posix_stop_script under every installed login shell (bash/zsh/fish)
        not_found_script = build_posix_stop_script(
            [sys.executable, "-c", "import sys; sys.stderr.write('Error: no such container: demo\\n'); sys.exit(1)"]
        )
        real_err_script = build_posix_stop_script(
            [sys.executable, "-c", "import sys; sys.stderr.write('Error: permission denied\\n'); sys.exit(126)"]
        )
        tested = 0
        for shell_name in ("bash", "zsh", "fish"):
            shell_bin = shutil.which(shell_name)
            if not shell_bin:
                continue
            tested += 1
            p_ok = subprocess.run(
                [shell_bin, "-c", "/bin/sh"],
                input=not_found_script,
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            self.assertEqual(p_ok.returncode, 0, f"{shell_name} should tolerate missing container: {p_ok.stderr}")

            p_err = subprocess.run(
                [shell_bin, "-c", "/bin/sh"],
                input=real_err_script,
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            self.assertEqual(p_err.returncode, 126, f"{shell_name} must propagate real stop failure")
            self.assertIn("permission denied", p_err.stderr)
        self.assertGreaterEqual(tested, 1)

        # evaluate_stop_results parity
        ok_nf, errs_nf = evaluate_stop_results(
            CommandResult(1, "", "Error: No container with name or ID foo found"),
            CommandResult(1, "", "Error response from daemon: No such container: foo"),
            worker="ops@198.51.100.11",
        )
        self.assertTrue(ok_nf, errs_nf)
        ok_err, errs_err = evaluate_stop_results(
            CommandResult(0, "foo\n", ""),
            CommandResult(255, "", "ssh: connect to host 198.51.100.11 port 22: Connection refused"),
            worker="ops@198.51.100.11",
        )
        self.assertFalse(ok_err)
        self.assertTrue(any("Connection refused" in e for e in errs_err))

    def test_config_env_example_matches_cluster_config_defaults_exactly(self) -> None:
        # P1-11: verify scripts/config.env.example matches ClusterConfig() defaults 100%
        example_cfg = ClusterConfig.load(ROOT / "scripts" / "config.env.example")
        default_cfg = ClusterConfig()
        self.assertEqual(example_cfg.to_dict(), default_cfg.to_dict())
        self.assertEqual(example_cfg.validate(repo_root=ROOT), [])

    def test_bash_start_and_stop_config_parity_validation_and_clean_spill_disable(self) -> None:
        start_sh = str(ROOT / "scripts" / "start_1214.sh")
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)

            # 1. Exact Python vs Bash parity with export, quotes, inline comments, booleans, SPILL_MIN_FREE_GIB, rep-guard, overrides
            cfg_file = root / "parity.env"
            cfg_file.write_text(
                'export WORKER="ops@198.51.100.22" # inline comment\n'
                "CONTAINER_RUNTIME=PODMAN\n"
                "NVME_SPILL_GIB=512\n"
                "SPILL_MIN_FREE_GIB=100\n"
                "TF_DS_REP_GUARD=true\n"
                "TF_DS_REP_GUARD_MIN_TOKENS=256\n"
                "TF_DS_REP_GUARD_MIN_REPS=10\n"
                "TF_DS_DENSE_V3=false # profile toggle override\n"
                'TF_DS_ROUND_MS="21.60,22.00" # quoted value\n'
                "TF_DS_R66_HEDGE=no\n",
                encoding="utf-8",
            )
            res_ok = subprocess.run([start_sh, "--config", str(cfg_file), "--dry-run"], capture_output=True, text=True, check=False)
            self.assertEqual(res_ok.returncode, 0, res_ok.stderr)
            toks = shlex.split(res_ok.stdout, comments=True)
            for want in (
                "TF_DS_SPILL_MIN_FREE_GIB=100",
                "--spill-min-free-gib",
                "100",
                "TF_DS_REP_GUARD=1",
                "TF_DS_REP_GUARD_MIN_TOKENS=256",
                "TF_DS_REP_GUARD_MIN_REPS=10",
                "TF_DS_DENSE_V3=0",
                "TF_DS_ROUND_MS=21.60,22.00",
                "TF_DS_R66_HEDGE=0",
            ):
                self.assertIn(want, toks, f"Expected {want!r} in start_1214.sh dry-run output")

            # 2. NVME_SPILL_GIB=0 clears ALL 16 SPILL_DISABLE_CLEAR_KEYS in start_1214.sh (P1-06)
            cfg_zero = root / "zero.env"
            ClusterConfig(nvme_spill_gib=0, tf_ds_rep_guard=False).save_env(cfg_zero)
            res_zero = subprocess.run([start_sh, "--config", str(cfg_zero), "--dry-run"], capture_output=True, text=True, check=False)
            self.assertEqual(res_zero.returncode, 0, res_zero.stderr)
            toks_zero = shlex.split(res_zero.stdout, comments=True)
            self.assertIn("TF_DS_SPILL_GIB=0", toks_zero)
            for cleared in SPILL_DISABLE_CLEAR_KEYS:
                self.assertFalse(
                    any(t.startswith(f"{cleared}=") for t in toks_zero),
                    f"start_1214.sh leaked residual spill key {cleared}",
                )
            self.assertFalse(any(t.startswith("TF_DS_REP_GUARD_MIN_TOKENS=") for t in toks_zero))
            self.assertFalse(any(t.startswith("TF_DS_REP_GUARD_MIN_REPS=") for t in toks_zero))

            # 3. Hard validation parity: every invalid config rejected by Python must also fail in start_1214.sh
            invalid_cases = {
                "spill_512_no_chunk": "NVME_SPILL_GIB=512\nTF_DS_SPILL_CHUNK_ENGINE=0\n",
                "missing_env_profile": "ENV_PROFILE=engine/does-not-exist.example\n",
                "runtime_conflict": "CONTAINER_RUNTIME=docker\nCONTAINER_CMD=/usr/bin/podman\n",
                "worker_conflict": "WORKER=alice@198.51.100.11\nSSH_USER=bob\n",
                "loop_depth_4": "LOOP_DEPTH=4\n",
                "adapter_1017_case": "LOOP_ADAPTER_DIR=/srv/models/R5a_000300\n",
                "bad_bool": "TF_DS_REP_GUARD=-5\n",
            }
            for name, content in invalid_cases.items():
                p = root / f"{name}.env"
                p.write_text(content, encoding="utf-8")
                res = subprocess.run([start_sh, "--config", str(p), "--dry-run"], capture_output=True, text=True, check=False)
                self.assertNotEqual(res.returncode, 0, f"start_1214.sh should reject {name}")

    def test_bash_start_rollback_trap_custom_cmd_preservation_and_stop_error_propagation(self) -> None:
        # P0-07 / P0-08 / P0-09: real execution of start_1214.sh and stop_1214.sh with fake container binary + ssh
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bin_dir = root / "bin"
            bin_dir.mkdir()
            log_file = root / "events.log"
            key_file = root / "api-key"

            # Fake custom container wrapper (opaque name -> allowed with CONTAINER_RUNTIME=podman)
            fake_rt = bin_dir / "my-custom-rt"
            fake_rt.write_text(
                f"""#!/usr/bin/env bash
printf 'LOCAL:%s\\n' "$*" >> {shlex.quote(str(log_file))}
case "$1" in
  image)
    exit 0
    ;;
  rm)
    if [[ "${{FAKE_LOCAL_RM_MODE:-ok}}" == "not_found" ]]; then
      echo "Error: no such container: $3" >&2
      exit 1
    elif [[ "${{FAKE_LOCAL_RM_MODE:-ok}}" == "fail" ]]; then
      echo "Error: permission denied removing container" >&2
      exit 126
    fi
    exit 0
    ;;
  run)
    if [[ "${{FAKE_RANK0_FAIL:-0}}" == "1" ]]; then
      echo "rank0 simulated launch failure" >&2
      exit 1
    fi
    echo "fake-head-cid"
    exit 0
    ;;
  logs)
    echo "fake-head-log-line"
    exit 0
    ;;
  inspect)
    echo "true"
    exit 0
    ;;
esac
exit 0
""",
                encoding="utf-8",
            )
            os.chmod(fake_rt, 0o755)

            # Fake ssh capturing worker script stdin and simulating remote success/failure
            fake_ssh = bin_dir / "ssh"
            fake_ssh.write_text(
                f"""#!/usr/bin/env bash
script="$(cat)"
printf 'SSH_SCRIPT:%s\\n' "$(printf '%s' "$script" | tr '\\n' ';')" >> {shlex.quote(str(log_file))}
if [[ "$script" == *"rm -f"* ]]; then
  if [[ "${{FAKE_REMOTE_RM_MODE:-ok}}" == "not_found" ]]; then
    echo "Error: no such container" >&2
    exit 1
  elif [[ "${{FAKE_REMOTE_RM_MODE:-ok}}" == "ssh_fail" ]]; then
    echo "ssh: Connection timed out" >&2
    exit 255
  fi
fi
if [[ "$script" == *"logs --tail"* ]]; then
  echo "fake-worker-log-line"
fi
exit 0
""",
                encoding="utf-8",
            )
            os.chmod(fake_ssh, 0o755)

            cfg_path = root / "config.env"
            ClusterConfig(
                ssh_user="ops",
                worker_addr="198.51.100.11",
                container_runtime="podman",
                container_cmd=str(fake_rt),
                api_key_file=str(key_file),
                port=1,
            ).save_env(cfg_path)

            base_env = dict(os.environ)
            base_env["PATH"] = f"{bin_dir}:{base_env.get('PATH', '')}"

            # 1. stop_1214.sh tolerates "no such container" -> exit 0
            env_nf = {**base_env, "FAKE_LOCAL_RM_MODE": "not_found", "FAKE_REMOTE_RM_MODE": "not_found"}
            res_nf = subprocess.run(
                [str(ROOT / "scripts" / "stop_1214.sh"), "--config", str(cfg_path)],
                env=env_nf,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res_nf.returncode, 0, res_nf.stderr)

            # 2. stop_1214.sh propagates real SSH error -> exit 1 (P0-08)
            env_ssh_err = {**base_env, "FAKE_REMOTE_RM_MODE": "ssh_fail"}
            res_ssh_err = subprocess.run(
                [str(ROOT / "scripts" / "stop_1214.sh"), "--config", str(cfg_path)],
                env=env_ssh_err,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(res_ssh_err.returncode, 0)
            self.assertIn("Connection timed out", res_ssh_err.stderr)

            # 3. start_1214.sh Rank-0 failure preserves custom CONTAINER_CMD in pre-stop AND rolls back Rank 1 + dumps worker logs (P0-07 / P0-09)
            log_file.write_text("", encoding="utf-8")
            env_r0 = {**base_env, "FAKE_RANK0_FAIL": "1"}
            res_r0 = subprocess.run(
                [str(ROOT / "scripts" / "start_1214.sh"), "--config", str(cfg_path)],
                env=env_r0,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(res_r0.returncode, 0)
            events = log_file.read_text(encoding="utf-8")
            self.assertIn("LOCAL:rm -f tensorfold-dsv41-1214", events)  # custom CONTAINER_CMD used in pre-stop!
            self.assertGreaterEqual(events.count("rm -f 'tensorfold-dsv41-1214'"), 2)  # pre-stop + rollback on worker
            self.assertIn("fake-worker-log-line", res_r0.stderr)
            self.assertTrue(key_file.is_file())
            self.assertEqual(stat.S_IMODE(key_file.stat().st_mode), 0o600)

            # 4. start_1214.sh /health timeout rolls back BOTH head and worker and dumps BOTH logs (P0-07)
            log_file.write_text("", encoding="utf-8")
            env_to = {**base_env, "START_HEALTH_TIMEOUT_S": "1", "START_HEALTH_POLL_S": "1"}
            res_to = subprocess.run(
                [str(ROOT / "scripts" / "start_1214.sh"), "--config", str(cfg_path)],
                env=env_to,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(res_to.returncode, 0)
            self.assertIn("timed out waiting", res_to.stderr)
            self.assertIn("fake-head-log-line", res_to.stderr)
            self.assertIn("fake-worker-log-line", res_to.stderr)
            events_to = log_file.read_text(encoding="utf-8")
            self.assertGreaterEqual(events_to.count("LOCAL:rm -f tensorfold-dsv41-1214"), 2)  # pre-stop + rollback
            self.assertGreaterEqual(events_to.count("rm -f 'tensorfold-dsv41-1214'"), 2)

            # 5. engine/build_engine.sh worker streaming vs --local-only --dry-run (P0-01)
            res_be_push = subprocess.run(
                [str(ROOT / "engine" / "build_engine.sh"), "--config", str(cfg_path), "--runtime", "podman", "--dry-run"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res_be_push.returncode, 0, res_be_push.stderr)
            self.assertIn("save", res_be_push.stdout)
            self.assertIn("load", res_be_push.stdout)

            res_be_local = subprocess.run(
                [str(ROOT / "engine" / "build_engine.sh"), "--config", str(cfg_path), "--local-only", "--dry-run"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res_be_local.returncode, 0, res_be_local.stderr)
            self.assertNotIn(" load", res_be_local.stdout)


if __name__ == "__main__":
    unittest.main()
