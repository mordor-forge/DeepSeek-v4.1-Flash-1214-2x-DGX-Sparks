"""Tests for shell-agnostic SSH (bash/zsh/fish) and Podman/Docker runtime plumbing."""
from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from spark_setup.config import ClusterConfig
from spark_setup.runtime import (
    build_engine_image_argv,
    build_rank0_run_argv,
    build_rank1_run_argv,
    build_rank_cache_argv,
    resolve_runtime,
)
from spark_setup.ssh import (
    build_posix_exec_script,
    build_shell_agnostic_probe_script,
    build_ssh_argv,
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
            self.assertIn("1572864", tokens_podman)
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

        # Verify v1214-spark-rc2.5 1M ctx, 1.5M KV pool, slab headroom, grid, vision cache, interleave, symmetric spill, rc2.4 hardening/UMA reclaim, and all 18 certified rc2.5 flags
        for cmd in (r0_p, r1_p):
            self.assertIn("TF_DS_WINDOW=1048576", cmd)
            self.assertIn("TF_DS_POOL=1572864", cmd)
            self.assertIn("TF_DS_KV_SHARD=0", cmd)
            self.assertIn("TF_DS_PROMPT_CACHE_GIB=4", cmd)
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
        self.assertIn("1572864", r1_p)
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


if __name__ == "__main__":
    unittest.main()
