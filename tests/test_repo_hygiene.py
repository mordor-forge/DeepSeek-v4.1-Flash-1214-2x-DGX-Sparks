"""Repository hygiene, syntax, and formal-proof integrity tests (stdlib-only)."""
from __future__ import annotations

import json
import py_compile
import re
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

SKIP_DIR_PARTS = {".git", ".worktrees", "__pycache__"}

INTERNAL_ONLY = {
    "AGENTS.md",
    "docs/agents/issue-tracker.md",
    "scripts/export_public_snapshot.sh",
}

FORBIDDEN_PUBLIC = [
    re.compile(r"/home/[a-zA-Z0-9._-]+/"),
    re.compile(r"\.ts\.net\b", re.IGNORECASE),
    re.compile(r"/run/" + r"media/"),
    re.compile(r"\b100\.(6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d+\.\d+\b"),
    re.compile(r"\bfd[0-9a-f]{2}:[0-9a-f]{4}:[0-9a-f]{4}:", re.IGNORECASE),
    re.compile(r"\bGDE-\d+\b"),
    re.compile(r"ghp_[A-Za-z0-9]{20,}"),
    re.compile(r"sk-[A-Za-z0-9]{20,}"),
    re.compile(r"hf_[A-Za-z0-9]{20,}"),
]


class RepoHygieneTests(unittest.TestCase):
    def test_required_files_exist(self) -> None:
        for rel in (
            "LICENSE",
            "NOTICE",
            "CREDITS.md",
            "README.md",
            ".gitignore",
            "model/chat_template.jinja",
            "overlay/exl3_mul1_k5.cu",
            "overlay/build_rank_cache.sh",
            "quantizer/r60_beam_ldlq_v3.cu",
            "engine/Containerfile",
            "engine/build_engine.sh",
            "engine/env.direct-fp8-1214.example",
            "engine/env.looping-experimental.example",
            "scripts/spark-setup",
            "skills/deploy-2x-spark/SKILL.md",
            "docs/HF_MODEL_CARD.md",
            "docs/tuning-and-tradeoffs.md",
            "docs/hf-upload-plan.md",
        ):
            self.assertTrue((ROOT / rel).is_file(), f"Missing required file: {rel}")

    def test_agents_md_budget(self) -> None:
        agents = ROOT / "AGENTS.md"
        if not agents.is_file():
            return  # Stripped in sanitized public snapshot
        text = agents.read_text(encoding="utf-8")
        self.assertLessEqual(len(text), 3000, f"AGENTS.md exceeds 3000 chars ({len(text)})")
        self.assertEqual((ROOT / "CLAUDE.md").read_text(encoding="utf-8").strip(), "@AGENTS.md")

    def test_python_files_compile(self) -> None:
        py_files = sorted(
            p
            for p in ROOT.rglob("*.py")
            if not (SKIP_DIR_PARTS & set(p.relative_to(ROOT).parts))
        )
        self.assertGreaterEqual(len(py_files), 6)
        with tempfile.TemporaryDirectory() as td:
            for idx, p in enumerate(py_files):
                py_compile.compile(str(p), cfile=str(Path(td) / f"f{idx}.pyc"), doraise=True)

    def test_shell_scripts_syntax(self) -> None:
        sh_files = sorted(
            p
            for p in ROOT.rglob("*.sh")
            if not (SKIP_DIR_PARTS & set(p.relative_to(ROOT).parts))
        )
        self.assertGreaterEqual(len(sh_files), 3)
        for p in sh_files:
            res = subprocess.run(["bash", "-n", str(p)], capture_output=True, text=True, check=False)
            self.assertEqual(res.returncode, 0, f"bash -n failed for {p}: {res.stderr}")

    def test_public_files_have_no_private_leaks(self) -> None:
        for p in sorted(ROOT.rglob("*")):
            rel_parts = p.relative_to(ROOT).parts
            if (
                not p.is_file()
                or (SKIP_DIR_PARTS & set(rel_parts))
                or (len(rel_parts) > 1 and rel_parts[0].startswith("."))
                or p.suffix in {".svg", ".png", ".gif", ".bin", ".pyc"}
            ):
                continue
            rel = p.relative_to(ROOT).as_posix()
            if rel in INTERNAL_ONLY or rel == "tests/test_repo_hygiene.py":
                continue
            text = p.read_text(encoding="utf-8", errors="ignore")
            for rx in FORBIDDEN_PUBLIC:
                m = rx.search(text)
                if m is not None:
                    self.fail(f"Forbidden private pattern {m.group(0)!r} in public file {rel}")

    def test_formal_proofs_clean(self) -> None:
        proof_files = sorted(ROOT.glob("formal/*/proofs.lean"))
        if not proof_files:
            return  # Stripped in sanitized public snapshot
        for proofs_path in proof_files:
            proofs = proofs_path.read_text(encoding="utf-8")
            self.assertNotIn("sorry", proofs)
            self.assertNotIn("admit", proofs)
            self.assertNotIn("native_decide", proofs)
            comp = json.loads((proofs_path.parent / "composition.json").read_text(encoding="utf-8"))
            self.assertIn("nodes", comp)


if __name__ == "__main__":
    unittest.main()
