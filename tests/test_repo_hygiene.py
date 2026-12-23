"""Repository hygiene and syntax integrity tests (stdlib-only)."""
from __future__ import annotations

import py_compile
import re
import shutil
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
    re.compile(r"\bdsv41-" + r"quant-lab\b", re.IGNORECASE),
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
            "manifests/latest.json",
            "manifests/certified-v1214-spark-rc2.9.json",
            "model/chat_template.jinja",
            "engine/Containerfile",
            "engine/build_engine.sh",
            "engine/env.direct-fp8-1214.example",
            "engine/env.looping-experimental.example",
            "scripts/spark-setup",
            "scripts/start_1214.sh",
            "scripts/stop_1214.sh",
            "scripts/config.env.example",
            "skills/deploy-2x-spark/SKILL.md",
            "docs/HF_MODEL_CARD.md",
            "docs/tuning-and-tradeoffs.md",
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
        rel_py = {p.relative_to(ROOT).as_posix() for p in py_files}
        for must_compile in (
            "spark_setup/manifest.py",
            "spark_setup/plan.py",
            "spark_setup/cli.py",
            "spark_setup/doctor.py",
            "spark_setup/runtime.py",
        ):
            self.assertIn(must_compile, rel_py)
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

    def test_readme_and_skill_shell_snippets_valid_under_bash_zsh_and_fish(self) -> None:
        # P1-10 / P1-11 + Blind-review interactive-zsh safety:
        # Every runnable ```sh snippet across all public docs must contain ZERO `#` comments
        # (default interactive zsh sets NO_INTERACTIVE_COMMENTS) and parse cleanly under
        # `bash -n`, `zsh -f -o NO_INTERACTIVE_COMMENTS -n`, and `fish -n`.
        checked_blocks = 0
        for rel in (
            "README.md",
            "docs/HF_MODEL_CARD.md",
            "skills/deploy-2x-spark/SKILL.md",
            "docs/tuning-and-tradeoffs.md",
        ):
            text = (ROOT / rel).read_text(encoding="utf-8")
            blocks = re.findall(r"```(sh|bash|zsh|fish)\n(.*?)```", text, flags=re.DOTALL)
            for idx, (lang, code) in enumerate(blocks, start=1):
                checked_blocks += 1
                if lang == "sh":
                    # Interactive zsh rejects `#` comments outside quotes (NO_INTERACTIVE_COMMENTS)
                    for lineno, line in enumerate(code.splitlines(), start=1):
                        stripped = line.lstrip()
                        self.assertFalse(
                            stripped.startswith("#") or re.search(r"\s+#\s", line),
                            f"{rel} sh block #{idx} line {lineno} has `#` comment incompatible with interactive zsh: {line!r}",
                        )
                    for sh_name, extra_args in (
                        ("bash", ["-n"]),
                        ("zsh", ["-f", "-o", "NO_INTERACTIVE_COMMENTS", "-n"]),
                        ("fish", ["-n"]),
                    ):
                        sh_bin = shutil.which(sh_name)
                        if not sh_bin:
                            continue
                        proc = subprocess.run([sh_bin, *extra_args], input=code, capture_output=True, text=True, check=False)
                        self.assertEqual(
                            proc.returncode,
                            0,
                            f"{rel} block #{idx} (sh) failed `{sh_name} {' '.join(extra_args)}`: {proc.stderr}\n{code}",
                        )
                else:
                    sh_bin = shutil.which(lang)
                    if sh_bin:
                        proc = subprocess.run([sh_bin, "-n"], input=code, capture_output=True, text=True, check=False)
                        self.assertEqual(
                            proc.returncode,
                            0,
                            f"{rel} block #{idx} ({lang}) failed `{lang} -n`: {proc.stderr}\n{code}",
                        )
        self.assertGreaterEqual(checked_blocks, 25)

    def test_public_docs_no_internal_slang_and_safe_headless_command_order(self) -> None:
        # Blind-review P0 regression: zero `spark-attic` lab slang in public docs/manifests,
        # and `systemctl set-default multi-user.target` must precede `systemctl isolate multi-user.target`.
        for rel in (
            "README.md",
            "docs/HF_MODEL_CARD.md",
            "skills/deploy-2x-spark/SKILL.md",
            "docs/tuning-and-tradeoffs.md",
            "manifests/certified-v1214-spark-rc2.9.json",
        ):
            text = (ROOT / rel).read_text(encoding="utf-8")
            self.assertNotIn("spark-attic", text.lower(), f"Internal slang 'spark-attic' found in {rel}")
            self.assertNotIn("spark_attic", text.lower(), f"Internal slang 'spark_attic' found in {rel}")
            self.assertNotIn(
                "isolate multi-user.target && sudo systemctl set-default",
                text,
                f"Unsafe headless command order (isolate before set-default) in {rel}",
            )


if __name__ == "__main__":
    unittest.main()
