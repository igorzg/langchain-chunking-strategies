#!/usr/bin/env python3
"""Validate repository documentation against the code and generated artifacts.

Checks:
- internal Markdown links and images resolve;
- ``make <target>`` references exist in the Makefile;
- documented environment variables exist in ``.env.example`` or source reads,
  and every variable in ``.env.example`` is documented in ``docs/DEPLOYMENT.md``;
- ``docs/DATASET_STATS.md`` matches the dataset files;
- documented console scripts exist in package ``pyproject.toml`` files.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKIP_DIRS = {".venv", ".git", ".pytest_cache", ".ruff_cache", ".test-output", "runs", "__pycache__"}
LINK = re.compile(r"(?<!!)\[[^\]]*\]\(([^)]+)\)")
IMAGE = re.compile(r"!\[[^\]]*\]\(([^)]+)\)")
MAKE_REF = re.compile(r"`make ([a-zA-Z0-9_-]+)")
MAKE_TARGET = re.compile(r"^([a-zA-Z0-9_-]+)\s*:(?!=)", re.M)
ENV_ASSIGN = re.compile(r"^#?\s*([A-Z][A-Z0-9_]+)\s*=", re.M)
ENV_CODE = re.compile(r"(?:environ\.get|getenv)\(\s*[\"']([A-Z][A-Z0-9_]+)[\"']")
ENV_CODE_ENVS = re.compile(r"[\"']([A-Z][A-Z0-9_]+)[\"']")


def markdown_files() -> list[Path]:
    return sorted(
        path
        for path in ROOT.rglob("*.md")
        if not any(part in SKIP_DIRS for part in path.relative_to(ROOT).parts)
    )


def _anchors(path: Path) -> set[str]:
    anchors: set[str] = set()
    in_fence = False
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip().startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence or not line.startswith("#"):
            continue
        title = line.lstrip("#").strip().lower()
        title = re.sub(r"[^\w\s-]", "", title)
        anchors.add(re.sub(r"\s+", "-", title).strip("-"))
    return anchors


def check_links(files: list[Path]) -> list[str]:
    problems: list[str] = []
    for path in files:
        text = path.read_text(encoding="utf-8")
        rel = path.relative_to(ROOT)
        in_fence = False
        for lineno, line in enumerate(text.splitlines(), 1):
            if line.strip().startswith("```"):
                in_fence = not in_fence
                continue
            if in_fence:
                continue
            for match in list(LINK.finditer(line)) + list(IMAGE.finditer(line)):
                target = match.group(1).split()[0] if match.group(1).split() else ""
                target = target.strip("<>")
                if not target or target.startswith(("http://", "https://", "mailto:", "data:")):
                    continue
                clean, _, fragment = target.partition("#")
                resolved = (path.parent / clean).resolve() if clean else path.resolve()
                if clean and not resolved.exists():
                    problems.append(f"{rel}:{lineno}: broken link/image -> {target}")
                    continue
                if fragment and resolved.is_file() and resolved.suffix == ".md":
                    if fragment not in _anchors(resolved):
                        problems.append(f"{rel}:{lineno}: broken anchor -> {target}")
    return problems


def check_make_targets(files: list[Path]) -> list[str]:
    makefile = (ROOT / "Makefile").read_text(encoding="utf-8")
    targets = set(MAKE_TARGET.findall(makefile))
    problems: list[str] = []
    for path in files:
        text = path.read_text(encoding="utf-8")
        rel = path.relative_to(ROOT)
        for lineno, line in enumerate(text.splitlines(), 1):
            for target in MAKE_REF.findall(line):
                if target.startswith("-"):
                    continue
                if target not in targets:
                    problems.append(f"{rel}:{lineno}: unknown make target -> make {target}")
    return problems


def env_example_vars() -> set[str]:
    return set(ENV_ASSIGN.findall((ROOT / ".env.example").read_text(encoding="utf-8")))


def source_env_vars() -> set[str]:
    names: set[str] = set()
    for path in (ROOT / "packages").rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        names.update(ENV_CODE.findall(text))
        for line in text.splitlines():
            if "_envs" in line or "environ" in line or "getenv" in line:
                names.update(ENV_CODE_ENVS.findall(line))
    return names


def check_env_vars() -> list[str]:
    example = env_example_vars()
    source = source_env_vars()
    known = example | source
    problems: list[str] = []
    deployment = (ROOT / "docs/DEPLOYMENT.md").read_text(encoding="utf-8")
    for name in sorted(known):
        if name not in deployment:
            problems.append(f"docs/DEPLOYMENT.md: env var not documented -> {name}")
    env_pattern = re.compile(r"`([A-Z][A-Z0-9_]{3,})`")
    for path in markdown_files():
        rel = path.relative_to(ROOT)
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            for name in env_pattern.findall(line):
                if name in {"HTTP", "JSON", "UTF", "SHA", "DNS", "BEST", "INFO", "DEBUG"}:
                    continue
                if name not in known:
                    # Only flag names that look like configuration variables.
                    if any(token in name for token in ("_", "PROVIDER", "MODEL", "URL", "CHUNKING", "BENCHMARK", "EMBED", "QDRANT", "OLLAMA", "OPENAI", "ANTHROPIC", "GEMINI", "QWEN", "DEEPSEEK", "VLLM", "LMSTUDIO", "DASHSCOPE")):
                        problems.append(f"{rel}:{lineno}: unknown env var -> {name}")
    return problems


def console_scripts() -> set[str]:
    names: set[str] = set()
    for path in ROOT.glob("packages/*/pyproject.toml"):
        names.update(re.findall(r"^([a-z0-9-]+)\s*=\s*\"", path.read_text(encoding="utf-8"), re.M))
    return names


def check_console_scripts(files: list[Path]) -> list[str]:
    scripts = console_scripts()
    problems: list[str] = []
    ref = re.compile(
        r"`((?:chunking-(?:benchmark|compare|rag-eval|report|ablation|validate|throughput|datasets|sweep)|strategy-[0-9][a-z0-9-]*))"
    )
    for path in files:
        rel = path.relative_to(ROOT)
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            for name in ref.findall(line):
                if name not in scripts:
                    problems.append(f"{rel}:{lineno}: unknown console script -> {name}")
    return problems


def check_dataset_stats() -> list[str]:
    import subprocess

    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts/dataset_stats.py"), "--check", "docs/DATASET_STATS.md"],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        return [(result.stdout + result.stderr).strip() or "datasets stats stale"]
    return []


def main() -> int:
    files = markdown_files()
    problems: list[str] = []
    problems += check_links(files)
    problems += check_make_targets(files)
    problems += check_env_vars()
    problems += check_console_scripts(files)
    problems += check_dataset_stats()
    if problems:
        print(f"Documentation checks failed ({len(problems)} problem(s)):")
        for problem in problems:
            print(f"  - {problem}")
        return 1
    print(f"Documentation checks passed ({len(files)} Markdown files).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
