"""Architecture boundary tests enforcing agent_core and web_app independence."""

from __future__ import annotations

import ast
from pathlib import Path

FORBIDDEN_IMPORT_ROOTS = frozenset({"tau2", "eval_harness"})


def _find_forbidden_imports(target_dir: Path) -> list[str]:
    py_files = sorted(target_dir.rglob("*.py"))
    assert py_files, f"Expected Python modules under {target_dir}/"

    violations: list[str] = []
    for py_file in py_files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".", 1)[0]
                    if root in FORBIDDEN_IMPORT_ROOTS:
                        violations.append(f"{py_file}:{node.lineno}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                root = node.module.split(".", 1)[0]
                if root in FORBIDDEN_IMPORT_ROOTS:
                    violations.append(f"{py_file}:{node.lineno}: from {node.module} import ...")
    return violations


def test_agent_core_has_no_tau2_or_eval_harness_imports() -> None:
    violations = _find_forbidden_imports(Path("src/agent_core"))
    assert violations == [], f"Architecture boundary violated in agent_core: {violations}"


def test_web_app_has_no_tau2_or_eval_harness_imports() -> None:
    violations = _find_forbidden_imports(Path("src/web_app"))
    assert violations == [], f"Architecture boundary violated in web_app: {violations}"
