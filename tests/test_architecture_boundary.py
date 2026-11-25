"""Architecture boundary tests enforcing agent_core independence."""

from __future__ import annotations

import ast
from pathlib import Path

FORBIDDEN_IMPORT_ROOTS = frozenset({"tau2", "eval_harness"})


def test_agent_core_has_no_tau2_or_eval_harness_imports() -> None:
    agent_core_dir = Path("src/agent_core")
    py_files = sorted(agent_core_dir.rglob("*.py"))
    assert py_files, "Expected Python modules under src/agent_core/"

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

    assert violations == [], f"Architecture boundary violated: {violations}"
