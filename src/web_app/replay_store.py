"""Read-only loader for curated sanitized M3 demo trace bundles."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

_SCENARIO_ID_PATTERN = re.compile(r"^[a-zA-Z0-9_-]+$")


class ReplayNotFoundError(KeyError):
    """Raised when a requested replay scenario ID does not exist."""


class ReplayStore:
    """In-memory read-only store serving sanitized M3 trace replay JSON bundles."""

    def __init__(self, traces_dir: Path) -> None:
        self.traces_dir = traces_dir.resolve()
        manifest_path = self.traces_dir / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Replay manifest not found: {manifest_path}")

        self._manifest: dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8"))
        self._scenarios: dict[str, dict[str, Any]] = {}
        for entry in self._manifest.get("scenarios") or []:
            scenario_id = str(entry.get("scenario_id") or "")
            filename = str(entry.get("file") or "")
            if not _SCENARIO_ID_PATTERN.match(scenario_id):
                raise ValueError(f"Invalid scenario_id in manifest: {scenario_id!r}")
            target = (self.traces_dir / filename).resolve()
            if target.parent != self.traces_dir or not target.is_file():
                raise FileNotFoundError(f"Replay scenario file missing or unsafe: {target}")
            self._scenarios[scenario_id] = json.loads(target.read_text(encoding="utf-8"))

    @property
    def scenario_count(self) -> int:
        return len(self._scenarios)

    def get_manifest_payload(self) -> dict[str, Any]:
        """Return the verified M3 headline KPIs, evaluation scope, and scenario list."""
        return self._manifest

    def get_scenario_payload(self, scenario_id: str) -> dict[str, Any]:
        """Return a paired H0 vs H2 trace payload by validated scenario ID."""
        if not _SCENARIO_ID_PATTERN.match(scenario_id) or scenario_id not in self._scenarios:
            raise ReplayNotFoundError(f"Unknown replay scenario: {scenario_id!r}")
        return self._scenarios[scenario_id]
