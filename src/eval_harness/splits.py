"""Deterministic task split builder, loader, and Dev/Held-Out firewall."""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

PROTECTED_SPLIT = "held_out"
EXECUTABLE_SPLITS = frozenset({"dev", "smoke"})


class HeldOutFirewallError(PermissionError):
    """Raised when code attempts to access or execute the frozen held-out split."""


@dataclass(frozen=True)
class TaskMetadata:
    """Minimal structured metadata used for deterministic stratified splitting."""

    task_id: str
    reward_basis: tuple[str, ...]
    action_count: int
    required_doc_count: int
    has_user_tools: bool

    @property
    def complexity_tier(self) -> str:
        if self.action_count <= 3:
            return "simple"
        if self.action_count <= 8:
            return "medium"
        return "complex"

    @property
    def stratum(self) -> str:
        basis = "+".join(sorted(self.reward_basis)) if self.reward_basis else "NONE"
        return f"{basis}:{self.complexity_tier}"


@dataclass(frozen=True)
class TaskSplitManifest:
    """Persisted deterministic split manifest for banking_knowledge."""

    schema_version: str
    domain: str
    tau2_version: str
    tau2_commit: str
    seed: int
    stratification_criteria: str
    total_tasks_in_domain: int
    splits: dict[str, list[str]]
    stratification_counts: dict[str, dict[str, int]]


def _stratified_sample(
    items: Sequence[TaskMetadata],
    target_size: int,
    rng: random.Random,
) -> list[TaskMetadata]:
    """Sample target_size items proportionally across strata using a seeded RNG."""
    if target_size < 0 or target_size > len(items):
        raise ValueError(f"target_size={target_size} out of range for {len(items)} items.")
    if target_size == 0:
        return []

    by_stratum: dict[str, list[TaskMetadata]] = defaultdict(list)
    for item in sorted(items, key=lambda m: m.task_id):
        by_stratum[item.stratum].append(item)

    for bucket in by_stratum.values():
        rng.shuffle(bucket)

    total = len(items)
    quotas: dict[str, int] = {}
    remainders: list[tuple[float, str]] = []
    for stratum in sorted(by_stratum):
        exact = (len(by_stratum[stratum]) * target_size) / total
        base = math.floor(exact)
        quotas[stratum] = base
        remainders.append((exact - base, stratum))

    remaining = target_size - sum(quotas.values())
    remainders.sort(key=lambda pair: (-pair[0], pair[1]))
    for _, stratum in remainders:
        if remaining <= 0:
            break
        if quotas[stratum] < len(by_stratum[stratum]):
            quotas[stratum] += 1
            remaining -= 1

    chosen: list[TaskMetadata] = []
    for stratum in sorted(by_stratum):
        chosen.extend(by_stratum[stratum][: quotas[stratum]])

    return sorted(chosen, key=lambda m: m.task_id)


def build_deterministic_splits(
    tasks_metadata: Sequence[TaskMetadata],
    *,
    seed: int = 42,
    dev_size: int = 20,
    held_out_size: int = 30,
    smoke_size: int = 5,
    domain: str = "banking_knowledge",
    tau2_version: str = "v1.0.1",
    tau2_commit: str = "fc0055dc4e0a316c3f83133267fbd6faaa770992",
) -> TaskSplitManifest:
    """Create disjoint held_out and dev splits plus a smoke subset drawn from dev."""
    unique_items = sorted(tasks_metadata, key=lambda m: m.task_id)
    seen_ids = {m.task_id for m in unique_items}
    if len(seen_ids) != len(unique_items):
        raise ValueError("Duplicate task_id values found in tasks_metadata.")
    if dev_size + held_out_size > len(unique_items):
        raise ValueError(
            f"Cannot allocate dev={dev_size} + held_out={held_out_size} "
            f"from {len(unique_items)} tasks."
        )
    if smoke_size > dev_size:
        raise ValueError(f"smoke_size={smoke_size} cannot exceed dev_size={dev_size}.")

    rng = random.Random(seed)

    held_out_items = _stratified_sample(unique_items, held_out_size, rng)
    held_out_ids = {m.task_id for m in held_out_items}

    remaining_for_dev = [m for m in unique_items if m.task_id not in held_out_ids]
    dev_items = _stratified_sample(remaining_for_dev, dev_size, rng)
    smoke_items = _stratified_sample(dev_items, smoke_size, rng)

    splits = {
        "dev": [m.task_id for m in dev_items],
        "held_out": [m.task_id for m in held_out_items],
        "smoke": [m.task_id for m in smoke_items],
    }
    stratification_counts = {
        "all": dict(sorted(Counter(m.stratum for m in unique_items).items())),
        "dev": dict(sorted(Counter(m.stratum for m in dev_items).items())),
        "held_out": dict(sorted(Counter(m.stratum for m in held_out_items).items())),
        "smoke": dict(sorted(Counter(m.stratum for m in smoke_items).items())),
    }

    return TaskSplitManifest(
        schema_version="1.0",
        domain=domain,
        tau2_version=tau2_version,
        tau2_commit=tau2_commit,
        seed=seed,
        stratification_criteria=(
            "Stratified proportionally by (sorted reward_basis, action_count complexity tier: "
            "simple <=3, medium 4..8, complex >=9) after sorting canonically by task_id."
        ),
        total_tasks_in_domain=len(unique_items),
        splits=splits,
        stratification_counts=stratification_counts,
    )


def extract_tasks_metadata_from_dir(tasks_dir: Path) -> list[TaskMetadata]:
    """Read only structured split metadata from tau2-bench task_*.json files."""
    if not tasks_dir.is_dir():
        raise FileNotFoundError(f"Tasks directory does not exist: {tasks_dir}")

    metadata: list[TaskMetadata] = []
    for task_file in sorted(tasks_dir.glob("task_*.json")):
        raw: dict[str, Any] = json.loads(task_file.read_text(encoding="utf-8"))
        eval_criteria = raw.get("evaluation_criteria") or {}
        reward_basis = tuple(str(x) for x in (eval_criteria.get("reward_basis") or []))
        actions = eval_criteria.get("actions") or []
        required_docs = raw.get("required_documents") or []
        user_tools = raw.get("user_tools") or []
        metadata.append(
            TaskMetadata(
                task_id=str(raw["id"]),
                reward_basis=reward_basis,
                action_count=len(actions),
                required_doc_count=len(required_docs),
                has_user_tools=bool(user_tools),
            )
        )
    return metadata


def save_task_splits(manifest: TaskSplitManifest, path: Path) -> None:
    """Persist TaskSplitManifest as formatted JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(manifest), indent=2) + "\n", encoding="utf-8")


def load_task_splits(path: Path) -> TaskSplitManifest:
    """Load TaskSplitManifest from JSON."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    return TaskSplitManifest(
        schema_version=str(raw["schema_version"]),
        domain=str(raw["domain"]),
        tau2_version=str(raw["tau2_version"]),
        tau2_commit=str(raw["tau2_commit"]),
        seed=int(raw["seed"]),
        stratification_criteria=str(raw["stratification_criteria"]),
        total_tasks_in_domain=int(raw["total_tasks_in_domain"]),
        splits={str(k): [str(v) for v in vals] for k, vals in raw["splits"].items()},
        stratification_counts={
            str(k): {str(sk): int(sv) for sk, sv in counts.items()}
            for k, counts in raw["stratification_counts"].items()
        },
    )


def select_task_ids(
    manifest: TaskSplitManifest,
    split_name: str,
    *,
    allow_held_out: bool = False,
) -> list[str]:
    """Return task IDs for an executable split, enforcing the held-out firewall."""
    if split_name == PROTECTED_SPLIT:
        if not allow_held_out:
            raise HeldOutFirewallError(
                "Access to 'held_out' split is forbidden by the Dev/Held-Out firewall."
            )
    elif split_name not in EXECUTABLE_SPLITS:
        raise ValueError(
            f"Unknown or non-executable split {split_name!r}. Allowed: {sorted(EXECUTABLE_SPLITS)}"
        )
    if split_name not in manifest.splits:
        raise KeyError(f"Split {split_name!r} not present in manifest.")
    return list(manifest.splits[split_name])


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate deterministic banking_knowledge splits.")
    parser.add_argument(
        "--tasks-dir",
        type=Path,
        default=Path("vendor/tau2-bench/data/tau2/domains/banking_knowledge/tasks"),
    )
    parser.add_argument("--output", type=Path, default=Path("configs/task_splits.json"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    metadata = extract_tasks_metadata_from_dir(args.tasks_dir)
    manifest = build_deterministic_splits(metadata, seed=args.seed)
    save_task_splits(manifest, args.output)
    print(
        f"Wrote {args.output} (total={manifest.total_tasks_in_domain}, "
        f"dev={len(manifest.splits['dev'])}, held_out={len(manifest.splits['held_out'])}, "
        f"smoke={len(manifest.splits['smoke'])})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
