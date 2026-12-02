"""Offline unit and contract tests for deterministic task splits and firewall."""

from __future__ import annotations

from pathlib import Path

import pytest

from eval_harness.splits import (
    HeldOutFirewallError,
    TaskMetadata,
    build_deterministic_splits,
    load_task_splits,
    save_task_splits,
    select_task_ids,
)


def _make_synthetic_metadata(count: int = 97) -> list[TaskMetadata]:
    items: list[TaskMetadata] = []
    for idx in range(count):
        basis = ("ACTION",) if idx % 10 == 0 else ("DB",)
        action_count = 2 if idx % 3 == 0 else (6 if idx % 3 == 1 else 12)
        items.append(
            TaskMetadata(
                task_id=f"task_{idx + 1:03d}",
                reward_basis=basis,
                action_count=action_count,
                required_doc_count=(idx % 5) + 1,
                has_user_tools=(idx % 7 == 0),
            )
        )
    return items


def test_deterministic_split_sizes_disjointness_and_reproducibility() -> None:
    meta = _make_synthetic_metadata(97)
    m1 = build_deterministic_splits(meta, seed=42)
    m2 = build_deterministic_splits(meta, seed=42)

    assert m1 == m2
    assert len(m1.splits["dev"]) == 20
    assert len(m1.splits["held_out"]) == 30
    assert len(m1.splits["smoke"]) == 5

    dev_set = set(m1.splits["dev"])
    held_out_set = set(m1.splits["held_out"])
    smoke_set = set(m1.splits["smoke"])

    assert len(dev_set) == 20
    assert len(held_out_set) == 30
    assert len(smoke_set) == 5
    assert dev_set.isdisjoint(held_out_set)
    assert smoke_set.issubset(dev_set)


def test_held_out_firewall_blocks_execution_and_unknown_splits() -> None:
    manifest = build_deterministic_splits(_make_synthetic_metadata(60), seed=42)

    with pytest.raises(HeldOutFirewallError):
        select_task_ids(manifest, "held_out")

    with pytest.raises(ValueError):
        select_task_ids(manifest, "nonexistent")

    assert len(select_task_ids(manifest, "dev")) == 20
    assert len(select_task_ids(manifest, "smoke")) == 5

    unlocked = select_task_ids(manifest, "held_out", allow_held_out=True)
    assert len(unlocked) == 30
    assert set(unlocked).isdisjoint(set(select_task_ids(manifest, "dev")))


def test_split_manifest_roundtrip_and_committed_splits_file(tmp_path: Path) -> None:
    manifest = build_deterministic_splits(_make_synthetic_metadata(60), seed=42)
    out_file = tmp_path / "task_splits.json"
    save_task_splits(manifest, out_file)
    loaded = load_task_splits(out_file)
    assert loaded == manifest

    committed_path = Path("configs/task_splits.json")
    assert committed_path.is_file()
    committed = load_task_splits(committed_path)
    assert committed.total_tasks_in_domain == 97
    assert committed.seed == 42
    assert len(committed.splits["dev"]) == 20
    assert len(committed.splits["held_out"]) == 30
    assert len(committed.splits["smoke"]) == 5
    assert set(committed.splits["dev"]).isdisjoint(set(committed.splits["held_out"]))
    assert set(committed.splits["smoke"]).issubset(set(committed.splits["dev"]))
