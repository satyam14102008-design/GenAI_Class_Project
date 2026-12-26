"""Tests for dataset completeness, deduplication, split isolation, and format rules."""

from __future__ import annotations

from data.validate_dataset import validate_dataset


def test_dataset_validation_passes() -> None:
    summary = validate_dataset(check_token_lengths=False)
    assert summary["total"] == 500
    assert summary["splits"] == {"train": 400, "val": 50, "test": 50}
    assert len(summary["task_counts"]) == 7
    assert set(summary["difficulty_counts"].keys()) == {"beginner", "intermediate", "advanced"}
    assert all(count > 0 for count in summary["task_counts"].values())
