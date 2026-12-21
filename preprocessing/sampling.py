"""Deterministic, writer-balanced sampling for IAM restoration data."""
from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np


def writer_balanced_sample(
    rows: list[dict[str, str]],
    limit: int,
    rng: np.random.Generator,
) -> list[dict[str, str]]:
    """Select rows in writer-balanced rounds.

    Each writer contributes at most one row per round. With a limit smaller
    than the number of writers, the result contains one randomly selected row
    from each of ``limit`` different writers. With larger limits, writers are
    revisited in later rounds until the limit or all rows are exhausted.

    ``limit <= 0`` means all rows, still interleaved by writer. Missing writer
    IDs are treated as distinct one-row groups rather than one shared writer.
    The input list and row dictionaries are never modified.
    """
    if not rows:
        return []

    groups: dict[str, list[dict[str, str]]] = defaultdict(list)
    for index, row in enumerate(rows):
        writer_id = str(row.get("writer_id", "")).strip()
        key = writer_id if writer_id else f"__unknown_writer_row_{index:09d}"
        groups[key].append(row)

    writer_keys = list(groups.keys())
    rng.shuffle(writer_keys)
    for key in writer_keys:
        rng.shuffle(groups[key])

    target_count = len(rows) if limit <= 0 else min(limit, len(rows))
    selected: list[dict[str, str]] = []
    offsets = {key: 0 for key in writer_keys}

    while len(selected) < target_count:
        active = [key for key in writer_keys if offsets[key] < len(groups[key])]
        if not active:
            break
        rng.shuffle(active)
        for key in active:
            if len(selected) >= target_count:
                break
            selected.append(groups[key][offsets[key]])
            offsets[key] += 1

    return selected


def writer_count_summary(rows: list[dict[str, str]]) -> dict[str, Any]:
    """Return compact writer coverage statistics for a selected row list."""
    counts: dict[str, int] = defaultdict(int)
    for index, row in enumerate(rows):
        writer_id = str(row.get("writer_id", "")).strip()
        key = writer_id if writer_id else f"<missing:{index}>"
        counts[key] += 1

    values = list(counts.values())
    return {
        "unique_writers": len(counts),
        "min_samples_per_writer": min(values) if values else 0,
        "max_samples_per_writer": max(values) if values else 0,
        "writer_sample_counts": dict(sorted(counts.items())),
    }
