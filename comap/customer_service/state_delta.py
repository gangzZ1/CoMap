from __future__ import annotations

from typing import Any


def compute_business_delta(
    before: dict[str, Any],
    after: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    delta: dict[str, dict[str, Any]] = {}
    all_keys = set(before.keys()) | set(after.keys())
    for key in sorted(all_keys):
        val_before = before.get(key)
        val_after = after.get(key)
        if val_before != val_after:
            delta[key] = {"before": val_before, "after": val_after}
    return delta
