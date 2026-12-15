"""Backbone selection rule from a task config's `selection` block (dev metrics only)."""

from __future__ import annotations

import warnings


def key_class(selection: dict) -> str | None:
    """The class whose recall matters for this task (constraint or tie-break), if any."""
    for block in ("constraint", "tie_break"):
        cls = (selection.get(block) or {}).get("recall_class")
        if cls:
            return cls
    return None


def select_backbone(rows: list[dict], selection: dict) -> dict:
    """Pick the best row by `selection.metric` (dev), honouring constraint and tie-break.

    - constraint: keep rows with `dev_recall_<class> >= min_value`; if none qualify, warn and
      fall back to all rows (the M4 threshold tuning restores the recall target).
    - tie_break: among rows equal on the metric at 3 decimals, prefer higher dev recall.
    """
    if not rows:
        raise ValueError("select_backbone: no rows")
    metric = selection.get("metric", "dev_macro_f1")
    cls = key_class(selection)
    rec = f"dev_recall_{cls}" if cls else None
    cands = rows
    cons = selection.get("constraint")
    if cons:
        cands = [r for r in rows if r.get(rec, 0.0) >= float(cons["min_value"])]
        if not cands:
            warnings.warn(f"no backbone meets {rec} >= {cons['min_value']}; selecting on "
                          f"{metric} only", stacklevel=2)
            cands = rows
    return max(cands, key=lambda r: (round(float(r[metric]), 3), r.get(rec, 0.0) if rec else 0.0))
