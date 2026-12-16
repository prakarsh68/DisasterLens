"""Priority engine: pure functions (no torch) turning model probabilities into a 0-100 triage score.

Formula and weights: configs/priority.yaml (see docs/PROJECT_SPEC.md M4).
"""

from __future__ import annotations

from collections.abc import Mapping


def _check_prob(name: str, p: float) -> float:
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"{name} must be in [0, 1], got {p}")
    return float(p)


def severity_score(severity_probs: Mapping[str, float], cfg: Mapping) -> float:
    """Expected severity in [0, 1]: sum_k P(k) * severity_value[k]. Unknown labels raise KeyError."""
    values = cfg["severity_value"]
    unknown = set(severity_probs) - set(values)
    if unknown:
        raise KeyError(f"unknown severity labels {sorted(unknown)}; known: {sorted(values)}")
    score = sum(_check_prob(k, p) * float(values[k]) for k, p in severity_probs.items())
    return min(max(score, 0.0), 1.0)


def severity_factor(category: str, sev_score: float | None, cfg: Mapping) -> float:
    """Multiplier for one category: floor + (1 - floor) * severity in severity categories, else 1.

    With no severity available (Model 2B not run) the factor is 1, so priority is never lowered
    for lack of a severity estimate.
    """
    if category not in cfg.get("severity_categories", []) or sev_score is None:
        return 1.0
    floor = float(cfg.get("severity_floor", 0.0))
    return floor + (1.0 - floor) * sev_score


def priority_score(category_probs: Mapping[str, float], severity_probs: Mapping[str, float] | None,
                   p_informative: float, cfg: Mapping) -> int:
    """round(100 * p_informative * sum_c P(c) * category_weight[c] * severity_factor(c)), 0..100."""
    weights = cfg["category_weight"]
    unknown = set(category_probs) - set(weights)
    if unknown:
        raise KeyError(f"unknown categories {sorted(unknown)}; known: {sorted(weights)}")
    p_inf = _check_prob("p_informative", p_informative)
    sev = severity_score(severity_probs, cfg) if severity_probs is not None else None
    urgency = sum(_check_prob(c, p) * float(weights[c]) * severity_factor(c, sev, cfg)
                  for c, p in category_probs.items())
    return int(min(max(round(100.0 * p_inf * urgency), 0), 100))


def needs_review(p_informative: float, category: str | None, conf_2a: float | None,
                 conf_2b: float | None, cfg: Mapping) -> bool:
    """True when the result is uncertain enough that a human should check it.

    Checks p_informative, the Model 2A confidence, and the Model 2B confidence only when the top
    category is one where severity applies. Images routed to not-informative pass `category=None`.
    """
    rv = cfg.get("review", {})
    if category is None:  # not informative: nothing downstream to review
        return False
    if p_informative < float(rv.get("min_p_informative", 0.0)):
        return True
    if conf_2a is not None and conf_2a < float(rv.get("min_conf_2a", 0.0)):
        return True
    return (category in cfg.get("severity_categories", []) and conf_2b is not None
            and conf_2b < float(rv.get("min_conf_2b", 0.0)))
