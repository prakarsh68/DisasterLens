"""Priority engine edge cases (pure functions, no torch)."""

from pathlib import Path

import pytest
import yaml

from disasterlens.pipeline.priority import (
    needs_review,
    priority_score,
    severity_factor,
    severity_score,
)

CFG = {
    "category_weight": {"affected_people": 1.0, "infrastructure_damage": 0.8,
                        "rescue_volunteering_donation": 0.5, "not_humanitarian": 0.1},
    "severity_value": {"little_or_no_damage": 0.0, "mild_damage": 0.5, "severe_damage": 1.0},
    "severity_floor": 0.2,
    "severity_categories": ["infrastructure_damage"],
    "review": {"min_p_informative": 0.6, "min_conf_2a": 0.5, "min_conf_2b": 0.5},
}
SEVERE = {"little_or_no_damage": 0.0, "mild_damage": 0.0, "severe_damage": 1.0}
NONE = {"little_or_no_damage": 1.0, "mild_damage": 0.0, "severe_damage": 0.0}


def one_hot(cat: str) -> dict[str, float]:
    return {c: float(c == cat) for c in CFG["category_weight"]}


def test_repo_priority_config_matches_schema():
    cfg = yaml.safe_load(Path("configs/priority.yaml").read_text())
    assert set(cfg) >= set(CFG)
    assert priority_score(one_hot("affected_people"), SEVERE, 1.0, cfg) == 100


def test_severity_score_and_factor():
    assert severity_score(SEVERE, CFG) == 1.0
    assert severity_score({"little_or_no_damage": 0.5, "mild_damage": 0.5, "severe_damage": 0}, CFG) == 0.25
    assert severity_factor("infrastructure_damage", 0.0, CFG) == pytest.approx(0.2)
    assert severity_factor("infrastructure_damage", 1.0, CFG) == pytest.approx(1.0)
    assert severity_factor("affected_people", 0.0, CFG) == 1.0  # severity only for infrastructure
    assert severity_factor("infrastructure_damage", None, CFG) == 1.0
    with pytest.raises(KeyError):
        severity_score({"catastrophic": 1.0}, CFG)


def test_priority_people_not_downranked_by_damage_model():
    # A people image that Model 2B calls "no damage" keeps full urgency.
    assert priority_score(one_hot("affected_people"), NONE, 0.95, CFG) == 95
    assert priority_score(one_hot("infrastructure_damage"), SEVERE, 1.0, CFG) == 80
    assert priority_score(one_hot("infrastructure_damage"), NONE, 1.0, CFG) == 16
    assert priority_score(one_hot("not_humanitarian"), None, 1.0, CFG) == 10


def test_priority_probability_weighted_rounding_and_clipping():
    mix = {"affected_people": 0.5, "infrastructure_damage": 0.5,
           "rescue_volunteering_donation": 0.0, "not_humanitarian": 0.0}
    # 100 * 1.0 * (0.5*1.0 + 0.5*0.8*(0.2+0.8*0.5)) = 74
    mild = {"little_or_no_damage": 0.0, "mild_damage": 1.0, "severe_damage": 0.0}
    assert priority_score(mix, mild, 1.0, CFG) == 74
    assert priority_score(one_hot("affected_people"), None, 0.0, CFG) == 0
    big = {**CFG, "category_weight": {**CFG["category_weight"], "affected_people": 3.0}}
    assert priority_score(one_hot("affected_people"), None, 1.0, big) == 100  # clipped
    assert priority_score(one_hot("rescue_volunteering_donation"), None, 0.555, CFG) == 28  # 27.75


def test_priority_input_validation():
    with pytest.raises(ValueError):
        priority_score(one_hot("affected_people"), None, 1.2, CFG)
    with pytest.raises(KeyError):
        priority_score({"aliens": 1.0}, None, 1.0, CFG)


def test_needs_review():
    assert not needs_review(0.9, "affected_people", 0.8, 0.2, CFG)  # 2B ignored outside infra
    assert needs_review(0.9, "infrastructure_damage", 0.8, 0.4, CFG)
    assert not needs_review(0.9, "infrastructure_damage", 0.8, 0.6, CFG)
    assert needs_review(0.55, "affected_people", 0.9, None, CFG)
    assert needs_review(0.9, "affected_people", 0.45, None, CFG)
    assert not needs_review(0.3, None, None, None, CFG)  # not informative
