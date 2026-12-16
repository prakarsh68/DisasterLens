"""Dashboard theme tests: row status, HTML snippets (colour always with a label), CSS, Grad-CAM blend.
Pure functions, no Streamlit server, no data."""

import re
from pathlib import Path

import pytest
from PIL import Image

from disasterlens.dashboard.theme import (
    bar,
    blend_overlay,
    count_bars,
    kpi_strip,
    pill,
    priority_block,
    prob_bars,
    row_key,
    row_status,
    slug,
    theme_css,
)
from disasterlens.utils.config import load_yaml
from tests.test_dashboard import RESULTS

ROOT = Path(__file__).resolve().parents[1]
THEME = load_yaml(ROOT / "configs" / "dashboard.yaml")["theme"]
BASE = {"primary": "#0F766E", "background": "#F7F5F0", "surface": "#FFFFFF", "text": "#1F2328"}
HEX = re.compile(r"^#[0-9A-Fa-f]{6}$")


def test_theme_config_complete():
    needed = {"severe_damage", "mild_damage", "little_or_no_damage", "needs_review", "filtered_out",
              "no_severity"}
    assert needed <= set(THEME["status"])
    for s in THEME["status"].values():
        assert all(HEX.match(s[k]) for k in ("color", "bg", "text")) and s["label"].strip()
    assert HEX.match(THEME["border"]) and HEX.match(THEME["muted"])


def test_streamlit_config_has_base_colours():
    text = (ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8")
    for key, value in [("primaryColor", BASE["primary"]), ("backgroundColor", BASE["background"]),
                       ("secondaryBackgroundColor", BASE["surface"]), ("textColor", BASE["text"])]:
        assert f'{key} = "{value}"' in text


def test_row_status_and_key():
    sev_cats = ["infrastructure_damage"]
    # a: affected_people (no damage rating), b: severe, c: little/none, d: not informative
    assert [row_status(r, sev_cats) for r in RESULTS] == [
        "no_severity", "severe_damage", "little_or_no_damage", "filtered_out"]
    assert slug("Little_or-No damage!") == "littleornodamage"
    assert row_key("severe_damage", "Review queue", 3) == "row-severedamage-reviewqueue-3"


def test_pill_always_has_label():
    for status, s in THEME["status"].items():
        html = pill(status, THEME["status"])
        assert s["label"] in html and s["bg"] in html and s["text"] in html
    assert "&lt;b&gt;" in pill("x", {"x": {"color": "#000000", "bg": "#ffffff", "text": "#000000",
                                            "label": "<b>"}})


def test_bars_are_labelled_and_clipped():
    assert "Category confidence" in bar(0.82, "Category confidence") and "82%" in bar(0.82, "x")
    assert "width:100.0%" in bar(1.7, "x") and "width:0.0%" in bar(-1, "x")
    html = prob_bars({"mild_damage": 0.2, "severe_damage": 0.7, "little_or_no_damage": 0.1})
    labels = re.findall(r"<span>([A-Za-z ]+)</span>", html)
    assert labels == ["Severe damage", "Mild damage", "Little or no damage"]
    assert html.count("dl-strong") == 1


def test_priority_and_kpi_strip():
    assert ">78<" in priority_block(78) and "priority" in priority_block(78)
    html = kpi_strip({"uploaded": 12, "informative": 9, "severe": 3, "needs_review": 2},
                     THEME["status"], BASE["primary"])
    for label in ("Uploaded", "Informative", "Severe damage", "Needs review"):
        assert label in html
    assert html.count("→") == 3 and THEME["status"]["severe_damage"]["color"] in html


def test_theme_css_one_block_with_row_borders():
    css = theme_css(BASE, THEME)
    assert css.startswith("<style>") and css.count("<style>") == 1 and css.endswith("</style>")
    for status, s in THEME["status"].items():
        assert f'st-key-row-{slug(status)}-"] {{ border-left: 4px solid {s["color"]}' in css
    assert BASE["primary"] in css and THEME["border"] in css


def test_blend_overlay():
    photo = Image.new("RGB", (400, 200), (0, 0, 0))
    overlay = Image.new("RGB", (200, 100), (200, 100, 50))
    assert blend_overlay(photo, overlay, 0).getpixel((5, 5)) == (0, 0, 0)
    assert blend_overlay(photo, overlay, 1).getpixel((5, 5)) == (200, 100, 50)
    half = blend_overlay(photo, overlay, 0.5)
    assert half.size == (200, 100) and half.getpixel((5, 5)) == pytest.approx((100, 50, 25), abs=1)
    assert blend_overlay(photo, overlay, 5).getpixel((5, 5)) == (200, 100, 50)


def test_count_bars_order_and_scale():
    html = count_bars({"mild_damage": 3, "severe_damage": 1, "little_or_no_damage": 1},
                      ["severe_damage", "mild_damage", "little_or_no_damage"])
    assert re.findall(r"<span>([A-Za-z ]+)</span>", html) == ["Severe damage", "Mild damage",
                                                             "Little or no damage"]
    assert "width:100.0%" in html and "<span>3</span>" in html
    by_count = count_bars({"a_b": 1, "c": 4})
    assert by_count.index("C") < by_count.index("A b") and count_bars({}) == ""
