"""Dashboard theme tests: row status, HTML snippets (colour always with a label), CSS, Grad-CAM blend.
Pure functions, no Streamlit server, no data."""

import re
from pathlib import Path

import pytest
from PIL import Image

from disasterlens.dashboard.theme import (
    band_header,
    bar,
    blend_overlay,
    brand,
    card_html,
    count_bars,
    features_html,
    hero,
    kpi_strip,
    landing_hero,
    particles_html,
    pill,
    priority_block,
    prob_bars,
    resolve_theme,
    rgba,
    row_key,
    row_status,
    scan_panel,
    section_title,
    slug,
    steps_html,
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
    assert row_key("severe_damage", "Review queue", 3) == "row-severedamage-d3-reviewqueue-3"
    assert row_key("mild_damage", "board", 40, critical=True, steps=16) == "row-milddamage-crit-d15-board-40"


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
    assert "critical" in priority_block(91, critical=True)
    html = kpi_strip({"uploaded": 12, "informative": 9, "severe": 3, "needs_review": 2},
                     THEME["status"], BASE["primary"])
    for label in ("Uploaded", "Informative", "Severe damage", "Needs review"):
        assert label in html
    assert html.count("→") == 3 and THEME["status"]["severe_damage"]["color"] in html
    assert "--target:12" in html and 'aria-label="3"' in html and html.count("dl-alert") == 1
    quiet = kpi_strip({"uploaded": 2, "informative": 1, "severe": 0, "needs_review": 0},
                      THEME["status"], BASE["primary"])
    assert "dl-alert" not in quiet


def test_theme_css_one_block_with_row_borders():
    css = theme_css(BASE, THEME)
    assert css.startswith("<style>") and css.count("<style>") == 1 and css.endswith("</style>")
    for status, s in THEME["status"].items():
        assert f'st-key-row-{slug(status)}-"] {{ border-top: 4px solid {s["color"]}' in css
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


def test_hero_scan_panel_and_rgba():
    h = hero("DisasterLens", "Field <report>")
    assert "DisasterLens" in h and "&lt;report&gt;" in h
    sp = scan_panel(12, ["Model 1", "Model 2A"])
    assert "Analysing 12 image(s)" in sp and "1 · Model 1" in sp and "2 · Model 2A" in sp
    assert rgba("#DC2626", 0.2) == "rgba(220,38,38,0.2)"


def test_theme_css_motion():
    css = theme_css(BASE, THEME)
    steps = int(THEME["motion"]["stagger_steps"])
    assert f'[class*="-d{steps - 1}-"]' in css and f'[class*="-d{steps}-"]' not in css
    assert '[class*="-crit-"]' in css and "@property --dl-n" in css
    assert "prefers-reduced-motion: reduce" in css and css.index("@import") < css.index("@property")


def test_resolve_theme_dark_merges_and_keeps_labels():
    lb, lt = resolve_theme(BASE, THEME, dark=False)
    assert lb == BASE and lt["status"]["severe_damage"]["bg"] == THEME["status"]["severe_damage"]["bg"]
    db, dt = resolve_theme(BASE, THEME, dark=True)
    assert db["background"] == THEME["dark"]["base"]["background"] != BASE["background"]
    sev = dt["status"]["severe_damage"]
    assert sev["bg"] == THEME["dark"]["status"]["severe_damage"]["bg"]
    assert sev["label"] == THEME["status"]["severe_damage"]["label"]  # inherited from light
    assert set(dt["status"]) == set(THEME["status"]) and dt["hero"] == THEME["dark"]["hero"]
    for s in dt["status"].values():
        assert all(HEX.match(s[k]) for k in ("color", "bg", "text"))
    assert THEME["status"]["severe_damage"]["bg"] != sev["bg"]  # light theme left unchanged


def test_particles_deterministic_and_decorative():
    cfg = THEME["particles"]
    a, b = particles_html(cfg), particles_html(cfg)
    assert a == b and a.count("<span") == cfg["count"] and 'aria-hidden="true"' in a
    assert particles_html({**cfg, "seed": cfg["seed"] + 1}) != a


def test_theme_css_dark_adds_widget_overrides():
    db, dt = resolve_theme(BASE, THEME, dark=True)
    dark_css, light_css = theme_css(db, dt, dark=True), theme_css(BASE, THEME)
    assert "stDataFrame" in dark_css and "stDataFrame" not in light_css
    assert db["background"] in dark_css and "st-key-dl-toolbar" in light_css and ".dl-particles" in light_css
    assert dark_css.count("<style>") == 1


LANDING = load_yaml(ROOT / "configs" / "dashboard.yaml")["landing"]


def test_landing_sections_render_and_escape():
    h = landing_hero("Find <them>", LANDING["lead"])
    assert "Find &lt;them&gt;" in h and "dl-radar" in h and h.count("<span style=") == 3
    st_html = steps_html(LANDING["steps"])
    assert st_html.count('class="dl-step"') == len(LANDING["steps"]) == 4 and "dl-track-fill" in st_html
    assert "--n:4" in st_html and "Step 01" in st_html and "Step 04" in st_html
    feats = features_html(LANDING["features"])
    assert feats.count('class="dl-feature"') == len(LANDING["features"]) and 'class="dl-bento"' in feats
    assert feats.count('aria-hidden="true"') == len(LANDING["features"])  # watermark icons hidden
    assert "Measured" in section_title("Measured", "t") and "DisasterLens" in brand("DisasterLens")


def test_landing_css_in_both_themes():
    for dark in (False, True):
        b, t = resolve_theme(BASE, THEME, dark)
        css = theme_css(b, t, dark)
        assert ".dl-landing-hero" in css and "st-key-dl-drop" in css and "@keyframes dl-radar" in css
        assert b["primary"] in css and css.count("<style>") == 1


def test_card_and_band_header():
    pills = pill("severe_damage", THEME["status"])
    c = card_html("data:image/jpeg;base64,AA", 88, True, pills, "🏚️", "Infra <damage>", bar(.5, "x"), "a&b.jpg")
    assert 'src="data:image/jpeg;base64,AA"' in c and "<b>88</b>" in c and "dl-card-crit" in c
    assert ">critical<" in c and THEME["status"]["severe_damage"]["label"] in c
    assert "Infra &lt;damage&gt;" in c and 'alt="a&amp;b.jpg"' in c and "dl-bar-fill" in c
    calm = card_html("x", 12, False, "", "", "t", "", "n")
    assert "dl-card-crit" not in calm and ">priority<" in calm
    h = band_header("Critical", 70, 100, 1, "#DC2626")
    assert "Critical" in h and "priority 70–100" in h and "1 image<" in h and "--band:#DC2626" in h
    assert "3 images" in band_header("High", 40, 69, 3, "#D97706")


def test_card_css_in_both_themes():
    for dark in (False, True):
        b, t = resolve_theme(BASE, THEME, dark)
        css = theme_css(b, t, dark)
        for k in (".dl-card-media", ".dl-card-prio", ".dl-band", ".dl-timeline", ".dl-bento",
                  "@keyframes dl-track", "@keyframes dl-node"):
            assert k in css
