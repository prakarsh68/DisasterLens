"""Light "field report" theme for the dashboard: row status, HTML snippets and the single CSS block.

Pure functions (no Streamlit), so they are unit-tested. Base colours come from
.streamlit/config.toml (read with st.get_option in the app); everything else from the
`theme:` block of configs/dashboard.yaml. Every colour is rendered next to a text label.
"""

from __future__ import annotations

import html
import re
from collections.abc import Iterable, Mapping

from PIL import Image

from disasterlens.dashboard.views import is_informative, pretty, severity_label

ROW_PREFIX = "row-"  # container key prefix; Streamlit renders it as CSS class st-key-<key>


def slug(text: str) -> str:
    """Lower-case alphanumerics only (safe inside a widget key / CSS class)."""
    return re.sub(r"[^a-z0-9]", "", text.lower())


def row_status(r: dict, severity_categories: Iterable[str]) -> str:
    """Status that colours a triage row: 'filtered_out', a severity label, or 'no_severity'."""
    if not is_informative(r):
        return "filtered_out"
    return severity_label(r, severity_categories) or "no_severity"


def row_key(status: str, tab: str, index: int) -> str:
    """Container key for one row; the CSS selects rows by the status part of the key."""
    return f"{ROW_PREFIX}{slug(status)}-{slug(tab)}-{index}"


def pill(status: str, statuses: Mapping[str, Mapping[str, str]]) -> str:
    """Status pill: tinted background, dark text, the status label (never colour alone)."""
    s = statuses[status]
    return (f'<span class="dl-pill" style="background:{s["bg"]};color:{s["text"]};'
            f'border-color:{s["color"]}">{html.escape(s["label"])}</span>')


def bar(fraction: float, label: str, strong: bool = False, value: str | None = None) -> str:
    """Labelled horizontal bar in the primary colour: label left, value (default: percent) right."""
    frac = min(max(float(fraction), 0.0), 1.0)
    cls = "dl-bar-label dl-strong" if strong else "dl-bar-label"
    shown = html.escape(value) if value is not None else f"{frac:.0%}"
    return (f'<div class="{cls}"><span>{html.escape(label)}</span><span>{shown}</span></div>'
            f'<div class="dl-bar"><div class="dl-bar-fill" style="width:{frac * 100:.1f}%"></div></div>')


def count_bars(counts: Mapping[str, int], order: Iterable[str] | None = None) -> str:
    """Image counts as labelled bars scaled to the largest; `order` fixes the order (else by count)."""
    keys = [k for k in order if k in counts] if order is not None else sorted(counts, key=lambda k: -counts[k])
    top = max((counts[k] for k in keys), default=0) or 1
    return "".join(bar(counts[k] / top, pretty(k), value=str(counts[k])) for k in keys)


def prob_bars(probs: Mapping[str, float]) -> str:
    """All class probabilities as labelled bars, highest first (the top class in bold)."""
    ranked = sorted(probs.items(), key=lambda kv: -kv[1])
    return "".join(bar(v, pretty(k), strong=i == 0) for i, (k, v) in enumerate(ranked))


def priority_block(priority: int) -> str:
    """Large monospace priority number with its caption."""
    return (f'<div class="dl-priority">{int(priority)}</div>'
            '<div class="dl-priority-cap">priority</div>')


def kpi_strip(counts: Mapping[str, int], statuses: Mapping[str, Mapping[str, str]],
              primary: str) -> str:
    """Uploaded -> Informative -> Severe -> Needs review, each a labelled tile with an accent."""
    tiles = [("Uploaded", counts["uploaded"], primary),
             ("Informative", counts["informative"], primary),
             (statuses["severe_damage"]["label"], counts["severe"], statuses["severe_damage"]["color"]),
             (statuses["needs_review"]["label"], counts["needs_review"], statuses["needs_review"]["color"])]
    parts = [f'<div class="dl-kpi" style="border-top-color:{c}"><div class="dl-kpi-num">{n}</div>'
             f'<div class="dl-kpi-label">{html.escape(t)}</div></div>' for t, n, c in tiles]
    return '<div class="dl-kpis">' + '<div class="dl-arrow">→</div>'.join(parts) + "</div>"


def blend_overlay(photo: Image.Image, overlay: Image.Image, opacity: float) -> Image.Image:
    """Fade between the photo (0) and the Grad-CAM overlay (1), at the overlay's size."""
    base = photo.convert("RGB").resize(overlay.size, Image.LANCZOS)
    return Image.blend(base, overlay.convert("RGB"), min(max(float(opacity), 0.0), 1.0))


def theme_css(base: Mapping[str, str], theme: Mapping) -> str:
    """The dashboard's one <style> block. `base` = primary/background/surface/text colours."""
    border, muted = theme["border"], theme["muted"]
    rows = "\n".join(
        f'div[class*="st-key-{ROW_PREFIX}{slug(k)}-"] {{ border-left: 4px solid {s["color"]}; }}'
        for k, s in theme["status"].items())
    return f"""<style>
.block-container {{ padding-top: 2rem; }}
h1, h2, h3 {{ letter-spacing: -0.01em; }}
.dl-header {{ border-bottom: 1px solid {border}; padding-bottom: .6rem; margin-bottom: 1rem; }}
.dl-header .dl-title {{ font-size: 1.9rem; font-weight: 700; color: {base["text"]}; }}
.dl-header .dl-sub {{ color: {muted}; font-size: .95rem; }}
.dl-kpis {{ display: flex; align-items: stretch; gap: .5rem; margin: .5rem 0 1.2rem; }}
.dl-kpi {{ flex: 1; background: {base["surface"]}; border: 1px solid {border};
          border-top: 4px solid {base["primary"]}; border-radius: 10px; padding: .7rem 1rem; }}
.dl-kpi-num {{ font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
              font-size: 1.9rem; font-weight: 700; color: {base["text"]}; line-height: 1.1; }}
.dl-kpi-label {{ color: {muted}; font-size: .85rem; text-transform: uppercase; letter-spacing: .04em; }}
.dl-arrow {{ align-self: center; color: {muted}; font-size: 1.3rem; }}
div[class*="st-key-{ROW_PREFIX}"] {{ background: {base["surface"]}; border: 1px solid {border};
          border-radius: 10px; padding: .6rem .9rem; margin-bottom: .35rem; }}
{rows}
div[class*="st-key-{ROW_PREFIX}"] [data-testid="stImage"] img {{ height: 110px; object-fit: cover;
          border-radius: 6px; }}
.dl-priority {{ font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
               font-size: 2.4rem; font-weight: 700; color: {base["text"]}; line-height: 1; text-align: center; }}
.dl-priority-cap {{ color: {muted}; font-size: .75rem; text-transform: uppercase; text-align: center;
                   letter-spacing: .06em; }}
.dl-cat {{ font-weight: 600; font-size: 1.05rem; color: {base["text"]}; }}
.dl-muted {{ color: {muted}; font-size: .82rem; }}
.dl-pill {{ display: inline-block; border: 1px solid; border-radius: 999px; padding: 2px 10px;
           font-size: .8rem; font-weight: 600; margin: 0 4px 4px 0; white-space: nowrap; }}
.dl-bar-label {{ display: flex; justify-content: space-between; font-size: .82rem; color: {muted};
                margin-top: .3rem; }}
.dl-bar-label.dl-strong {{ color: {base["text"]}; font-weight: 600; }}
.dl-bar {{ background: {border}; border-radius: 999px; height: 7px; overflow: hidden; }}
.dl-bar-fill {{ background: {base["primary"]}; height: 100%; border-radius: 999px; }}
.stTabs [data-baseweb="tab"] {{ font-weight: 600; }}
</style>"""
