"""Light "field report" theme for the dashboard: row status, HTML snippets and the single CSS block.

Pure functions (no Streamlit), so they are unit-tested. Base colours come from
.streamlit/config.toml (read with st.get_option in the app); everything else from the
`theme:` block of configs/dashboard.yaml. Every colour is rendered next to a text label.
All motion is CSS only and is switched off when the OS asks for reduced motion.
"""

from __future__ import annotations

import html
import random
import re
from collections.abc import Iterable, Mapping, Sequence

from PIL import Image

from disasterlens.dashboard.views import is_informative, pretty, severity_label

LANDING_TOP_KEY = "dl-landing-top"  # brand + dark toggle row of the landing page
DROP_KEY = "dl-drop"  # upload card of the landing page
TOOLBAR_KEY = "dl-toolbar"  # key of the top-bar container (sticky, frosted)
ROW_PREFIX = "row-"  # container key prefix; Streamlit renders it as CSS class st-key-<key>
EASE = "cubic-bezier(.2,.7,.2,1)"


def slug(text: str) -> str:
    """Lower-case alphanumerics only (safe inside a widget key / CSS class)."""
    return re.sub(r"[^a-z0-9]", "", text.lower())


def rgba(hex_color: str, alpha: float) -> str:
    """'#DC2626', 0.2 -> 'rgba(220,38,38,0.2)' (for glows and shadows)."""
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"


def _merge(a: Mapping, b: Mapping) -> dict:
    """Deep merge: values in `b` override `a`; nested mappings are merged key by key."""
    out = dict(a)
    for k, v in b.items():
        out[k] = _merge(a[k], v) if isinstance(v, Mapping) and isinstance(a.get(k), Mapping) else v
    return out


def resolve_theme(base: Mapping[str, str], theme: Mapping, dark: bool) -> tuple[dict, dict]:
    """Active (base colours, theme): light as configured, or with theme['dark'] merged over it."""
    if not dark:
        return dict(base), dict(theme)
    d = theme["dark"]
    return {**base, **d.get("base", {})}, _merge(theme, {k: v for k, v in d.items() if k != "base"})


def particles_html(cfg: Mapping) -> str:
    """Decorative floating dots (fixed layer behind the content). Deterministic for a given seed."""
    rng = random.Random(cfg["seed"])
    lo, hi = cfg["opacity"]
    drift = float(cfg["drift_px"])
    spans = []
    for _ in range(int(cfg["count"])):
        size, dur = rng.uniform(cfg["min_px"], cfg["max_px"]), rng.uniform(cfg["min_s"], cfg["max_s"])
        spans.append(
            f'<span style="left:{rng.uniform(0, 100):.1f}%;top:{rng.uniform(0, 100):.1f}%;'
            f'width:{size:.1f}px;height:{size:.1f}px;opacity:{rng.uniform(lo, hi):.2f};'
            f'--dx:{rng.uniform(-drift, drift):.0f}px;--dy:{rng.uniform(-drift, drift):.0f}px;'
            f'animation-duration:{dur:.1f}s;animation-delay:-{rng.uniform(0, dur):.1f}s"></span>')
    return '<div class="dl-particles" aria-hidden="true">' + "".join(spans) + "</div>"


def row_status(r: dict, severity_categories: Iterable[str]) -> str:
    """Status that colours a triage row: 'filtered_out', a severity label, or 'no_severity'."""
    if not is_informative(r):
        return "filtered_out"
    return severity_label(r, severity_categories) or "no_severity"


def row_key(status: str, tab: str, index: int, critical: bool = False, steps: int = 16) -> str:
    """Container key for one row. The CSS reads its parts: status (border colour),
    'crit' (glow) and d<n> (entrance delay step, capped at `steps` - 1)."""
    crit = "crit-" if critical else ""
    return f"{ROW_PREFIX}{slug(status)}-{crit}d{min(index, steps - 1)}-{slug(tab)}-{index}"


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


def priority_block(priority: int, critical: bool = False) -> str:
    """Large monospace priority number; the caption says 'critical' on critical rows."""
    cap = ('<div class="dl-priority-cap dl-crit-cap">critical</div>' if critical
           else '<div class="dl-priority-cap">priority</div>')
    return f'<div class="dl-priority">{int(priority)}</div>{cap}'


def hero(title: str, subtitle: str) -> str:
    """Header band: title and subtitle."""
    return (f'<div class="dl-hero"><div class="dl-hero-title">{html.escape(title)}</div>'
            f'<div class="dl-hero-sub">{html.escape(subtitle)}</div></div>')


def scan_panel(n_images: int, stages: Sequence[str]) -> str:
    """Shown while the models run: a sweeping scan line and the pipeline stages (no fake progress)."""
    chips = "".join(f'<span class="dl-stage" style="animation-delay:{i * 0.8:.1f}s">'
                    f'{i + 1} · {html.escape(s)}</span>' for i, s in enumerate(stages))
    return (f'<div class="dl-scan"><div class="dl-scan-line"></div>'
            f'<div class="dl-scan-title">Analysing {n_images} image(s)…</div>'
            f'<div class="dl-stages">{chips}</div></div>')


def kpi_strip(counts: Mapping[str, int], statuses: Mapping[str, Mapping[str, str]],
              primary: str) -> str:
    """Uploaded -> Informative -> Severe -> Needs review: labelled tiles whose numbers count up.
    The severe tile pulses while it is above zero."""
    tiles = [("Uploaded", counts["uploaded"], primary, False),
             ("Informative", counts["informative"], primary, False),
             (statuses["severe_damage"]["label"], counts["severe"], statuses["severe_damage"]["color"],
              counts["severe"] > 0),
             (statuses["needs_review"]["label"], counts["needs_review"], statuses["needs_review"]["color"],
              False)]
    parts = [f'<div class="dl-kpi{" dl-alert" if alert else ""}" '
             f'style="border-top-color:{c};animation-delay:{i * 90}ms">'
             f'<div class="dl-kpi-num"><span class="dl-count" style="--target:{int(n)}" '
             f'role="img" aria-label="{int(n)}"></span></div>'
             f'<div class="dl-kpi-label">{html.escape(t)}</div></div>'
             for i, (t, n, c, alert) in enumerate(tiles)]
    return '<div class="dl-kpis">' + '<div class="dl-arrow">→</div>'.join(parts) + "</div>"


def brand(name: str) -> str:
    """Small logo mark + product name (landing top row)."""
    return f'<div class="dl-brand"><span class="dl-logo"></span>{html.escape(name)}</div>'


def landing_hero(headline: str, lead: str) -> str:
    """Centred headline and lead with radar rings behind them; works on both themes."""
    rings = "".join(f'<span style="animation-delay:{i * 1.3:.1f}s"></span>' for i in range(3))
    return (f'<section class="dl-landing-hero"><div class="dl-radar" aria-hidden="true">{rings}</div>'
            f'<h1 class="dl-headline">{html.escape(headline)}</h1>'
            f'<p class="dl-lead">{html.escape(lead)}</p></section>')


def section_title(kicker: str, title: str) -> str:
    """Small uppercase kicker above a section heading."""
    return (f'<div class="dl-section"><div class="dl-kicker">{html.escape(kicker)}</div>'
            f'<div class="dl-section-title">{html.escape(title)}</div></div>')


def steps_html(steps: Sequence[Mapping[str, str]]) -> str:
    """Pipeline as a timeline: icon nodes on a track that fills left to right, each node lighting up
    as the fill reaches it (one cycle per `--n` steps)."""
    nodes = "".join(
        f'<div class="dl-step" style="--i:{i}"><div class="dl-step-node">{s["icon"]}</div>'
        f'<div class="dl-step-num">Step {i + 1:02d}</div><div class="dl-step-title">{html.escape(s["title"])}</div>'
        f'<div class="dl-step-text">{html.escape(s["text"])}</div></div>' for i, s in enumerate(steps))
    return (f'<div class="dl-timeline" style="--n:{len(steps)}"><div class="dl-track" aria-hidden="true">'
            f'<div class="dl-track-fill"></div></div>{nodes}</div>')


def features_html(features: Sequence[Mapping[str, str]]) -> str:
    """Feature cards as a bento grid (wide / narrow alternating), gradient edges, icon watermark."""
    cards = "".join(
        f'<div class="dl-feature" style="--i:{i}"><div class="dl-feature-mark" aria-hidden="true">{f["icon"]}</div>'
        f'<div class="dl-feature-icon">{f["icon"]}</div><div class="dl-feature-title">{html.escape(f["title"])}</div>'
        f'<div class="dl-feature-text">{html.escape(f["text"])}</div></div>' for i, f in enumerate(features))
    return f'<div class="dl-bento">{cards}</div>'


def band_header(label: str, lo: int, hi: int, count: int, color: str) -> str:
    """Section header of one priority band: coloured mark + name (never colour alone), range, count."""
    noun = "image" if count == 1 else "images"
    return (f'<div class="dl-band" style="--band:{color}"><span class="dl-band-mark"></span>'
            f'<span class="dl-band-name">{html.escape(label)}</span>'
            f'<span class="dl-band-range">priority {lo}–{hi}</span>'
            f'<span class="dl-band-count">{count} {noun}</span></div>')


def card_html(img_src: str, priority: int, critical: bool, pills: str, icon: str, title: str,
              bars: str, caption: str) -> str:
    """Photo-first triage card: photo with the priority badge and status pills over it, then the
    category, confidence bars and file name. `pills` and `bars` are HTML from pill() / bar()."""
    cap = "critical" if critical else "priority"
    badge = (f'<div class="dl-card-prio{" dl-card-crit" if critical else ""}">'
             f'<b>{int(priority)}</b><span>{cap}</span></div>')
    return (f'<div class="dl-card-media"><img src="{img_src}" alt="{html.escape(caption)}">'
            f'{badge}<div class="dl-card-pills">{pills}</div></div>'
            f'<div class="dl-card-body"><div class="dl-cat">{icon} {html.escape(title)}</div>{bars}'
            f'<div class="dl-muted" title="{html.escape(caption)}">{html.escape(caption)}</div></div>')


def blend_overlay(photo: Image.Image, overlay: Image.Image, opacity: float) -> Image.Image:
    """Fade between the photo (0) and the Grad-CAM overlay (1), at the overlay's size."""
    base = photo.convert("RGB").resize(overlay.size, Image.LANCZOS)
    return Image.blend(base, overlay.convert("RGB"), min(max(float(opacity), 0.0), 1.0))


def native_dark_css(base: Mapping[str, str], theme: Mapping) -> str:
    """Dark overrides for Streamlit's own widgets (they follow .streamlit/config.toml, which is light)."""
    bg, surface, text, primary = base["background"], base["surface"], base["text"], base["primary"]
    border, muted = theme["border"], theme["muted"]
    return f"""
.stApp, [data-testid="stAppViewContainer"] {{ color: {text}; }}
.stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp p, .stApp label, .stApp li,
[data-testid="stMarkdownContainer"], [data-testid="stWidgetLabel"] * {{ color: {text}; }}
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] * {{ color: {muted}; }}
[data-baseweb="select"] > div, [data-baseweb="input"] > div, .stApp textarea,
[data-testid="stMultiSelect"] div:has(> div > input), [data-testid="stSelectbox"] div:has(> div > input) {{
  background-color: {bg} !important; color: {text} !important; border-color: {border} !important; }}
.stApp input {{ background-color: transparent !important; color: {text} !important; }}
.stApp input::placeholder {{ color: {muted} !important; opacity: 1; }}
[data-testid="stMultiSelect"] button, [data-testid="stMultiSelect"] svg,
[data-testid="stSelectbox"] button, [data-testid="stSelectbox"] svg {{ color: {muted} !important; }}
[data-baseweb="popover"] [role="listbox"], [data-baseweb="popover"] ul, [data-baseweb="menu"],
[data-testid="stPopoverBody"] {{ background: {surface} !important; color: {text}; }}
[role="option"] {{ background: {surface} !important; color: {text} !important; }}
div:has(> [role="listbox"]) {{ background: {surface} !important; border-color: {border} !important; }}
[data-testid="stDialog"] button[aria-label="Close"], [data-testid="stDialog"] button[aria-label="Close"] * {{
  color: {text} !important; }}
[role="option"]:hover, [role="option"][aria-selected="true"] {{ background: {border} !important; }}
[data-testid="stFileUploaderDropzone"] {{ background: {bg}; color: {text}; border-color: {border}; }}
[data-testid="stFileUploaderDropzone"] *, [data-testid="stFileUploaderFile"] * {{ color: {text}; }}
[data-testid="stBaseButton-secondary"], [data-testid="stPopover"] button, .stDownloadButton button {{
  background: {surface}; color: {text}; border-color: {border}; }}
[data-testid="stBaseButton-primary"] {{ background: {primary}; border-color: {primary}; color: {bg}; }}
[data-testid="stExpander"] summary, [data-testid="stExpander"] summary * {{ color: {text}; }}
[data-testid="stDialog"] [role="dialog"] {{ background: {surface}; color: {text}; }}
.stTabs [data-baseweb="tab"] {{ color: {muted}; }}
.stTabs [data-baseweb="tab"][aria-selected="true"] {{ color: {primary}; }}
.stTabs [data-baseweb="tab-highlight"] {{ background: {primary}; }}
.stTabs [data-baseweb="tab-border"] {{ background: {border}; }}
[data-testid="stTab"] {{ outline-color: {primary} !important; }}
[data-testid="stTab"][aria-selected="true"], [data-testid="stTab"][aria-selected="true"] p {{
  color: {primary} !important; border-color: {primary} !important; }}
[data-testid="stTab"][aria-selected="true"] > div:not([data-testid]) {{ background-color: {primary} !important; }}
[data-testid="stCheckbox"] label:has(input:checked) > div:not([data-testid]),
[data-testid="stRadio"] label:has(input:checked) > div:not([data-testid]) {{ background-color: {primary} !important; }}
[data-testid="stTooltipIcon"], [data-testid="stTooltipIcon"] * {{ color: {muted} !important; }}
[data-testid="stSlider"] [role="group"] > div > div:first-child {{ background-image: none !important;
  background-color: {border} !important; }}
[data-testid="stSlider"] [role="group"] > div > div[style*="translate"] {{ background-color: {primary} !important;
  box-shadow: 0 0 0 4px {rgba(primary, .2)}; }}
[data-testid="stSliderThumbValue"], [data-testid="stSliderThumbValue"] * {{ color: {primary} !important;
  outline-color: {primary} !important; border-color: {primary} !important; }}
[data-testid="stAlert"] {{ background: {surface}; color: {text}; }}
[data-testid="stDataFrame"] {{ filter: invert(.9) hue-rotate(180deg); }}
[data-testid="stToolbar"] *, [data-testid="stHeader"] button {{ color: {text}; }}
"""


def theme_css(base: Mapping[str, str], theme: Mapping, dark: bool = False) -> str:
    """The dashboard's one <style> block. `base` = primary/background/surface/text colours.
    Pass the values from resolve_theme(); `dark` adds overrides for Streamlit's own widgets."""
    border, muted, hero_c = theme["border"], theme["muted"], theme["hero"]
    severe, motion = theme["status"]["severe_damage"], theme["motion"]
    enter, step, count_ms = motion["enter_ms"], motion["stagger_ms"], motion["count_ms"]
    text_font = f"'{theme['font_text']}', 'Source Sans Pro', system-ui, sans-serif"
    mono_font = f"'{theme['font_mono']}', ui-monospace, SFMono-Regular, Menlo, Consolas, monospace"
    row = f'div[class*="st-key-{ROW_PREFIX}"]'
    borders = "\n".join(
        f'div[class*="st-key-{ROW_PREFIX}{slug(k)}-"] {{ border-top: 4px solid {s["color"]}; }}'
        for k, s in theme["status"].items())
    stagger = "\n".join(f'{row}[class*="-d{i}-"] {{ animation-delay: {i * step}ms; }}'
                        for i in range(int(motion["stagger_steps"])))
    return f"""<style>
@import url('{theme["fonts_url"]}');
@property --dl-n {{ syntax: '<integer>'; inherits: false; initial-value: 0; }}

/* page: map-paper dot grid */
[data-testid="stAppViewContainer"] {{ background-color: {base["background"]};
  background-image: radial-gradient({border} 1px, transparent 1px); background-size: 22px 22px; }}
[data-testid="stHeader"] {{ background: {rgba(base["background"], .72)}; backdrop-filter: blur(8px); }}
.block-container {{ padding-top: 4.2rem; position: relative; z-index: 1; }}

/* floating dots: fixed layer under the content */
.dl-particles {{ position: fixed; inset: 0; z-index: -1; pointer-events: none; overflow: hidden; }}
.dl-particles span {{ position: absolute; border-radius: 50%; background: {base["primary"]};
  box-shadow: 0 0 12px {rgba(base["primary"], .55)}; animation: dl-float 20s ease-in-out infinite alternate; }}

/* top bar (replaces the sidebar): sticky, frosted */
[data-testid="stLayoutWrapper"]:has(> div[class*="st-key-{TOOLBAR_KEY}"]) {{ position: sticky;
  top: 3.9rem; z-index: 50; }}
div[class*="st-key-{TOOLBAR_KEY}"] {{ background: {rgba(base["surface"], .82)}; backdrop-filter: blur(12px); border: 1px solid {border};
  border-radius: 14px; padding: .55rem 1rem .35rem; margin-bottom: 1rem;
  box-shadow: 0 8px 24px {rgba("#000000", .08)}; animation: dl-rise {enter}ms {EASE} both; }}
h1, h2, h3, .dl-hero, .dl-kpi, .dl-cat, .dl-pill, .dl-bar-label, .dl-muted, .dl-scan {{
  font-family: {text_font}; }}
h1, h2, h3 {{ letter-spacing: -0.015em; }}

/* hero header */
.dl-hero {{ position: relative; overflow: hidden; border-radius: 16px; padding: 1.4rem 1.7rem;
  margin-bottom: 1.1rem; color: {hero_c["text"]};
  background: linear-gradient(120deg, {hero_c["from"]} 0%, {hero_c["to"]} 100%);
  box-shadow: 0 12px 32px {rgba(hero_c["to"], .28)}; animation: dl-rise {enter}ms {EASE} both; }}
.dl-hero::before {{ content: ""; position: absolute; inset: 0;
  background-image: radial-gradient({rgba("#FFFFFF", .13)} 1px, transparent 1px); background-size: 18px 18px; }}
.dl-hero::after {{ content: ""; position: absolute; top: 0; bottom: 0; left: -45%; width: 40%;
  background: linear-gradient(90deg, transparent, {rgba("#FFFFFF", .12)}, transparent);
  animation: dl-sweep 7s ease-in-out infinite; }}
.dl-hero > * {{ position: relative; z-index: 1; }}
.dl-hero-title {{ font-size: 2.1rem; font-weight: 700; letter-spacing: -0.025em; line-height: 1.1; }}
.dl-hero-sub {{ opacity: .86; margin-top: .3rem; font-size: .98rem; }}

/* KPI strip: tiles rise one after another, numbers count up */
.dl-kpis {{ display: flex; align-items: stretch; gap: .5rem; margin: .4rem 0 1.3rem; }}
.dl-kpi {{ flex: 1; background: {base["surface"]}; border: 1px solid {border}; border-top: 4px solid;
  border-radius: 12px; padding: .8rem 1.1rem; animation: dl-rise {enter}ms {EASE} both;
  transition: transform .18s ease, box-shadow .18s ease; }}
.dl-kpi:hover {{ transform: translateY(-3px); box-shadow: 0 10px 24px {rgba(base["text"], .08)}; }}
.dl-kpi.dl-alert {{ animation: dl-rise {enter}ms {EASE} both, dl-ring 2.4s ease-in-out 1s infinite; }}
.dl-kpi-num {{ font-family: {mono_font}; font-size: 2.1rem; font-weight: 700; color: {base["text"]};
  line-height: 1.1; font-variant-numeric: tabular-nums; }}
.dl-count {{ --dl-n: var(--target); counter-reset: dl-n var(--dl-n);
  animation: dl-count {count_ms}ms {EASE} both; }}
.dl-count::after {{ content: counter(dl-n); }}
.dl-kpi-label {{ color: {muted}; font-size: .78rem; font-weight: 600; text-transform: uppercase;
  letter-spacing: .06em; }}
.dl-arrow {{ align-self: center; color: {muted}; font-size: 1.3rem; animation: dl-nudge 2.6s ease-in-out infinite; }}

/* scanning panel (while the models run) */
.dl-scan {{ position: relative; overflow: hidden; background: {base["surface"]}; border: 1px dashed {base["primary"]};
  border-radius: 14px; padding: 1.3rem 1.5rem; margin: .6rem 0 1rem; }}
.dl-scan-line {{ position: absolute; left: 0; right: 0; top: 0; height: 2px;
  background: linear-gradient(90deg, transparent, {base["primary"]}, transparent);
  box-shadow: 0 0 14px {base["primary"]}; animation: dl-scan 1.6s ease-in-out infinite alternate; }}
.dl-scan-title {{ font-weight: 700; font-size: 1.1rem; color: {base["text"]}; margin-bottom: .6rem; }}
.dl-stage {{ display: inline-block; padding: 4px 12px; margin: 0 6px 6px 0; border-radius: 999px;
  border: 1px solid {border}; font-size: .82rem; font-weight: 600; color: {muted}; background: {base["surface"]};
  animation: dl-stage 2.4s ease-in-out infinite; }}

/* triage cards: photo first, coloured top edge, rise one after another, lift on hover, critical glow */
{row} {{ background: {base["surface"]}; border: 1px solid {border}; border-radius: 14px; overflow: hidden;
  padding: 0 0 .75rem; gap: .55rem; height: 100%; animation: dl-rise {enter}ms {EASE} both;
  transition: transform .2s ease, box-shadow .2s ease; }}
{row}:hover {{ transform: translateY(-4px); box-shadow: 0 16px 32px {rgba(base["text"], .12)}; }}
{borders}
{row}[class*="-crit-"] {{ animation: dl-rise {enter}ms {EASE} both, dl-glow 2.6s ease-in-out infinite; }}
{stagger}
{row} .stButton {{ padding: 0 .85rem; }}
.dl-card-media {{ position: relative; height: 180px; overflow: hidden; background: {border}; }}
.dl-card-media img {{ width: 100%; height: 100%; object-fit: cover; display: block; transition: transform .5s ease; }}
{row}:hover .dl-card-media img {{ transform: scale(1.06); }}
.dl-card-media::after {{ content: ""; position: absolute; inset: 0; pointer-events: none;
  background: linear-gradient(180deg, {rgba("#000000", .38)} 0%, transparent 38%, transparent 70%, {rgba("#000000", .25)} 100%); }}
.dl-card-prio {{ position: absolute; z-index: 1; top: .6rem; left: .6rem; display: flex; align-items: baseline; gap: .35rem;
  padding: .2rem .6rem .25rem; border-radius: 10px; background: {rgba(base["surface"], .9)}; backdrop-filter: blur(6px);
  box-shadow: 0 4px 14px {rgba("#000000", .2)}; font-family: {text_font}; }}
.dl-card-prio b {{ font-family: {mono_font}; font-size: 1.55rem; line-height: 1; color: {base["text"]};
  font-variant-numeric: tabular-nums; }}
.dl-card-prio span {{ font-size: .66rem; font-weight: 700; letter-spacing: .08em; text-transform: uppercase; color: {muted}; }}
.dl-card-prio.dl-card-crit {{ background: {severe["color"]}; }}
.dl-card-prio.dl-card-crit b, .dl-card-prio.dl-card-crit span {{ color: #FFFFFF; }}
.dl-card-pills {{ position: absolute; z-index: 1; top: .6rem; right: .45rem; left: 45%; display: flex; flex-wrap: wrap;
  justify-content: flex-end; }}
.dl-card-pills .dl-pill {{ box-shadow: 0 2px 8px {rgba("#000000", .18)}; }}
.dl-card-body {{ padding: .7rem .95rem 1.1rem; min-height: 9.7rem; }}
.dl-card-body .dl-muted {{ overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }}
.dl-band {{ display: flex; align-items: center; gap: .7rem; margin: 1.1rem 0 .7rem; padding-bottom: .45rem;
  border-bottom: 1px solid {border}; font-family: {text_font}; animation: dl-fade .4s ease both; }}
.dl-band-mark {{ width: 12px; height: 12px; border-radius: 4px; background: var(--band);
  box-shadow: 0 0 0 4px color-mix(in srgb, var(--band) 22%, transparent); }}
.dl-band-name {{ font-weight: 750; font-size: 1.15rem; color: {base["text"]}; letter-spacing: -0.01em; }}
.dl-band-range {{ font-family: {mono_font}; font-size: .78rem; color: {muted}; }}
.dl-band-count {{ margin-left: auto; font-size: .78rem; font-weight: 700; color: {muted}; text-transform: uppercase;
  letter-spacing: .06em; padding: 2px 10px; border: 1px solid {border}; border-radius: 999px; }}
.dl-priority {{ font-family: {mono_font}; font-size: 2.5rem; font-weight: 700; color: {base["text"]};
  line-height: 1; text-align: center; font-variant-numeric: tabular-nums; }}
.dl-priority-cap {{ color: {muted}; font-size: .72rem; font-weight: 600; text-transform: uppercase;
  text-align: center; letter-spacing: .08em; margin-top: .2rem; }}
.dl-crit-cap {{ color: {severe["text"]}; }}
.dl-cat {{ font-weight: 600; font-size: 1.05rem; color: {base["text"]}; }}
.dl-muted {{ color: {muted}; font-size: .8rem; margin-top: .25rem; }}
.dl-pill {{ display: inline-block; border: 1px solid; border-radius: 999px; padding: 3px 11px;
  font-size: .78rem; font-weight: 600; margin: 0 4px 5px 0; white-space: nowrap;
  animation: dl-pop .45s cubic-bezier(.3,1.6,.5,1) .25s both; }}

/* bars grow from zero, then one sheen sweep */
.dl-bar-label {{ display: flex; justify-content: space-between; font-size: .8rem; color: {muted}; margin-top: .35rem; }}
.dl-bar-label.dl-strong {{ color: {base["text"]}; font-weight: 600; }}
.dl-bar {{ background: {border}; border-radius: 999px; height: 7px; overflow: hidden; }}
.dl-bar-fill {{ position: relative; overflow: hidden; height: 100%; border-radius: 999px;
  background: linear-gradient(90deg, {base["primary"]}, {rgba(base["primary"], .78)});
  animation: dl-grow .9s {EASE} .15s both; }}
.dl-bar-fill::after {{ content: ""; position: absolute; inset: 0; translate: -100% 0;
  background: linear-gradient(90deg, transparent, {rgba("#FFFFFF", .55)}, transparent);
  animation: dl-sheen 1.1s ease-out 1s both; }}

/* landing page */
div[class*="st-key-{LANDING_TOP_KEY}"] {{ margin-bottom: .2rem; }}
.dl-brand {{ display: flex; align-items: center; gap: .6rem; font-weight: 700; font-size: 1.15rem;
  color: {base["text"]}; letter-spacing: -0.01em; }}
.dl-logo {{ width: 26px; height: 26px; border-radius: 8px; position: relative;
  background: linear-gradient(135deg, {hero_c["from"]}, {hero_c["to"]}); box-shadow: 0 4px 12px {rgba(base["primary"], .35)}; }}
.dl-logo::after {{ content: ""; position: absolute; inset: 7px; border-radius: 50%; border: 2px solid {hero_c["accent"]};
  animation: dl-ping 2.2s ease-out infinite; }}
.dl-landing-hero {{ position: relative; text-align: center; padding: 3.2rem 1rem 1.6rem; overflow: visible; }}
.dl-radar {{ position: absolute; left: 50%; top: 46%; width: 0; height: 0; z-index: -1; }}
.dl-radar span {{ position: absolute; left: -260px; top: -260px; width: 520px; height: 520px; border-radius: 50%;
  border: 1px solid {rgba(base["primary"], .35)}; background: radial-gradient(circle, {rgba(base["primary"], .07)}, transparent 65%);
  animation: dl-radar 3.9s ease-out infinite; opacity: 0; }}
.stApp .dl-headline {{ font-family: {text_font}; font-size: clamp(2.4rem, 5vw, 4rem); font-weight: 800; line-height: 1.04;
  letter-spacing: -0.035em; margin: 1.1rem auto .9rem; max-width: 16ch; padding: 0;
  background: linear-gradient(100deg, {base["text"]} 0%, {base["text"]} 35%, {base["primary"]} 50%, {base["text"]} 65%, {base["text"]} 100%);
  background-size: 250% 100%; -webkit-background-clip: text; background-clip: text; color: transparent;
  animation: dl-rise {enter}ms {EASE} 80ms both, dl-shine 6s ease-in-out 1s infinite; }}
.stApp .dl-lead {{ max-width: 62ch; margin: 0 auto; color: {muted}; font-size: 1.12rem; line-height: 1.6;
  animation: dl-rise {enter}ms {EASE} 160ms both; }}
div[class*="st-key-{DROP_KEY}"] {{ max-width: 760px; margin: .4rem auto 2.6rem; padding: 1.1rem 1.3rem 1rem;
  background: {rgba(base["surface"], .86)}; backdrop-filter: blur(10px); border: 1px solid {border};
  border-radius: 18px; box-shadow: 0 18px 50px {rgba(base["primary"], .14)}; animation: dl-rise {enter}ms {EASE} 240ms both; }}
div[class*="st-key-{DROP_KEY}"] [data-testid="stFileUploaderDropzone"] {{ padding: 1.6rem 1.2rem;
  border: 1.5px dashed {rgba(base["primary"], .55)}; border-radius: 14px; background: {rgba(base["primary"], .04)};
  transition: border-color .2s ease, background .2s ease; }}
div[class*="st-key-{DROP_KEY}"] [data-testid="stFileUploaderDropzone"]:hover {{ border-color: {base["primary"]};
  background: {rgba(base["primary"], .08)}; }}
.dl-section {{ text-align: center; margin: 1.4rem 0 1.1rem; }}
.dl-kicker {{ color: {base["primary"]}; font-size: .78rem; font-weight: 700; letter-spacing: .12em; text-transform: uppercase; }}
.dl-section-title {{ font-family: {text_font}; color: {base["text"]}; font-size: 1.75rem; font-weight: 750;
  letter-spacing: -0.02em; margin-top: .25rem; }}
/* how it works: timeline; the track fills left to right and each node lights up as it is reached */
.dl-timeline {{ --cycle: 6s; position: relative; display: grid; grid-template-columns: repeat(var(--n), 1fr);
  gap: 1.2rem; font-family: {text_font}; padding-top: .3rem; }}
.dl-track {{ position: absolute; top: calc(.3rem + 36px); left: calc(50% / var(--n)); right: calc(50% / var(--n));
  height: 3px; border-radius: 3px; background: {border}; overflow: hidden; }}
.dl-track-fill {{ height: 100%; width: 0; border-radius: 3px;
  background: linear-gradient(90deg, {rgba(base["primary"], .3)}, {base["primary"]});
  box-shadow: 0 0 12px {base["primary"]}; animation: dl-track var(--cycle) linear infinite; }}
.dl-step {{ position: relative; text-align: center; padding: 0 .4rem; animation: dl-rise {enter}ms {EASE} both;
  animation-delay: calc(var(--i) * 120ms); }}
.dl-step-node {{ position: relative; z-index: 1; width: 72px; height: 72px; margin: 0 auto .9rem; border-radius: 50%;
  display: grid; place-items: center; font-size: 1.85rem; background: {base["surface"]};
  border: 2px solid {rgba(base["primary"], .35)}; box-shadow: 0 6px 18px {rgba(base["text"], .08)};
  animation: dl-node var(--cycle) ease-out infinite; animation-delay: calc(var(--i) * var(--cycle) * .75 / (var(--n) - 1));
  transition: transform .2s ease; }}
.dl-step:hover .dl-step-node {{ transform: scale(1.08) rotate(-4deg); }}
.dl-step-num {{ font-family: {mono_font}; font-size: .72rem; font-weight: 700; letter-spacing: .14em;
  text-transform: uppercase; color: {base["primary"]}; }}
.dl-step-title {{ font-weight: 750; color: {base["text"]}; font-size: 1.12rem; margin-top: .2rem; }}
.dl-step-text, .dl-feature-text {{ color: {muted}; font-size: .9rem; line-height: 1.55; margin-top: .3rem; }}
.dl-step-text {{ max-width: 24ch; margin-left: auto; margin-right: auto; }}
@media (max-width: 900px) {{ .dl-timeline {{ grid-template-columns: repeat(2, 1fr); row-gap: 1.8rem; }}
  .dl-track {{ display: none; }} }}

/* what you get: bento grid with gradient edges, an icon tile and a large faded icon watermark */
.dl-bento {{ display: grid; grid-template-columns: repeat(5, 1fr); gap: 1rem; font-family: {text_font}; }}
.dl-feature {{ position: relative; overflow: hidden; grid-column: span 2; padding: 1.4rem 1.5rem 1.5rem;
  border-radius: 18px; border: 1px solid transparent;
  background: linear-gradient({base["surface"]}, {base["surface"]}) padding-box,
    linear-gradient(135deg, {rgba(base["primary"], .7)}, {border} 45%, {border} 65%, {rgba(hero_c["accent"], .6)}) border-box;
  animation: dl-rise {enter}ms {EASE} both; animation-delay: calc(var(--i) * 90ms);
  transition: transform .25s ease, box-shadow .25s ease; }}
.dl-feature:nth-child(4n+1), .dl-feature:nth-child(4n) {{ grid-column: span 3; }}
.dl-feature::before {{ content: ""; position: absolute; inset: 0; opacity: 0; transition: opacity .3s ease; pointer-events: none;
  background: radial-gradient(420px circle at 0% 0%, {rgba(base["primary"], .14)}, transparent 60%); }}
.dl-feature:hover {{ transform: translateY(-4px); box-shadow: 0 18px 40px {rgba(base["primary"], .18)}; }}
.dl-feature:hover::before {{ opacity: 1; }}
.dl-feature > * {{ position: relative; }}
.dl-feature-icon {{ width: 52px; height: 52px; display: grid; place-items: center; font-size: 1.6rem; border-radius: 14px;
  margin-bottom: 1rem; background: linear-gradient(135deg, {hero_c["from"]}, {hero_c["to"]});
  box-shadow: 0 8px 20px {rgba(hero_c["from"], .35)}, inset 0 0 0 1px {rgba("#FFFFFF", .15)}; }}
.dl-feature-mark {{ position: absolute; right: -.6rem; bottom: -2.2rem; font-size: 8.5rem; line-height: 1;
  opacity: .07; filter: grayscale(1); rotate: -14deg; transition: rotate .4s ease, opacity .4s ease; pointer-events: none; }}
.dl-feature:hover .dl-feature-mark {{ rotate: 0deg; opacity: .12; }}
.dl-feature-title {{ font-weight: 750; font-size: 1.15rem; color: {base["text"]}; letter-spacing: -0.01em; }}
.dl-feature-text {{ max-width: 46ch; }}
@media (max-width: 900px) {{ .dl-bento {{ grid-template-columns: 1fr; }} .dl-feature {{ grid-column: auto !important; }} }}
.dl-footnote {{ max-width: 70ch; margin: 2.4rem auto 1rem; text-align: center; color: {muted}; font-size: .85rem;
  line-height: 1.55; font-family: {text_font}; border-top: 1px solid {border}; padding-top: 1.2rem; }}

/* tabs, buttons, dialog */
.stTabs [data-baseweb="tab"] {{ font-weight: 600; transition: color .15s ease; }}
.stTabs [data-baseweb="tab-panel"] {{ animation: dl-fade .35s ease both; }}
.stButton button, .stDownloadButton button {{ border-radius: 10px; transition: transform .15s ease, box-shadow .15s ease; }}
.stButton button:hover, .stDownloadButton button:hover {{ transform: translateY(-1px);
  box-shadow: 0 6px 16px {rgba(base["primary"], .18)}; }}
[data-testid="stExpander"] details {{ background: {base["surface"]}; border: 1px solid {border};
  border-radius: 12px; }}
[data-testid="stExpander"] summary {{ font-weight: 600; }}
[data-testid="stDialog"] img {{ animation: dl-fade .4s ease both; border-radius: 10px; }}

@keyframes dl-radar {{ 0% {{ transform: scale(.25); opacity: 0; }} 15% {{ opacity: 1; }}
  100% {{ transform: scale(1.35); opacity: 0; }} }}
@keyframes dl-shine {{ 0%, 100% {{ background-position: 100% 0; }} 50% {{ background-position: 0% 0; }} }}
@keyframes dl-track {{ 0% {{ width: 0; opacity: 1; }} 75% {{ width: 100%; opacity: 1; }} 92%, 100% {{ width: 100%; opacity: 0; }} }}
@keyframes dl-node {{ 0% {{ border-color: {base["primary"]}; scale: 1.1;
    box-shadow: 0 0 0 0 {rgba(base["primary"], .5)}, 0 0 24px {rgba(base["primary"], .45)}; }}
  18% {{ box-shadow: 0 0 0 14px {rgba(base["primary"], 0)}, 0 0 18px {rgba(base["primary"], .25)}; scale: 1; }}
  40%, 100% {{ border-color: {rgba(base["primary"], .35)}; box-shadow: 0 6px 18px {rgba(base["text"], .08)}; }} }}
@keyframes dl-float {{ to {{ translate: var(--dx) var(--dy); }} }}
@keyframes dl-rise {{ from {{ opacity: 0; translate: 0 14px; }} }}
@keyframes dl-fade {{ from {{ opacity: 0; }} }}
@keyframes dl-pop {{ from {{ opacity: 0; scale: .6; }} }}
@keyframes dl-grow {{ from {{ width: 0; }} }}
@keyframes dl-sheen {{ to {{ translate: 100% 0; }} }}
@keyframes dl-count {{ from {{ --dl-n: 0; }} }}
@keyframes dl-sweep {{ 0% {{ left: -45%; }} 55%, 100% {{ left: 110%; }} }}
@keyframes dl-scan {{ to {{ top: calc(100% - 2px); }} }}
@keyframes dl-nudge {{ 0%, 100% {{ translate: 0 0; }} 50% {{ translate: 3px 0; }} }}
@keyframes dl-ping {{ 0% {{ box-shadow: 0 0 0 0 {rgba(hero_c["accent"], .75)}; }}
  100% {{ box-shadow: 0 0 0 10px {rgba(hero_c["accent"], 0)}; }} }}
@keyframes dl-ring {{ 0%, 100% {{ box-shadow: 0 0 0 0 {rgba(severe["color"], 0)}; }}
  50% {{ box-shadow: 0 0 0 5px {rgba(severe["color"], .16)}; }} }}
@keyframes dl-glow {{ 0%, 100% {{ box-shadow: 0 0 0 0 {rgba(severe["color"], 0)}; }}
  50% {{ box-shadow: 0 0 0 3px {rgba(severe["color"], .14)}, 0 8px 22px {rgba(severe["color"], .16)}; }} }}
@keyframes dl-stage {{ 0%, 100% {{ background: {base["surface"]}; color: {muted}; border-color: {border}; }}
  20%, 40% {{ background: {base["primary"]}; color: {base["surface"]}; border-color: {base["primary"]}; }} }}

{native_dark_css(base, theme) if dark else ""}
@media (prefers-reduced-motion: reduce) {{
  *, *::before, *::after {{ animation: none !important; transition: none !important; }}
}}
</style>"""
