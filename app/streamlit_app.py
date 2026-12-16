"""DisasterLens triage dashboard (M6), light "field report" theme.

    streamlit run app/streamlit_app.py

Talks to the FastAPI backend over HTTP (env API_URL, default from configs/dashboard.yaml).
Start the API first: uvicorn disasterlens.api.main:app --port 8000
Or run the models in-process instead of the API: set DISASTERLENS_BACKEND=local (used on Streamlit Community
Cloud through cloud/streamlit_app.py; checkpoints are downloaded on first start, see configs/dashboard.yaml).
Base colours: .streamlit/config.toml; all other colours: configs/dashboard.yaml -> theme.
"""

from __future__ import annotations

import html
import os
from pathlib import Path

import streamlit as st

from disasterlens.dashboard.client import ApiClient, ApiError, unique_names
from disasterlens.dashboard.local import LocalClient, checkpoint_paths, fetch_from_hub
from disasterlens.dashboard.theme import (
    DROP_KEY,
    LANDING_TOP_KEY,
    TOOLBAR_KEY,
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
    row_key,
    row_status,
    scan_panel,
    section_title,
    steps_html,
    theme_css,
)
from disasterlens.dashboard.views import (
    band_range,
    blur_boxes,
    data_uri,
    decode_b64_png,
    detect_faces,
    filter_results,
    fit,
    funnel,
    group_by_band,
    is_informative,
    open_image,
    pretty,
    results_frame,
    scale_boxes,
    thumbnail_bytes,
    visible_rows,
)
from disasterlens.utils.config import load_yaml

CFG = load_yaml(os.environ.get("DASHBOARD_CONFIG", "configs/dashboard.yaml"))
API_URL = os.environ.get("API_URL", CFG["api_url"])
# "api" = FastAPI service at API_URL; "local" = models in this process (Streamlit Community Cloud)
BACKEND = os.environ.get("DISASTERLENS_BACKEND", CFG.get("backend", "api"))

# Colours, defined once: base from .streamlit/config.toml, the rest from configs/dashboard.yaml.
# The script re-runs on every interaction, so the dark-mode toggle (key "dark") takes effect here.
LIGHT_BASE = {"primary": st.get_option("theme.primaryColor"),
              "background": st.get_option("theme.backgroundColor"),
              "surface": st.get_option("theme.secondaryBackgroundColor"),
              "text": st.get_option("theme.textColor")}
DARK = bool(st.session_state.get("dark", False))
BASE, THEME = resolve_theme(LIGHT_BASE, CFG["theme"], DARK)
STATUS = THEME["status"]
ICONS = THEME["category_icons"]
BANDS = CFG["priority_bands"]  # first band = critical
CRITICAL = int(BANDS[0]["min"])
STAGGER_STEPS = int(THEME["motion"]["stagger_steps"])
SCAN_STAGES = ["Informative filter (Model 1)", "Category (Model 2A)", "Damage severity (Model 2B)",
               "Priority score"]
LANDING = CFG["landing"]
IMAGE_TYPES = ["jpg", "jpeg", "png", "webp", "bmp", "gif"]
CAM_NAMES = {"humanitarian": "Category (Model 2A)", "severity": "Damage severity (Model 2B)"}

st.set_page_config(page_title="DisasterLens", page_icon="🛰️", layout="wide")


def html_md(markup: str, where=st) -> None:
    """Render trusted HTML built by disasterlens.dashboard.theme."""
    where.markdown(markup, unsafe_allow_html=True)


# ----------------------------------------------------------------------------- cached helpers


@st.cache_resource(show_spinner="Loading the models (the first start downloads about 500 MB)...")
def get_client(url: str) -> ApiClient | LocalClient:
    """HTTP client for the API, or with backend 'local' the models in this process (shared by all sessions).
    Missing checkpoints and demo images are downloaded from the configured Hugging Face model repo."""
    if BACKEND != "local":
        return ApiClient(url, CFG.get("timeout_s"))
    lb = CFG["local_backend"]
    try:
        fetch_from_hub(lb["models_repo"], Path.cwd(), checkpoint_paths(load_yaml(lb["pipeline_config"])),
                       LANDING["demo_dir"])
    except Exception as e:
        raise ApiError(f"could not download the models from {lb['models_repo']} ({type(e).__name__}: {e})") from e
    return LocalClient(lb["pipeline_config"], device=os.environ.get("DISASTERLENS_DEVICE"))


@st.cache_data(show_spinner=False, max_entries=2000)
def thumb_uri(data: bytes, max_px: int, blur: bool) -> str:
    """Cached JPEG thumbnail as a data URI for a card's <img> (faces blurred when requested)."""
    jpg = thumbnail_bytes(data, max_px, blur, CFG["face_blur"], "JPEG", int(CFG["card_jpeg_quality"]))
    return data_uri(jpg, "image/jpeg")


@st.cache_data(show_spinner=False, max_entries=500)
def face_boxes(data: bytes) -> list[tuple[int, int, int, int]]:
    """Cached face boxes on the full-size image."""
    return detect_faces(open_image(data), CFG["face_blur"])


def shown(img, data: bytes, blur: bool):
    """Image for display: faces blurred (boxes found on the original, scaled to `img`)."""
    if not blur:
        return img
    orig = open_image(data)
    return blur_boxes(img, scale_boxes(face_boxes(data), orig.size, img.size), CFG["face_blur"])


# ----------------------------------------------------------------------------- state


def init_state() -> None:
    """Session keys: uploaded files by image_id, API results/summary, Grad-CAM cache."""
    for key, default in {"files": {}, "results": [], "summary": None, "cams": {}, "shown": {}}.items():
        st.session_state.setdefault(key, default)


def analyse(named_files: list[tuple[str, bytes]], client: ApiClient) -> None:
    """Send (filename, bytes) pairs to /predict/batch (chunked) and store results in the session."""
    names = unique_names([n for n, _ in named_files])
    files = [(n, d) for n, (_, d) in zip(names, named_files, strict=True)]
    panel = st.empty()
    html_md(scan_panel(len(files), SCAN_STAGES), panel)
    try:
        out = client.predict_batch(files, int(CFG.get("batch_chunk", 50)))
    finally:
        panel.empty()
    st.session_state.files = {Path(n).stem: (n, d) for n, d in files}
    st.session_state.results, st.session_state.summary = out["results"], out["summary"]
    st.session_state.cams = {}
    st.session_state.shown = {}  # paged lists start collapsed again


def run_analysis(named_files: list[tuple[str, bytes]], client: ApiClient) -> None:
    """Analyse, then rerun so the page switches to the results; show API errors in place."""
    try:
        analyse(named_files, client)
    except ApiError as e:
        st.error(str(e))
        return
    st.rerun()


def demo_files() -> list[tuple[str, bytes]]:
    """Images in the configured demo folder (empty when it does not exist, e.g. in a fresh clone)."""
    d = Path(LANDING["demo_dir"])
    if not d.is_dir():
        return []
    exts = {f".{t}" for t in IMAGE_TYPES}
    return [(p.name, p.read_bytes()) for p in sorted(d.iterdir()) if p.suffix.lower() in exts]


# ----------------------------------------------------------------------------- sections


def landing(client: ApiClient) -> None:
    """Landing page (no results yet): hero, upload card, how it works, features."""
    with st.container(key=LANDING_TOP_KEY):
        c = st.columns([8, 1.3], vertical_alignment="center")
        html_md(brand("DisasterLens"), c[0])
        c[1].toggle("Dark mode", key="dark")
    html_md(landing_hero(LANDING["headline"], LANDING["lead"]))
    with st.container(key=DROP_KEY):
        uploads = st.file_uploader("Drop disaster images here", accept_multiple_files=True, type=IMAGE_TYPES)
        demo = demo_files()
        b = st.columns(2)
        if uploads and b[0].button(f"Analyse {len(uploads)} image(s)", type="primary", width="stretch"):
            run_analysis([(u.name, u.getvalue()) for u in uploads], client)
        if demo and b[1].button(f"Try the {len(demo)} demo images", width="stretch"):
            run_analysis(demo, client)
    html_md(section_title("How it works", "Four steps from photo to priority") + steps_html(LANDING["steps"]))
    html_md(section_title("Built for responders", "What you get") + features_html(LANDING["features"]))
    html_md(f'<div class="dl-footnote">{html.escape(LANDING["footnote"])}</div>')


def back_to_start() -> None:
    """Button callback: forget the current analysis so the page shows the landing page again."""
    st.session_state.files, st.session_state.results, st.session_state.summary = {}, [], None
    st.session_state.cams, st.session_state.shown = {}, {}


def toolbar(pcfg: dict) -> dict:
    """Top bar (sticky): filters, face blur, dark mode and back to start; returns the filter values."""
    with st.container(key=TOOLBAR_KEY):
        c = st.columns([2.6, 2.6, 2.0, 1.3, 1.3, 1.6], gap="medium", vertical_alignment="bottom")
        cats = c[0].multiselect("Category", list(pcfg["category_weight"]), format_func=pretty,
                                placeholder="All categories")
        sevs = c[1].multiselect("Severity (damage images)", list(pcfg["severity_value"]),
                                format_func=pretty, placeholder="All severities")
        min_p = c[2].slider("Minimum priority", 0, 100, 0)
        blur = c[3].toggle("Blur faces", key="blur", help="OpenCV face detection, applied in the dashboard")
        c[4].toggle("Dark mode", key="dark")
        c[5].button("← Back to start", key="back_to_start", on_click=back_to_start, width="stretch",
                    help="Return to the landing page (the current results are cleared)")
    return {"categories": cats, "severities": sevs, "min_priority": min_p, "blur": blur}


def header(n_results: int) -> None:
    """Hero band: title and report line."""
    html_md(hero("DisasterLens", f"Field triage report · {n_results} image(s) analysed"))


def band_color(accent: str) -> str:
    """A band's accent: a theme status key (its colour) or 'primary'."""
    return BASE["primary"] if accent == "primary" else STATUS[accent]["color"]


def triage_card(r: dict, sev_cats: list[str], blur: bool, tab: str, index: int) -> None:
    """One card: photo with priority badge and status pills, category + confidence, details button."""
    name, data = st.session_state.files[r["image_id"]]
    status = row_status(r, sev_cats)
    critical = r["priority"] >= CRITICAL
    if is_informative(r):
        hum = r["humanitarian"]
        icon, title = ICONS.get(hum["label"], ""), pretty(hum["label"])
        bars = bar(hum["confidence"], "Category confidence")
        if status != "no_severity":  # a damage image: show 2B's confidence too
            bars += bar(r["severity"]["confidence"], "Severity confidence")
    else:
        icon, title = THEME["filtered_icon"], "Not informative"
        bars = bar(r["informative"]["confidence"], "Model 1 confidence")
    pills = "" if status == "no_severity" else pill(status, STATUS)
    if r["needs_review"]:
        pills += pill("needs_review", STATUS)
    with st.container(key=row_key(status, tab, index, critical, STAGGER_STEPS)):
        html_md(card_html(thumb_uri(data, int(CFG["thumb_px"]), blur), r["priority"], critical, pills,
                          icon, title, bars, name))
        if st.button("Details", key=f"det_{tab}_{index}", width="stretch"):
            detail_dialog(r["image_id"])


def card_grid(results: list[dict], sev_cats: list[str], blur: bool, tab: str, start: int = 0) -> None:
    """Cards in rows of `card_columns`; `start` keeps widget keys unique across groups."""
    n = int(CFG["card_columns"])
    for row in range(0, len(results), n):
        cols = st.columns(n, gap="medium")
        for j, r in enumerate(results[row:row + n]):
            with cols[j]:
                triage_card(r, sev_cats, blur, tab, start + row + j)


def _show_rows(tab: str, n: int) -> None:
    """Button callback: how many cards a paged list shows (runs before the re-run)."""
    st.session_state.shown[tab] = n


def triage_list(results: list[dict], sev_cats: list[str], blur: bool, tab: str, empty: str,
                page: int | None = None, banded: bool = False) -> None:
    """Cards in the given (priority) order, or a message when there are none.
    `banded` groups them under Critical / High / Routine headers (configs: priority_bands).
    With `page`, only the first `page` cards show, plus Show more / Show less buttons."""
    if not results:
        st.write(empty)
        return
    limit = visible_rows(len(results), st.session_state.shown.get(tab), page) if page else len(results)
    visible = results[:limit]
    if banded:
        totals = dict(group_by_band(results, BANDS))
        start = 0
        for i, rows in group_by_band(visible, BANDS):
            lo, hi = band_range(BANDS, i)
            html_md(band_header(BANDS[i]["label"], lo, hi, len(totals[i]), band_color(BANDS[i]["accent"])))
            card_grid(rows, sev_cats, blur, tab, start)
            start += len(rows)
    else:
        card_grid(visible, sev_cats, blur, tab)
    if not page or len(results) <= page:
        return
    remaining = len(results) - limit
    c = st.columns([2.2, 1.3, 1.3, 2.2], vertical_alignment="center")
    c[0].caption(f"Showing {limit} of {len(results)} images")
    if remaining:
        c[1].button(f"Show more ({min(page, remaining)})", key=f"more_{tab}", type="primary", width="stretch",
                    on_click=_show_rows, args=(tab, limit + page))
    if limit > page:
        c[2].button("Show less", key=f"less_{tab}", width="stretch", on_click=_show_rows, args=(tab, page))


def summary_tab(results: list[dict], summary: dict, severity_order: list[str]) -> None:
    """Counts by category / severity (labelled bars), the full results table and CSV export."""
    left, right = st.columns(2, gap="large")
    if summary["by_category"]:
        left.subheader("Images by category")
        html_md(count_bars(summary["by_category"]), left)
    if summary["by_severity"]:
        right.subheader("Infrastructure damage by severity")
        html_md(count_bars(summary["by_severity"], severity_order), right)
    df = results_frame(results)
    st.subheader("All results")
    st.dataframe(df, width="stretch", hide_index=True)
    st.download_button("Download results (CSV)", df.to_csv(index=False).encode("utf-8"),
                       file_name="disasterlens_results.csv", mime="text/csv")


def gradcam_view(r: dict, name: str, data: bytes, photo, client: ApiClient, blur: bool, key: str):
    """Photo, or (when toggled on) the photo blended with a Grad-CAM overlay at a chosen opacity."""
    image_id = r["image_id"]
    if not (r["humanitarian"] and st.toggle("Show Grad-CAM", key=f"cam_{key}_{image_id}")):
        return photo
    if image_id not in st.session_state.cams:
        with st.spinner("Computing Grad-CAM..."):
            try:
                st.session_state.cams[image_id] = client.predict(name, data, gradcam=True)["gradcam"] or {}
            except ApiError as e:
                st.error(str(e))
                return photo
    cams = st.session_state.cams[image_id]
    if not cams:
        st.caption("No Grad-CAM available for this image.")
        return photo
    heads = list(cams)
    head = heads[0] if len(heads) == 1 else st.radio(
        "Explain", heads, horizontal=True, format_func=lambda h: CAM_NAMES.get(h, pretty(h)),
        key=f"head_{key}_{image_id}")
    opacity = st.slider("Grad-CAM opacity", 0.0, 1.0, float(CFG.get("gradcam_opacity", 0.6)), 0.05,
                        key=f"op_{key}_{image_id}", help="0 = photo only, 1 = heatmap overlay only")
    return blend_overlay(photo, decode_b64_png(cams[head]), opacity)


def render_detail(image_id: str, client: ApiClient, blur: bool, key: str) -> None:
    """Large image with Grad-CAM controls on the left; priority, status and probabilities on the right."""
    r = next(x for x in st.session_state.results if x["image_id"] == image_id)
    name, data = st.session_state.files[image_id]
    photo = fit(open_image(data), int(CFG["detail_px"]))
    sev_cats = st.session_state.get("sev_cats", [])
    left, right = st.columns([3, 2])
    with left:
        img = gradcam_view(r, name, data, photo, client, blur, key)
        st.image(shown(img, data, blur), caption=name, width="stretch")
    with right:
        status = row_status(r, sev_cats)
        pills = "" if status == "no_severity" else pill(status, STATUS)
        if r["needs_review"]:
            pills += pill("needs_review", STATUS)
        html_md(priority_block(r["priority"], r["priority"] >= CRITICAL) + f"<div style='text-align:center'>{pills}</div>")
        st.subheader("Informative (Model 1)")
        html_md(bar(r["informative"]["confidence"], pretty(r["informative"]["label"]), strong=True))
        if r["needs_review"]:
            st.caption("Flagged for human review: at least one model is below its confidence threshold.")
        if r["humanitarian"]:
            st.subheader("Category (Model 2A)")
            html_md(prob_bars(r["humanitarian"]["probs"]))
        if r["severity"]:
            st.subheader("Damage severity (Model 2B)")
            html_md(prob_bars(r["severity"]["probs"]))
            st.caption(f"Severity score {r['severity']['score']:.2f} (0 = none, 1 = severe)")


@st.dialog("Image detail", width="large")
def detail_dialog(image_id: str) -> None:
    """Detail view as a modal (opened from a row)."""
    render_detail(image_id, get_client(API_URL), st.session_state.get("blur_faces", False), "dlg")


# ----------------------------------------------------------------------------- page


def api_down(err: Exception) -> None:
    """Explain how to start the API (or, with the local backend, why the models did not load); then stop."""
    st.title("DisasterLens")
    if BACKEND == "local":
        st.error(f"The models could not be loaded: {err}")
        st.caption("Reload the page to try again.")
        st.stop()
    st.error(f"The DisasterLens API is not reachable: {err}")
    st.markdown("Start it in another terminal from the project folder, then reload this page:")
    st.code(CFG["start_command"], language="powershell")
    st.caption(f"Expected at {API_URL} (set the API_URL environment variable to change it).")
    st.stop()


def main() -> None:
    """Landing page until images are analysed; then header, top bar, KPI strip and the result tabs."""
    html_md(theme_css(BASE, THEME, DARK) + particles_html(THEME["particles"]))
    init_state()
    client = get_client(API_URL)
    try:
        client.health()  # reachability check; shows the start-the-API page when it fails
        pcfg = client.priority_config()
    except ApiError as e:
        api_down(e)
        return
    results = st.session_state.results
    if not results:
        landing(client)
        return
    header(len(results))
    f = toolbar(pcfg)
    st.session_state.blur_faces = f["blur"]
    sev_cats = st.session_state.sev_cats = list(pcfg["severity_categories"])

    with st.expander("Upload new images"):
        uploads = st.file_uploader("Drop disaster images here", accept_multiple_files=True,
                                   type=IMAGE_TYPES, key="more_uploads")
        if uploads and st.button(f"Analyse {len(uploads)} image(s)", type="primary"):
            run_analysis([(u.name, u.getvalue()) for u in uploads], client)

    html_md(kpi_strip(funnel(results, sev_cats), STATUS, BASE["primary"]))
    board = filter_results(results, f["categories"], f["severities"], f["min_priority"],
                           show_non_informative=False, severity_categories=sev_cats)
    review = [r for r in results if r["needs_review"]]
    filtered = [r for r in results if not is_informative(r)]
    tabs = st.tabs([f"Triage board ({len(board)})", f"Review queue ({len(review)})",
                    f"Filtered out ({len(filtered)})", "Summary"])
    with tabs[0]:
        triage_list(board, sev_cats, f["blur"], "board", "No informative images match the filters.",
                    page=int(CFG["board_page_size"]), banded=True)
    with tabs[1]:
        st.caption("Low-confidence results that a person should check before acting on them "
                   "(sidebar filters do not apply here, so nothing is hidden from review).")
        triage_list(review, sev_cats, f["blur"], "queue", "Nothing to review.")
    with tabs[2]:
        st.caption("Images Model 1 judged not informative. They get priority 0; check here for misses.")
        triage_list(filtered, sev_cats, f["blur"], "filtered", "No images were filtered out.")
    with tabs[3]:
        severity_order = sorted(pcfg["severity_value"], key=lambda k: -pcfg["severity_value"][k])
        summary_tab(results, st.session_state.summary, severity_order)


if __name__ == "__main__":
    main()
