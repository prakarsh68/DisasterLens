"""DisasterLens triage dashboard (M6), light "field report" theme.

    streamlit run app/streamlit_app.py

Talks to the FastAPI backend over HTTP (env API_URL, default from configs/dashboard.yaml).
Start the API first: uvicorn disasterlens.api.main:app --port 8000
Base colours: .streamlit/config.toml; all other colours: configs/dashboard.yaml -> theme.
"""

from __future__ import annotations

import html
import os
from pathlib import Path

import streamlit as st

from disasterlens.dashboard.client import ApiClient, ApiError, unique_names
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
    theme_css,
)
from disasterlens.dashboard.views import (
    blur_boxes,
    decode_b64_png,
    detect_faces,
    filter_results,
    fit,
    funnel,
    is_informative,
    open_image,
    pretty,
    results_frame,
    scale_boxes,
    thumbnail_bytes,
)
from disasterlens.utils.config import load_yaml

CFG = load_yaml(os.environ.get("DASHBOARD_CONFIG", "configs/dashboard.yaml"))
API_URL = os.environ.get("API_URL", CFG["api_url"])

# Colours, defined once: base from .streamlit/config.toml, the rest from configs/dashboard.yaml.
THEME = CFG["theme"]
STATUS = THEME["status"]
ICONS = THEME["category_icons"]
BASE = {"primary": st.get_option("theme.primaryColor"),
        "background": st.get_option("theme.backgroundColor"),
        "surface": st.get_option("theme.secondaryBackgroundColor"),
        "text": st.get_option("theme.textColor")}
CAM_NAMES = {"humanitarian": "Category (Model 2A)", "severity": "Damage severity (Model 2B)"}

st.set_page_config(page_title="DisasterLens", page_icon="🛰️", layout="wide")


def html_md(markup: str, where=st) -> None:
    """Render trusted HTML built by disasterlens.dashboard.theme."""
    where.markdown(markup, unsafe_allow_html=True)


# ----------------------------------------------------------------------------- cached helpers


@st.cache_resource
def get_client(url: str) -> ApiClient:
    """One HTTP client (connection pool) per API URL."""
    return ApiClient(url, CFG.get("timeout_s"))


@st.cache_data(show_spinner=False, max_entries=2000)
def thumb(data: bytes, max_px: int, blur: bool) -> bytes:
    """Cached thumbnail PNG (faces blurred when requested)."""
    return thumbnail_bytes(data, max_px, blur, CFG["face_blur"])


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
    for key, default in {"files": {}, "results": [], "summary": None, "cams": {}}.items():
        st.session_state.setdefault(key, default)


def analyse(uploads, client: ApiClient) -> None:
    """Send uploads to /predict/batch (chunked) and store results in the session."""
    names = unique_names([u.name for u in uploads])
    files = [(n, u.getvalue()) for n, u in zip(names, uploads, strict=True)]
    with st.spinner(f"Analysing {len(files)} image(s)..."):
        out = client.predict_batch(files, int(CFG.get("batch_chunk", 50)))
    st.session_state.files = {Path(n).stem: (n, d) for n, d in files}
    st.session_state.results, st.session_state.summary = out["results"], out["summary"]
    st.session_state.cams = {}


# ----------------------------------------------------------------------------- sections


def sidebar(health: dict, pcfg: dict) -> dict:
    """API status, filters and privacy options; returns the chosen filter values."""
    sb = st.sidebar
    sb.title("DisasterLens")
    sb.caption(f"API {API_URL} · device **{health['device']}**")
    with sb.expander("Loaded models"):
        for k, v in health["models"].items():
            st.write(f"**{k}**: `{v}`")
    sb.header("Filters")
    cats = sb.multiselect("Category", list(pcfg["category_weight"]), format_func=pretty,
                          placeholder="All categories")
    sevs = sb.multiselect("Severity (damage images)", list(pcfg["severity_value"]), format_func=pretty,
                          placeholder="All severities")
    min_p = sb.slider("Minimum priority", 0, 100, 0)
    sb.header("Privacy")
    blur = sb.checkbox("Blur faces", value=False, help="OpenCV face detection, applied in the dashboard")
    return {"categories": cats, "severities": sevs, "min_priority": min_p, "blur": blur}


def header(n_results: int, device: str) -> None:
    """Report-style title line."""
    sub = f"Field triage report · {n_results} image(s) analysed · models on {device}"
    html_md(f'<div class="dl-header"><div class="dl-title">DisasterLens</div>'
            f'<div class="dl-sub">{html.escape(sub)}</div></div>')


def triage_row(r: dict, sev_cats: list[str], blur: bool, tab: str, index: int) -> None:
    """One row: priority, thumbnail, category + confidence, status pills, details button."""
    name, data = st.session_state.files[r["image_id"]]
    status = row_status(r, sev_cats)
    with st.container(key=row_key(status, tab, index)):
        c = st.columns([0.8, 1.3, 3.6, 1.9], vertical_alignment="center")
        html_md(priority_block(r["priority"]), c[0])
        c[1].image(thumb(data, int(CFG["thumb_px"]), blur), width="stretch")
        if is_informative(r):
            hum = r["humanitarian"]
            text = (f'<div class="dl-cat">{ICONS.get(hum["label"], "")} {html.escape(pretty(hum["label"]))}</div>'
                    + bar(hum["confidence"], "Category confidence"))
            if status != "no_severity":  # a damage image: show 2B's confidence too
                text += bar(r["severity"]["confidence"], "Severity confidence")
        else:
            text = (f'<div class="dl-cat">{THEME["filtered_icon"]} Not informative</div>'
                    + bar(r["informative"]["confidence"], "Model 1 confidence (not informative)"))
        html_md(text + f'<div class="dl-muted">{html.escape(name)}</div>', c[2])
        pills = "" if status == "no_severity" else pill(status, STATUS)
        if r["needs_review"]:
            pills += pill("needs_review", STATUS)
        with c[3]:
            if pills:
                html_md(pills)
            if st.button("Details", key=f"det_{tab}_{index}"):
                detail_dialog(r["image_id"])


def triage_list(results: list[dict], sev_cats: list[str], blur: bool, tab: str, empty: str) -> None:
    """Rows in the given (priority) order, or a message when there are none."""
    if not results:
        st.write(empty)
    for i, r in enumerate(results):
        triage_row(r, sev_cats, blur, tab, i)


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
        html_md(priority_block(r["priority"]) + f"<div style='text-align:center'>{pills}</div>")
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
    """Explain how to start the API, then stop the script."""
    st.title("DisasterLens")
    st.error(f"The DisasterLens API is not reachable: {err}")
    st.markdown("Start it in another terminal from the project folder, then reload this page:")
    st.code(CFG["start_command"], language="powershell")
    st.caption(f"Expected at {API_URL} (set the API_URL environment variable to change it).")
    st.stop()


def main() -> None:
    """Page layout: header, upload, KPI strip, then tabs (board, review, filtered out, summary)."""
    html_md(theme_css(BASE, THEME))
    init_state()
    client = get_client(API_URL)
    try:
        health, pcfg = client.health(), client.priority_config()
    except ApiError as e:
        api_down(e)
        return
    f = sidebar(health, pcfg)
    st.session_state.blur_faces = f["blur"]
    sev_cats = st.session_state.sev_cats = list(pcfg["severity_categories"])

    results = st.session_state.results
    header(len(results), health["device"])
    uploads = st.file_uploader("Drop disaster images here", accept_multiple_files=True,
                               type=["jpg", "jpeg", "png", "webp", "bmp", "gif"])
    if uploads and st.button(f"Analyse {len(uploads)} image(s)", type="primary"):
        try:
            analyse(uploads, client)
            st.rerun()
        except ApiError as e:
            st.error(str(e))
    if not results:
        st.info("Upload images and press Analyse. Results are ranked by priority (0-100).")
        return

    html_md(kpi_strip(funnel(results, sev_cats), STATUS, BASE["primary"]))
    board = filter_results(results, f["categories"], f["severities"], f["min_priority"],
                           show_non_informative=False, severity_categories=sev_cats)
    review = [r for r in results if r["needs_review"]]
    filtered = [r for r in results if not is_informative(r)]
    tabs = st.tabs([f"Triage board ({len(board)})", f"Review queue ({len(review)})",
                    f"Filtered out ({len(filtered)})", "Summary"])
    with tabs[0]:
        triage_list(board, sev_cats, f["blur"], "board", "No informative images match the filters.")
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
