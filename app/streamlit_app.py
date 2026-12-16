"""DisasterLens triage dashboard (M6).

    streamlit run app/streamlit_app.py

Talks to the FastAPI backend over HTTP (env API_URL, default from configs/dashboard.yaml).
Start the API first: uvicorn disasterlens.api.main:app --port 8000
"""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import streamlit as st

from disasterlens.dashboard.client import ApiClient, ApiError, unique_names
from disasterlens.dashboard.views import (
    blur_boxes,
    decode_b64_png,
    detect_faces,
    filter_results,
    fit,
    funnel,
    open_image,
    pretty,
    priority_color,
    results_frame,
    scale_boxes,
    severity_color,
    severity_label,
    thumbnail_bytes,
)
from disasterlens.utils.config import load_yaml

CFG = load_yaml(os.environ.get("DASHBOARD_CONFIG", "configs/dashboard.yaml"))
API_URL = os.environ.get("API_URL", CFG["api_url"])

st.set_page_config(page_title="DisasterLens", page_icon="🛰️", layout="wide")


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


def badge(text: str, color: str) -> str:
    """Small coloured HTML pill."""
    return (f"<span style='background:{color};color:white;padding:2px 8px;border-radius:10px;"
            f"font-size:0.85em;font-weight:600'>{text}</span>")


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
    show_non = sb.checkbox("Show non-informative images", value=True)
    sb.header("Privacy")
    blur = sb.checkbox("Blur faces", value=False, help="OpenCV face detection, applied in the dashboard")
    return {"categories": cats, "severities": sevs, "min_priority": min_p,
            "show_non_informative": show_non, "blur": blur}


def summary_bar(results: list[dict], summary: dict, sev_cats: list[str]) -> None:
    """Funnel metrics and category / severity counts."""
    f = funnel(results, sev_cats)
    st.markdown(f"#### {f['uploaded']} uploaded → {f['informative']} informative → {f['severe']} severe")
    c = st.columns(4)
    c[0].metric("Uploaded", f["uploaded"])
    c[1].metric("Informative", f["informative"])
    c[2].metric("Severe damage", f["severe"])
    c[3].metric("Needs review", f["needs_review"])
    left, right = st.columns(2)
    if summary["by_category"]:
        left.caption("By category")
        left.bar_chart(pd.Series({pretty(k): v for k, v in summary["by_category"].items()}),
                       horizontal=True)
    if summary["by_severity"]:
        right.caption("By severity (infrastructure damage)")
        right.bar_chart(pd.Series({pretty(k): v for k, v in summary["by_severity"].items()}),
                        horizontal=True)


def card(r: dict, sev_cats: list[str], blur: bool, key: str) -> None:
    """One triage card: thumbnail, priority badge, severity tag, category and confidences."""
    name, data = st.session_state.files[r["image_id"]]
    with st.container(border=True):
        st.image(thumb(data, int(CFG["thumb_px"]), blur), width="stretch")
        sev = severity_label(r, sev_cats)
        tags = badge(f"P {r['priority']}", priority_color(r["priority"], CFG["priority_bands"]))
        if sev:
            tags += " " + badge(pretty(sev), severity_color(sev, CFG["severity_colors"],
                                                             CFG["no_severity_color"]))
        if r["needs_review"]:
            tags += " " + badge("review", "#6f42c1")
        st.markdown(tags, unsafe_allow_html=True)
        if r["humanitarian"]:
            st.markdown(f"**{pretty(r['humanitarian']['label'])}** "
                        f"({r['humanitarian']['confidence']:.0%})")
            st.caption(f"informative {r['informative']['confidence']:.0%}"
                       + (f" · severity {r['severity']['confidence']:.0%}" if sev else ""))
        else:
            st.caption(f"not informative ({r['informative']['confidence']:.0%})")
        st.caption(name)
        if st.button("Details", key=f"det_{key}_{r['image_id']}"):
            detail_dialog(r["image_id"])


def grid(results: list[dict], sev_cats: list[str], blur: bool, key: str) -> None:
    """Cards in `card_columns` columns, in the given (priority) order."""
    n = int(CFG.get("card_columns", 3))
    for i in range(0, len(results), n):
        cols = st.columns(n)
        for col, r in zip(cols, results[i:i + n], strict=False):
            with col:
                card(r, sev_cats, blur, key)


def prob_bars(probs: dict[str, float]) -> None:
    """Class probabilities as labelled progress bars, highest first."""
    for k, v in sorted(probs.items(), key=lambda kv: -kv[1]):
        st.progress(float(v), text=f"{pretty(k)}: {v:.1%}")


def render_detail(image_id: str, client: ApiClient, blur: bool, key: str) -> None:
    """Large image, probabilities and an on-demand Grad-CAM toggle."""
    r = next(x for x in st.session_state.results if x["image_id"] == image_id)
    name, data = st.session_state.files[image_id]
    img = fit(open_image(data), int(CFG["detail_px"]))
    left, right = st.columns([3, 2])
    left.image(shown(img, data, blur), caption=name, width="stretch")
    with right:
        st.markdown(badge(f"Priority {r['priority']}", priority_color(r["priority"], CFG["priority_bands"])),
                    unsafe_allow_html=True)
        st.write(f"Informative: **{pretty(r['informative']['label'])}** "
                 f"({r['informative']['confidence']:.1%})")
        if r["needs_review"]:
            st.warning("Flagged for human review (low confidence).")
        if r["humanitarian"]:
            st.subheader("Category")
            prob_bars(r["humanitarian"]["probs"])
        if r["severity"]:
            st.subheader("Damage severity")
            prob_bars(r["severity"]["probs"])
            st.caption(f"Severity score {r['severity']['score']:.2f} (0 = none, 1 = severe)")
    if r["humanitarian"] and st.toggle("Show Grad-CAM", key=f"cam_{key}_{image_id}"):
        if image_id not in st.session_state.cams:
            with st.spinner("Computing Grad-CAM..."):
                try:
                    st.session_state.cams[image_id] = client.predict(name, data, gradcam=True)["gradcam"]
                except ApiError as e:
                    st.error(str(e))
                    return
        cams = st.session_state.cams[image_id] or {}
        cols = st.columns(max(1, len(cams)))
        for col, (head, b64) in zip(cols, cams.items(), strict=False):
            overlay = decode_b64_png(b64)
            col.image(shown(overlay, data, blur), caption=f"Grad-CAM: {head}", width="stretch")


@st.dialog("Image detail", width="large")
def detail_dialog(image_id: str) -> None:
    """Detail view as a modal (opened from a card)."""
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
    """Page layout: upload, summary, triage board, review queue, detail, export."""
    init_state()
    client = get_client(API_URL)
    try:
        health, pcfg = client.health(), client.priority_config()
    except ApiError as e:
        api_down(e)
        return
    f = sidebar(health, pcfg)
    st.session_state.blur_faces = f["blur"]
    sev_cats = list(pcfg["severity_categories"])

    st.title("Disaster image triage")
    uploads = st.file_uploader("Drop disaster images here", accept_multiple_files=True,
                               type=["jpg", "jpeg", "png", "webp", "bmp", "gif"])
    if uploads and st.button(f"Analyse {len(uploads)} image(s)", type="primary"):
        try:
            analyse(uploads, client)
        except ApiError as e:
            st.error(str(e))

    results = st.session_state.results
    if not results:
        st.info("Upload images and press Analyse. Results are ranked by priority (0-100).")
        return
    summary_bar(results, st.session_state.summary, sev_cats)
    view = filter_results(results, f["categories"], f["severities"], f["min_priority"],
                          f["show_non_informative"], sev_cats)
    informative = [r for r in view if r["humanitarian"]]
    others = [r for r in view if not r["humanitarian"]]
    review = [r for r in results if r["needs_review"]]

    board, queue, detail, export = st.tabs(
        [f"Triage board ({len(informative)})", f"Review queue ({len(review)})", "Detail", "Export"])
    with board:
        if not informative:
            st.write("No informative images match the filters.")
        grid(informative, sev_cats, f["blur"], "board")
        if others:
            with st.expander(f"Not informative ({len(others)})"):
                grid(others, sev_cats, f["blur"], "other")
    with queue:
        st.caption("Low-confidence results that a person should check before acting on them.")
        if review:
            grid(review, sev_cats, f["blur"], "queue")
        else:
            st.write("Nothing to review.")
    with detail:
        ids = [r["image_id"] for r in results]
        chosen = st.selectbox("Image", ids, format_func=lambda i: st.session_state.files[i][0])
        if chosen:
            render_detail(chosen, client, f["blur"], "tab")
    with export:
        df = results_frame(results)
        st.dataframe(df, width="stretch", hide_index=True)
        st.download_button("Download results (CSV)", df.to_csv(index=False).encode("utf-8"),
                           file_name="disasterlens_results.csv", mime="text/csv")


if __name__ == "__main__":
    main()
