"""HTTP client for the DisasterLens API, used by the Streamlit dashboard."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from pathlib import Path

import requests

SUMMARY_COUNTS = ("total", "informative", "not_informative", "needs_review")
SUMMARY_DICTS = ("by_category", "by_severity")


class ApiError(RuntimeError):
    """API unreachable or returned an error; the message is shown to the user."""


def unique_names(names: Sequence[str]) -> list[str]:
    """Make file names unique by stem (the API uses the stem as image_id): a.jpg, a.png -> a, a__2."""
    seen: Counter[str] = Counter()
    out = []
    for name in names:
        p = Path(name or "image")
        seen[p.stem] += 1
        out.append(name if seen[p.stem] == 1 else f"{p.stem}__{seen[p.stem]}{p.suffix}")
    return out


def merge_summaries(summaries: Sequence[dict]) -> dict:
    """Add up batch summaries from several chunked /predict/batch calls."""
    out: dict = {k: 0 for k in SUMMARY_COUNTS} | {k: {} for k in SUMMARY_DICTS}
    for s in summaries:
        for k in SUMMARY_COUNTS:
            out[k] += int(s.get(k, 0))
        for k in SUMMARY_DICTS:
            out[k] = dict(Counter(out[k]) + Counter(s.get(k, {})))
    return out


class ApiClient:
    """Thin wrapper around the four API endpoints with clear error messages."""

    def __init__(self, base_url: str, timeouts: dict | None = None,
                 session: requests.Session | None = None) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeouts = {"health": 5, "batch": 600, "predict": 120, **(timeouts or {})}
        self.session = session or requests.Session()

    def _call(self, method: str, path: str, timeout: float, **kw) -> dict:
        url = f"{self.base_url}{path}"
        try:
            r = self.session.request(method, url, timeout=timeout, **kw)
        except requests.RequestException as e:
            raise ApiError(f"cannot reach the API at {self.base_url} ({type(e).__name__})") from e
        if r.status_code != 200:
            try:
                detail = r.json().get("detail", r.text)
            except ValueError:
                detail = r.text
            raise ApiError(f"{path} returned {r.status_code}: {detail}")
        return r.json()

    def health(self) -> dict:
        """GET /health."""
        return self._call("GET", "/health", self.timeouts["health"])

    def priority_config(self) -> dict:
        """GET /config/priority."""
        return self._call("GET", "/config/priority", self.timeouts["health"])

    def predict(self, name: str, data: bytes, gradcam: bool = True) -> dict:
        """POST /predict for one image."""
        return self._call("POST", "/predict", self.timeouts["predict"],
                          params={"gradcam": str(gradcam).lower()}, files={"file": (name, data)})

    def predict_batch(self, files: Sequence[tuple[str, bytes]], chunk: int = 50) -> dict:
        """POST /predict/batch in chunks of `chunk`; merged results sorted by priority."""
        results, summaries = [], []
        for i in range(0, len(files), chunk):
            part = [("files", (n, d)) for n, d in files[i:i + chunk]]
            r = self._call("POST", "/predict/batch", self.timeouts["batch"], files=part)
            results += r["results"]
            summaries.append(r["summary"])
        results.sort(key=lambda x: -x["priority"])
        return {"results": results, "summary": merge_summaries(summaries)}
