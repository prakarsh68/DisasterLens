"""Add MEDIC v1.0 images as extra TRAINING data, without leaking CrisisMMD dev/test images.

    python -m disasterlens.data.medic [--config configs/data.yaml]

For each task writes data/processed/combined/<task>.csv = the CrisisMMD processed CSV (unchanged,
`source=crisismmd`) + MEDIC rows (label mapped via configs/data.yaml; MEDIC train/dev -> "train",
MEDIC test -> "medic_test"). MEDIC rows are dropped when:
  * they come from an excluded source (MEDIC's own CrisisMMD copy), or
  * the image is an exact (md5) or near (dHash Hamming <= near_dup_max_hamming) duplicate of any
    CrisisMMD dev/test image of any task, or
  * the image cannot be read.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageFile

from disasterlens.utils.config import load_yaml
from disasterlens.utils.paths import remap_image_path

ImageFile.LOAD_TRUNCATED_IMAGES = True
_POPCOUNT = np.array([i.bit_count() for i in range(256)], dtype=np.uint8)


def dhash(img: Image.Image, size: int = 8) -> int:
    """64-bit difference hash: robust to resizing and re-compression."""
    g = np.asarray(img.convert("L").resize((size + 1, size), Image.BILINEAR), dtype=np.int16)
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    return int(sum(1 << i for i, b in enumerate(bits) if b))


def hash_file(path: str) -> tuple[str, str | None, str | None]:
    """(path, md5, dhash as 16 hex chars) of an image file; (path, None, None) if unreadable.

    The dhash is kept as text: a pandas column of 64-bit ints with missing values becomes float64
    and silently loses precision.
    """
    try:
        data = Path(path).read_bytes()
        with Image.open(Path(path)) as im:
            dh = dhash(im)
        return path, hashlib.md5(data, usedforsecurity=False).hexdigest(), f"{dh:016x}"
    except (OSError, ValueError, Image.DecompressionBombError):
        return path, None, None


def hash_files(paths: list[str], workers: int) -> pd.DataFrame:
    """md5 + dhash for many files (process pool; workers=0 runs inline)."""
    if workers <= 0:
        rows = [hash_file(p) for p in paths]
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            rows = list(ex.map(hash_file, paths, chunksize=64))
    return pd.DataFrame(rows, columns=["path", "md5", "dhash"])


def hex_to_uint64(values) -> np.ndarray:
    """Hex dhash strings -> uint64 array."""
    return np.array([int(v, 16) for v in values], dtype=np.uint64)


def min_hamming(query: np.ndarray, ref: np.ndarray, chunk: int = 512) -> np.ndarray:
    """For each uint64 hash in `query`, the smallest Hamming distance to any hash in `ref`."""
    if len(ref) == 0:
        return np.full(len(query), 64, dtype=np.int64)
    ref = ref.astype(np.uint64)
    out = np.empty(len(query), dtype=np.int64)
    for s in range(0, len(query), chunk):
        x = query[s:s + chunk].astype(np.uint64)[:, None] ^ ref[None, :]
        d = _POPCOUNT[x.view(np.uint8)].reshape(*x.shape, 8).sum(axis=2)
        out[s:s + chunk] = d.min(axis=1)
    return out


def read_medic(mcfg: dict) -> pd.DataFrame:
    """All MEDIC rows with `medic_split`, `source` and a unique `image_id`."""
    root = Path(mcfg["root"])
    frames = []
    for split, fname in mcfg["split_files"].items():
        d = pd.read_csv(root / fname, sep="\t", dtype=str, keep_default_na=False)
        frames.append(d.assign(medic_split=split))
    m = pd.concat(frames, ignore_index=True)
    if not m["image_path"].is_unique:
        raise ValueError("MEDIC image_path values are not unique")
    m["source"] = m["image_path"].str.split("/").str[1]
    m["image_id"] = "medic/" + m["image_path"].str.removeprefix("data/").str.rsplit(".", n=1).str[0]
    m["file"] = [str(root / p) for p in m["image_path"]]
    return m


def map_task(m: pd.DataFrame, tcfg: dict, label_ids: dict[str, int],
             split_map: dict[str, str]) -> pd.DataFrame:
    """MEDIC rows for one task in the processed-CSV schema. Unknown labels raise."""
    sub = m
    for col, allowed in (tcfg.get("require") or {}).items():
        sub = sub[sub[col].isin(allowed)]
    raw = sub[tcfg["label_column"]]
    unknown = sorted(set(raw) - set(tcfg["label_map"]))
    if unknown:
        raise ValueError(f"unknown MEDIC labels for {tcfg['label_column']}: {unknown}")
    label = raw.map(tcfg["label_map"])
    missing = sorted(set(label) - set(label_ids))
    if missing:
        raise ValueError(f"mapped labels {missing} not in the task label map {sorted(label_ids)}")
    return pd.DataFrame({
        "image_id": sub["image_id"], "image_path": sub["file"].str.replace("\\", "/"),
        "label": label, "label_id": label.map(label_ids).astype(int), "raw_label": raw,
        "event_name": sub["source"] + "/" + sub["event_name"],
        "split": sub["medic_split"].map(split_map), "text_label": np.nan, "labels_agree": np.nan,
        "label_conf": np.nan, "md5": sub["md5"], "dup_in_train": False, "source": "medic/" + sub["source"],
    })


def eval_hashes(cfg: dict, tasks: list[str], workers: int) -> pd.DataFrame:
    """md5 + dhash of every CrisisMMD dev/test image across `tasks`."""
    proc = Path(cfg["processed_dir"])
    frames = [pd.read_csv(proc / f"{t}.csv", dtype={"image_id": str}) for t in tasks]
    ev = pd.concat(frames)
    ev = ev[ev["split"].isin(["dev", "test"])].drop_duplicates("image_id")
    paths = [str(remap_image_path(p, cfg.get("image_root"))) for p in ev["image_path"]]
    return hash_files(paths, workers)


def build(cfg: dict) -> dict:
    """Run the whole MEDIC merge; returns summary stats (also written as markdown)."""
    mcfg = cfg["medic"]
    tasks = list(mcfg["tasks"])
    workers = int(mcfg.get("hash_workers", 4))
    m = read_medic(mcfg)
    stats: dict = {"medic_rows": len(m), "by_source": m["source"].value_counts().to_dict()}
    m = m[~m["source"].isin(mcfg.get("exclude_sources", []))].copy()
    stats["after_source_exclusion"] = len(m)

    h = hash_files(m["file"].tolist(), workers).set_index("path")
    m["md5"], m["dhash"] = m["file"].map(h["md5"]), m["file"].map(h["dhash"])
    stats["unreadable"] = int(m["md5"].isna().sum())
    m = m[m["md5"].notna()].copy()

    ev = eval_hashes(cfg, tasks, workers).dropna()
    dist = min_hamming(hex_to_uint64(m["dhash"]), hex_to_uint64(ev["dhash"]))
    exact = m["md5"].isin(set(ev["md5"]))
    thr = int(mcfg.get("near_dup_max_hamming", 4))
    stats["eval_images_checked"] = len(ev)
    stats["exact_dup_of_eval"] = int(exact.sum())
    stats["near_dup_of_eval_by_threshold"] = {t: int((dist <= t).sum()) for t in (0, 2, 4, 6, 8, 10)}
    drop = exact.to_numpy() | (dist <= thr)
    stats["dropped_as_eval_duplicates"] = int(drop.sum())
    m = m[~drop]

    out_dir = Path(mcfg["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    stats["tasks"] = {}
    for task, tcfg in mcfg["tasks"].items():
        ids = json.loads((Path(cfg["label_map_dir"]) / f"{task}.json").read_text())["label_to_id"]
        extra = map_task(m, tcfg, ids, mcfg["split_map"])
        base = pd.read_csv(Path(cfg["processed_dir"]) / f"{task}.csv", dtype={"image_id": str})
        combined = pd.concat([base.assign(source="crisismmd"), extra], ignore_index=True)
        if not combined["image_id"].is_unique:
            raise ValueError(f"{task}: duplicate image_id after merge")
        combined.to_csv(out_dir / f"{task}.csv", index=False)
        stats["tasks"][task] = {
            "crisismmd": pd.crosstab(base["label"], base["split"]).to_dict(),
            "medic": pd.crosstab(extra["label"], extra["split"]).to_dict(),
        }
    Path(mcfg["summary"]).write_text(summary_markdown(stats, thr), encoding="utf-8")
    return stats


def summary_markdown(stats: dict, thr: int) -> str:
    """Markdown report of the merge (generated; no hand-typed numbers)."""
    s = ["# MEDIC merge summary (generated by disasterlens.data.medic)", "",
         f"MEDIC rows: {stats['medic_rows']} · by source: {stats['by_source']}", "",
         (f"After excluding MEDIC's CrisisMMD copy: {stats['after_source_exclusion']} · "
          f"unreadable: {stats['unreadable']}"), "",
         (f"Leakage check against {stats['eval_images_checked']} CrisisMMD dev/test images: "
          f"exact md5 duplicates {stats['exact_dup_of_eval']}; dHash near-duplicates by max "
          f"Hamming distance {stats['near_dup_of_eval_by_threshold']}; dropped (md5 or distance "
          f"<= {thr}): **{stats['dropped_as_eval_duplicates']}**"), ""]
    for task, t in stats["tasks"].items():
        s += [f"## {task}", "", "| label | " + " | ".join(f"CrisisMMD {k}" for k in t["crisismmd"])
              + " | " + " | ".join(f"MEDIC {k}" for k in t["medic"]) + " |",
              "|---|" + "---|" * (len(t["crisismmd"]) + len(t["medic"]))]
        labels = sorted({lab for d in (*t["crisismmd"].values(), *t["medic"].values()) for lab in d})
        for lab in labels:
            vals = [str(d.get(lab, 0)) for d in (*t["crisismmd"].values(), *t["medic"].values())]
            s.append(f"| {lab} | " + " | ".join(vals) + " |")
        s.append("")
    return "\n".join(s)


def main() -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description="Merge MEDIC into the training CSVs.")
    ap.add_argument("--config", default="configs/data.yaml")
    a = ap.parse_args()
    stats = build(load_yaml(a.config))
    print(json.dumps({k: v for k, v in stats.items() if k != "tasks"}, indent=1, default=str))


if __name__ == "__main__":
    main()
