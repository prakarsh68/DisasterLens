"""M1 step 2: build clean per-task CSVs and label maps from the raw CrisisMMD files.

Run from the repository root (after inspect_data):
    python -m disasterlens.data.prepare
    python -m disasterlens.data.prepare --verify-images   # also open every image (slower)

Outputs (git-ignored):
    data/processed/<task>.csv            columns: image_id, image_path, label, label_id, raw_label,
                                         event_name, split
    data/processed/label_maps/<task>.json   {"labels": [...], "label_to_id": {...}}
    reports/prepare_summary.md
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from PIL import Image
from tqdm import tqdm

from disasterlens.data.io import (
    SPLITS,
    find_split_file,
    image_path_column,
    load_config,
    load_records,
    normalize_label,
    resolve_image,
)


def load_task(root: Path, source: str) -> pd.DataFrame:
    """Load all splits of one task folder into one DataFrame with a `split` column."""
    frames = []
    for split in SPLITS:
        f = find_split_file(root, source, split)
        if f is None:
            raise FileNotFoundError(f"Missing {source}/{split}.json under {root}")
        df = load_records(f)
        df["split"] = split
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def informative_ids(root: Path, cfg: dict) -> set[str]:
    """image_ids labelled informative in the informative task (after label mapping)."""
    inf_cfg = cfg["tasks"]["informative"]
    df = load_task(root, inf_cfg["source"])
    df["label_norm"] = df["label"].map(normalize_label)
    mapped = df["label_norm"].map(inf_cfg["label_map"])
    return set(df.loc[mapped == "informative", "image_id"].astype(str))


def is_readable(path: Path) -> bool:
    """True if PIL can open and verify the image."""
    try:
        with Image.open(path) as im:
            im.verify()
        return True
    except Exception:  # noqa: BLE001
        return False


def prepare_task(name: str, tcfg: dict, root: Path, cfg: dict, verify: bool) -> tuple[pd.DataFrame, dict]:
    """Return the clean table for one task and a dict of drop counts."""
    df = load_task(root, tcfg["source"])
    stats = {"rows_raw": len(df)}

    col = image_path_column(df)
    if col is None:
        raise ValueError(f"{name}: no image path column found (columns: {list(df.columns)})")

    df["raw_label"] = df["label"].map(normalize_label)
    label_map = {normalize_label(k): v for k, v in tcfg["label_map"].items()}

    unknown = sorted(set(df["raw_label"].dropna()) - set(label_map))
    if unknown:
        raise ValueError(
            f"{name}: labels in the data that are not in configs/data.yaml label_map: {unknown}. "
            "Check reports/data_profile.md and update the config (no silent dropping)."
        )

    df["label"] = df["raw_label"].map(label_map)
    before = len(df)
    df = df.dropna(subset=["label"])
    stats["dropped_missing_label"] = before - len(df)

    if tcfg.get("require_informative"):
        keep = informative_ids(root, cfg)
        before = len(df)
        df = df[df["image_id"].astype(str).isin(keep)]
        stats["dropped_not_informative"] = before - len(df)

    df["image_path"] = [resolve_image(root, p).as_posix() for p in df[col].astype(str)]
    exists = df["image_path"].map(lambda p: Path(p).exists())
    stats["dropped_missing_file"] = int((~exists).sum())
    df = df[exists]

    if verify:
        ok = [is_readable(Path(p)) for p in tqdm(df["image_path"], desc=f"verify {name}")]
        stats["dropped_unreadable"] = int(len(ok) - sum(ok))
        df = df[ok]

    before = len(df)
    df = df.drop_duplicates(subset=["image_id", "split"])
    stats["dropped_duplicates"] = before - len(df)

    # Leakage: an image must not appear in more than one split.
    per_id = df.groupby("image_id")["split"].nunique()
    leaked = per_id[per_id > 1].index
    stats["leaked_ids"] = len(leaked)
    if len(leaked):
        raise ValueError(f"{name}: {len(leaked)} image_ids appear in more than one split, e.g. "
                         f"{list(leaked[:5])}. Do not continue until this is resolved.")

    # Stable ids from the config (not from whatever happens to be in the data).
    labels = sorted(set(label_map.values()))
    absent = sorted(set(labels) - set(df["label"]))
    if absent:
        print(f"WARNING {name}: configured classes with no rows after cleaning: {absent}")
    label_to_id = {lab: i for i, lab in enumerate(labels)}
    df["label_id"] = df["label"].map(label_to_id)
    if "event_name" not in df.columns:
        df["event_name"] = "unknown"

    out = df[["image_id", "image_path", "label", "label_id", "raw_label", "event_name", "split"]]
    stats["rows_clean"] = len(out)
    stats["label_map"] = {"labels": labels, "label_to_id": label_to_id}
    return out.reset_index(drop=True), stats


def summary_md(results: dict[str, tuple[pd.DataFrame, dict]]) -> str:
    """Markdown summary with per-split class counts."""
    md = ["# Prepare summary", ""]
    for name, (df, st) in results.items():
        md += [f"## `{name}`", "",
               "Rows: " + ", ".join(f"{k}={v}" for k, v in st.items() if k != "label_map"), ""]
        tab = pd.crosstab(df["label"], df["split"]).reindex(columns=list(SPLITS), fill_value=0)
        tab["total"] = tab.sum(axis=1)
        md += ["| label | " + " | ".join(tab.columns) + " |",
               "|---|" + "---:|" * len(tab.columns)]
        for lab, row in tab.iterrows():
            md.append(f"| `{lab}` | " + " | ".join(str(int(v)) for v in row) + " |")
        md.append("")
    return "\n".join(md)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--verify-images", action="store_true", help="open every image with PIL")
    ap.add_argument("--summary", default="reports/prepare_summary.md")
    args = ap.parse_args()

    cfg = load_config(args.config)
    root = Path(cfg["raw_root"])
    out_dir = Path(cfg["processed_dir"])
    map_dir = Path(cfg["label_map_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    map_dir.mkdir(parents=True, exist_ok=True)

    results = {}
    for name, tcfg in cfg["tasks"].items():
        df, st = prepare_task(name, tcfg, root, cfg, args.verify_images)
        df.to_csv(out_dir / f"{name}.csv", index=False)
        (map_dir / f"{name}.json").write_text(json.dumps(st["label_map"], indent=2), encoding="utf-8")
        results[name] = (df, st)
        counts = df["split"].value_counts().reindex(list(SPLITS), fill_value=0).to_dict()
        print(f"{name:13s} clean rows={len(df)} {counts} labels={st['label_map']['labels']}")

    Path(args.summary).parent.mkdir(parents=True, exist_ok=True)
    Path(args.summary).write_text(summary_md(results), encoding="utf-8")
    print(f"Wrote CSVs to {out_dir}/, label maps to {map_dir}/, summary to {args.summary}")


if __name__ == "__main__":
    main()
