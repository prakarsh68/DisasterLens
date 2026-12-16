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
import hashlib
import json
from functools import lru_cache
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


@lru_cache(maxsize=4)
def _read_annotations(folder: str, pattern: str) -> pd.DataFrame:
    """All per-event annotation TSVs, indexed by image_id (cached; do not mutate)."""
    files = sorted(Path(folder).glob(pattern))
    if not files:
        raise FileNotFoundError(f"No annotation files {pattern!r} in {folder}")
    ann = pd.concat([pd.read_csv(f, sep="\t", dtype=str) for f in files], ignore_index=True)
    dup = ann["image_id"].duplicated()
    if dup.any():
        raise ValueError(f"Duplicate image_ids in annotations: {list(ann.loc[dup, 'image_id'][:5])}")
    return ann.set_index("image_id")


def load_annotations(root: Path, cfg: dict) -> pd.DataFrame | None:
    """Per-image annotation table from `annotations` in the config, or None if not configured."""
    acfg = cfg.get("annotations")
    if not acfg:
        return None
    return _read_annotations(str(root / acfg["dir"]), acfg.get("pattern", "*.tsv"))


def apply_label_source(df: pd.DataFrame, tcfg: dict, ann: pd.DataFrame | None) -> pd.DataFrame:
    """Replace the HF `label` with `tcfg.label_column` from the annotations (if configured).

    The HF label mixes text and image annotations; an image model must learn the image one.
    Also adds `text_label_src` from `tcfg.text_label_column` for agreed-subset metrics.
    Rows without an annotation get NaN (counted and dropped by the caller, never guessed).
    """
    out = df.copy()
    col = tcfg.get("label_column")
    if col:
        if ann is None:
            raise ValueError(f"label_column={col!r} needs an `annotations` section in the config")
        out["hf_label"] = out["label"]
        out["label"] = out["image_id"].astype(str).map(ann[col])
    ccol = tcfg.get("label_conf_column")
    out["label_conf"] = out["image_id"].astype(str).map(ann[ccol]).astype(float) \
        if ccol and ann is not None else None
    tcol = tcfg.get("text_label_column")
    out["text_label_src"] = out["image_id"].astype(str).map(ann[tcol]) if tcol and ann is not None \
        else None
    return out


def informative_ids(root: Path, cfg: dict) -> set[str]:
    """image_ids labelled informative in the informative task (same label source as that task)."""
    inf_cfg = cfg["tasks"]["informative"]
    df = apply_label_source(load_task(root, inf_cfg["source"]), inf_cfg, load_annotations(root, cfg))
    mapped = df["label"].map(normalize_label).map(inf_cfg["label_map"])
    return set(df.loc[mapped == "informative", "image_id"].astype(str))


def file_md5(path: str | Path) -> str:
    """MD5 of a file's bytes (exact-duplicate detection)."""
    return hashlib.md5(Path(path).read_bytes(), usedforsecurity=False).hexdigest()


def flag_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Add `md5` and `dup_in_train` (non-train row whose exact file also appears in train)."""
    out = df.copy()
    out["md5"] = [file_md5(p) for p in out["image_path"]]
    train_md5 = set(out.loc[out["split"] == "train", "md5"])
    out["dup_in_train"] = (out["split"] != "train") & out["md5"].isin(train_md5)
    return out


def check_known(name: str, raw: pd.Series, label_map: dict) -> None:
    """Raise if any non-null normalised label is missing from the config label_map."""
    unknown = sorted(set(raw.dropna()) - set(label_map))
    if unknown:
        raise ValueError(
            f"{name}: labels in the data that are not in configs/data.yaml label_map: {unknown}. "
            "Check reports/data_profile.md and update the config (no silent dropping)."
        )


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

    df = apply_label_source(df, tcfg, load_annotations(root, cfg))
    if tcfg.get("label_column"):
        stats["label_source"] = tcfg["label_column"]
        stats["missing_annotation"] = int(df["label"].isna().sum())
        stats["relabelled_vs_hf"] = int((df["label"].notna()
                                         & (df["label"].map(normalize_label)
                                            != df["hf_label"].map(normalize_label))).sum())

    df["raw_label"] = df["label"].map(normalize_label)
    label_map = {normalize_label(k): v for k, v in tcfg["label_map"].items()}
    check_known(name, df["raw_label"], label_map)
    df["label"] = df["raw_label"].map(label_map)
    df["text_label"] = df["text_label_src"].map(normalize_label)
    check_known(f"{name} (text labels)", df["text_label"], label_map)
    df["text_label"] = df["text_label"].map(label_map)
    df["labels_agree"] = df["text_label"].isna() | (df["text_label"] == df["label"])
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

    cols = ["image_id", "image_path", "label", "label_id", "raw_label", "event_name", "split",
            "text_label", "labels_agree", "label_conf"]
    out = df[cols]
    if cfg.get("hash_images", False):
        out = flag_duplicates(out)
        stats["test_dup_in_train"] = int((out["dup_in_train"] & (out["split"] == "test")).sum())
    stats["labels_agree_test"] = int(out.loc[out["split"] == "test", "labels_agree"].sum())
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
