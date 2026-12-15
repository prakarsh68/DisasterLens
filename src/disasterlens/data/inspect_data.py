"""M1 step 1: profile the raw CrisisMMD download and write reports/data_profile.md.

Run from the repository root:
    python -m disasterlens.data.inspect_data
    python -m disasterlens.data.inspect_data --verify-open 300   # also try opening 300 random images

Nothing here assumes label strings: it reports what is actually in the files.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

import pandas as pd
from PIL import Image

from disasterlens.data.io import (
    SPLITS,
    TASK_FOLDERS,
    find_split_file,
    image_path_column,
    load_config,
    load_records,
    resolve_image,
)


def md_table(counter: dict, headers=("value", "count")) -> str:
    """Render a dict as a small markdown table, sorted by count."""
    total = sum(counter.values()) or 1
    lines = [f"| {headers[0]} | {headers[1]} | % |", "|---|---:|---:|"]
    for k, v in sorted(counter.items(), key=lambda kv: -kv[1]):
        lines.append(f"| `{k}` | {v} | {100 * v / total:.1f} |")
    return "\n".join(lines)


def profile(root: Path, verify_open: int, seed: int) -> tuple[str, dict]:
    """Build the markdown report and a JSON summary."""
    md: list[str] = ["# CrisisMMD data profile", "", f"Dataset root: `{root.as_posix()}`", ""]
    summary: dict = {"root": str(root), "tasks": {}}
    ids_by_task_split: dict[tuple[str, str], set] = {}
    rng = random.Random(seed)

    image_dir = root / "data_image"
    if image_dir.exists():
        events = sorted(p.name for p in image_dir.iterdir() if p.is_dir())
        n_files = sum(1 for _ in image_dir.rglob("*") if _.is_file())
        md += ["## Image folder", "", f"- Event folders ({len(events)}): {', '.join(events)}",
               f"- Image files on disk: {n_files}", ""]
        summary["image_files_on_disk"] = n_files
        summary["event_folders"] = events
    else:
        md += ["## Image folder", "", "**WARNING:** `data_image/` not found.", ""]

    for task in TASK_FOLDERS:
        md += [f"## Task: `{task}`", ""]
        tsum: dict = {}
        for split in SPLITS:
            f = find_split_file(root, task, split)
            if f is None:
                md += [f"### {split}: **file missing**", ""]
                continue
            df = load_records(f)
            s: dict = {"file": f.name, "rows": len(df), "columns": list(df.columns)}
            md += [f"### {split} (`{f.name}`): {len(df)} rows", "",
                   f"Columns: {', '.join(f'`{c}`' for c in df.columns)}", ""]

            # Label column
            if "label" in df.columns:
                raw = df["label"]
                types = Counter(type(v).__name__ for v in raw)
                counts = Counter(str(v) for v in raw)
                s["label_types"] = dict(types)
                s["label_counts"] = dict(counts)
                md += [f"Label value types: {dict(types)}", "", md_table(counts, ("label (raw)", "count")), ""]
            else:
                md += ["**WARNING:** no `label` column.", ""]

            # Missing values
            miss = {c: int(df[c].isna().sum()) for c in df.columns if df[c].isna().any()}
            s["missing"] = miss
            md += [f"Missing values: {miss if miss else 'none'}", ""]

            # Events
            if "event_name" in df.columns:
                ev = Counter(df["event_name"].astype(str))
                s["events"] = dict(ev)
                md += [md_table(ev, ("event_name", "count")), ""]

            # Duplicates within split
            key = "image_id" if "image_id" in df.columns else None
            if key:
                dups = int(df[key].duplicated().sum())
                s["duplicate_image_ids"] = dups
                ids_by_task_split[(task, split)] = set(df[key].astype(str))
                md += [f"Duplicate `image_id` within split: {dups}", ""]

            # Image existence
            col = image_path_column(df)
            if col:
                paths = [resolve_image(root, p) for p in df[col].astype(str)]
                missing_files = [p for p in paths if not p.exists()]
                s["image_path_column"] = col
                s["missing_image_files"] = len(missing_files)
                md += [f"Image path column: `{col}`. Example: `{df[col].iloc[0]}`",
                       f"Referenced images missing on disk: **{len(missing_files)}**"]
                if missing_files:
                    md += ["First missing: " + ", ".join(f"`{p.as_posix()}`" for p in missing_files[:5])]
                md.append("")

                if verify_open > 0:
                    existing = [p for p in paths if p.exists()]
                    sample = rng.sample(existing, min(verify_open, len(existing)))
                    bad, sizes = [], []
                    for p in sample:
                        try:
                            with Image.open(p) as im:
                                im.verify()
                            with Image.open(p) as im:
                                sizes.append(im.size)
                        except Exception as e:  # noqa: BLE001 - report any decode failure
                            bad.append(f"{p.name}: {type(e).__name__}")
                    s["verify_open"] = {"checked": len(sample), "unreadable": len(bad)}
                    if sizes:
                        ws, hs = zip(*sizes)
                        md += [(f"Opened {len(sample)} random images: {len(bad)} unreadable. "
                                f"Width range {min(ws)}-{max(ws)}, "
                                f"height range {min(hs)}-{max(hs)}.")]
                    if bad:
                        md += ["Unreadable examples: " + ", ".join(bad[:5])]
                    md.append("")
            else:
                md += ["**WARNING:** no string image path column found.", ""]

            # Example record (without the tweet text being too long)
            ex = df.iloc[0].to_dict() if len(df) else {}
            ex = {k: (str(v)[:80] if isinstance(v, str) else v) for k, v in ex.items()}
            md += ["Example record:", "", "```json", json.dumps(ex, default=str, indent=2), "```", ""]
            tsum[split] = s
        summary["tasks"][task] = tsum

    # Cross-split leakage
    md += ["## Leakage check (same image_id in more than one split)", ""]
    leak: dict = {}
    for task in TASK_FOLDERS:
        sets = {sp: ids_by_task_split.get((task, sp), set()) for sp in SPLITS}
        pairs = {f"{a}-{b}": len(sets[a] & sets[b])
                 for i, a in enumerate(SPLITS) for b in SPLITS[i + 1:]}
        leak[task] = pairs
        md.append(f"- `{task}`: {pairs}")
    summary["leakage"] = leak
    md.append("")

    # Alignment between informative and humanitarian
    inf_all = set().union(*(ids_by_task_split.get(("informative", s), set()) for s in SPLITS))
    hum_all = set().union(*(ids_by_task_split.get(("humanitarian", s), set()) for s in SPLITS))
    dmg_all = set().union(*(ids_by_task_split.get(("damage", s), set()) for s in SPLITS))
    md += ["## Cross-task overlap", "",
           f"- humanitarian image_ids also in informative: {len(hum_all & inf_all)} / {len(hum_all)}",
           f"- damage image_ids also in informative: {len(dmg_all & inf_all)} / {len(dmg_all)}", ""]
    return "\n".join(md), summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--out", default="reports/data_profile.md")
    ap.add_argument("--verify-open", type=int, default=200,
                    help="number of random images per split to open with PIL (0 to skip)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    root = Path(cfg["raw_root"])
    if not root.exists():
        raise SystemExit(f"Dataset root not found: {root.resolve()}")

    md, summary = profile(root, args.verify_open, cfg.get("seed", 42))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(md, encoding="utf-8")
    out.with_suffix(".json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(f"Wrote {out} and {out.with_suffix('.json')}")
    for task, splits in summary["tasks"].items():
        rows = {sp: v.get("rows") for sp, v in splits.items()}
        miss = {sp: v.get("missing_image_files") for sp, v in splits.items()}
        print(f"  {task:13s} rows={rows} missing_images={miss}")
    if "image_files_on_disk" in summary:
        print(f"  image files on disk: {summary['image_files_on_disk']}")


if __name__ == "__main__":
    pd.set_option("display.width", 120)
    main()
