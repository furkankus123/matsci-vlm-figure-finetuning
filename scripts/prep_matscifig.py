"""Convert selected MatSciFig panels to LLaMA-Factory sharegpt format (description task).

Target = subcaption (human-written) followed by the LLM summary; when the summary already
starts with the subcaption, the summary alone is used. Images are resized to --max-side and
saved as JPEG. Rows whose DOI is in --exclude-dois (leakage check) are dropped.

Writes <out>/matscifig_desc_{train,val}.json, images under <out>/matscifig/images/,
and registers both splits in <out>/dataset_info.json.

Example:
  python scripts/prep_matscifig.py --exclude-dois results/leakage/exclude_dois.txt
"""

import argparse
import io
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import pandas as pd
from PIL import Image

sys.path.insert(0, os.path.dirname(__file__))
from leakage_panels import iter_rows  # noqa: E402
from prep_cephalo import register  # noqa: E402

PROMPT = "Interpret this characterization image."


def target(subcaption, summary):
    sc, sm = subcaption.strip(), summary.strip()
    return sm if sm.startswith(sc.rstrip(".")) else f"{sc}\n\n{sm}"


def save_shard(task):
    """Resize and save the selected panels of one shard. Returns {shard_row: path or None}."""
    path, rows_to_files, max_side, quality = task
    out = {}
    for r, b in iter_rows(path, list(rows_to_files)):
        dst = rows_to_files[r]
        try:
            if not os.path.exists(dst):
                im = Image.open(io.BytesIO(b))
                im.draft("RGB", (max_side, max_side))
                im = im.convert("RGB")
                im.thumbnail((max_side, max_side), Image.LANCZOS)
                im.save(dst, format="JPEG", quality=quality)
            out[r] = dst
        except Exception:
            out[r] = None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selection", default="data/processed/matscifig_selection.parquet")
    ap.add_argument("--raw-dir", default="data/raw/MatSciFig")
    ap.add_argument("--out", default="data/processed")
    ap.add_argument("--exclude-dois", default="")
    ap.add_argument("--max-side", type=int, default=1024)
    ap.add_argument("--quality", type=int, default=95)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    sel = pd.read_parquet(args.selection)
    n0 = len(sel)
    excluded = set()
    if args.exclude_dois:
        with open(args.exclude_dois, encoding="utf-8") as f:
            excluded = {l.strip() for l in f if l.strip()}
        sel = sel[~sel["doi"].isin(excluded)]
    print(f"{n0} selected, {n0 - len(sel)} dropped by {len(excluded)} excluded DOIs")

    img_dir = os.path.abspath(os.path.join(args.out, "matscifig", "images"))
    os.makedirs(img_dir, exist_ok=True)
    sel = sel.assign(img_path=[os.path.join(img_dir, f"{i}_{p}.jpg")
                               for i, p in zip(sel["image_id"], sel["panel_suffix"])])
    tasks = [(os.path.join(args.raw_dir, s), dict(zip(g["shard_row"], g["img_path"])),
              args.max_side, args.quality) for s, g in sel.groupby("shard")]
    saved = {}
    with ProcessPoolExecutor(args.workers) as ex:
        for i, ((path, *_), out) in enumerate(zip(tasks, ex.map(save_shard, tasks))):
            shard = os.path.relpath(path, args.raw_dir).replace("\\", "/")
            saved.update({(shard, r): p for r, p in out.items()})
            if (i + 1) % 10 == 0:
                print(f"images: {i + 1}/{len(tasks)} shards", flush=True)

    counts = {}
    for split, g in sel.groupby("split"):
        records = []
        for r in g.itertuples():
            p = saved.get((r.shard, r.shard_row))
            if p is None:
                continue
            records.append({
                "id": f"matscifig-{r.image_id}_{r.panel_suffix}",
                "technique": r.technique,
                "doi": r.doi,
                "messages": [
                    {"role": "user", "content": "<image>" + PROMPT},
                    {"role": "assistant", "content": target(r.subcaption, r.summary)},
                ],
                "images": [p],
            })
        name = f"matscifig_desc_{split}"
        with open(os.path.join(args.out, f"{name}.json"), "w", encoding="utf-8") as f:
            json.dump(records, f, ensure_ascii=False, indent=1)
        register(args.out, name, f"{name}.json")
        counts[split] = len(records)
    print(f"wrote {counts} (undecodable skipped: {sum(v is None for v in saved.values())})")


if __name__ == "__main__":
    main()
