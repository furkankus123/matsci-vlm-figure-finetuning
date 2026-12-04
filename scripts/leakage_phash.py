"""Perceptual-hash leakage check between selected MatSciFig panels and MatQnA images.

Hashes every MatQnA image (objective + subjective) and every selected MatSciFig panel with
imagehash.phash (64 bit), then lists all pairs with Hamming distance <= --max-dist.

Writes:
  data/processed/matscifig_phash.parquet  - shard, shard_row, phash (hex) for selected panels
  data/processed/matqna_phash.parquet     - row, category, qa_type, phash (hex)
  results/leakage/phash_matches.csv       - every pair within --max-dist
  results/leakage/phash_summary.json

Example:
  python scripts/leakage_phash.py --workers 10
"""

import argparse
import io
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import imagehash
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from PIL import Image

sys.path.insert(0, os.path.dirname(__file__))
from eval_matqna import decode_images  # noqa: E402


def phash_int(img):
    return int(str(imagehash.phash(img)), 16)


def hash_shard(task):
    """Hash the selected rows of one local MatSciFig shard. Returns [(shard_row, hash_or_-1)]."""
    path, rows = task
    rows = set(rows)
    out, start = [], 0
    f = pq.ParquetFile(path)
    for g in range(f.metadata.num_row_groups):
        n = f.metadata.row_group(g).num_rows
        want = [r for r in range(start, start + n) if r in rows]
        if want:
            col = f.read_row_group(g, columns=["image"]).column("image")
            for r in want:
                try:
                    img = Image.open(io.BytesIO(col[r - start]["bytes"].as_py()))
                    img.draft("L", (128, 128))  # fast JPEG decode; phash works on 32x32
                    out.append((r, phash_int(img.convert("L"))))
                except Exception:
                    out.append((r, -1))
        start += n
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selection", default="data/processed/matscifig_selection.parquet")
    ap.add_argument("--raw-dir", default="data/raw/MatSciFig")
    ap.add_argument("--matqna", default="data/raw/matQnA/matQnA.parquet")
    ap.add_argument("--max-dist", type=int, default=6)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--limit-shards", type=int, default=0, help="for timing tests")
    ap.add_argument("--out-dir", default="results/leakage")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    t0 = time.time()

    # MatQnA
    q = pd.read_parquet(args.matqna, columns=["qa_type", "category", "images"])
    qh = []
    for r, raw in enumerate(q["images"]):
        imgs = decode_images(raw)
        qh.append(phash_int(imgs[0].convert("L")) if imgs else -1)
    qdf = pd.DataFrame({"row": range(len(q)), "category": q["category"].str.lower(),
                        "qa_type": q["qa_type"], "phash": qh})
    del q
    print(f"MatQnA: {len(qdf)} images hashed ({time.time() - t0:.0f}s)", flush=True)

    # MatSciFig
    sel = pd.read_parquet(args.selection)
    tasks = [(os.path.join(args.raw_dir, s), g["shard_row"].tolist())
             for s, g in sel.groupby("shard")]
    if args.limit_shards:
        tasks = tasks[:args.limit_shards]
    recs = []
    with ProcessPoolExecutor(args.workers) as ex:
        for i, (task, res) in enumerate(zip(tasks, ex.map(hash_shard, tasks))):
            shard = os.path.relpath(task[0], args.raw_dir).replace("\\", "/")
            recs += [(shard, r, h) for r, h in res]
            print(f"[{i + 1}/{len(tasks)}] {shard} ({time.time() - t0:.0f}s)", flush=True)
    mdf = pd.DataFrame(recs, columns=["shard", "shard_row", "phash"])

    # Compare (uint64 XOR + popcount); -1 marks a failed decode.
    qv = qdf.loc[qdf.phash >= 0]
    mv = mdf.loc[mdf.phash >= 0]
    qa = np.array(qv.phash.tolist(), dtype=np.uint64)
    ma = np.array(mv.phash.tolist(), dtype=np.uint64)
    hits = []
    for i, h in enumerate(qa):
        d = np.bitwise_count(ma ^ h)
        for j in np.nonzero(d <= args.max_dist)[0]:
            hits.append((int(qv.row.iloc[i]), int(j), int(d[j])))
    hit_df = pd.DataFrame(hits, columns=["matqna_row", "_j", "dist"])
    hit_df = hit_df.join(mv.reset_index(drop=True)[["shard", "shard_row"]], on="_j").drop(columns="_j")
    hit_df = hit_df.merge(qdf[["row", "category", "qa_type"]].rename(columns={"row": "matqna_row"}),
                          on="matqna_row")
    hit_df = hit_df.merge(sel[["shard", "shard_row", "image_id", "panel_suffix", "technique",
                               "split", "doi", "subcaption"]], on=["shard", "shard_row"])
    hit_df = hit_df.sort_values(["dist", "matqna_row"])

    for df, path in ((mdf, "data/processed/matscifig_phash.parquet"),
                     (qdf, "data/processed/matqna_phash.parquet")):
        df = df.copy()
        df["phash"] = [f"{h:016x}" if h >= 0 else "" for h in df.phash]
        df.to_parquet(path, index=False)
    hit_df.to_csv(os.path.join(args.out_dir, "phash_matches.csv"), index=False)

    summary = {
        "max_dist": args.max_dist,
        "matqna_hashed": int(len(qv)), "matqna_failed": int((qdf.phash < 0).sum()),
        "matscifig_hashed": int(len(mv)), "matscifig_failed": int((mdf.phash < 0).sum()),
        "pairs": int(len(hit_df)),
        "matscifig_panels_matched": int(hit_df[["shard", "shard_row"]].drop_duplicates().shape[0]),
        "matqna_images_matched": int(hit_df.matqna_row.nunique()),
        "pairs_by_dist": hit_df.dist.value_counts().sort_index().to_dict(),
        "panels_by_technique": hit_df.drop_duplicates(["shard", "shard_row"])
                                     .technique.value_counts().to_dict(),
        "seconds": round(time.time() - t0),
    }
    with open(os.path.join(args.out_dir, "phash_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
