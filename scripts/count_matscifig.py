"""Read every MatSciFig column except `image` (via HTTP range requests) and count subtypes.

Writes:
  data/processed/matscifig_meta.parquet  - all non-image columns plus `shard` and `shard_row`
  results/matscifig_subtypes.csv         - counts per (category, subtype), with subtype_valid share

Images are not downloaded; `shard`/`shard_row` let a later step fetch selected panels only.
Needs HF_TOKEN (gated repo). Example:
  python scripts/count_matscifig.py
"""

import argparse
import os
import time

import pandas as pd
import pyarrow.parquet as pq
from huggingface_hub import HfApi, HfFileSystem

REPO = "CMEG-IITR/MatSciFig"


def read_shard(fs, path, retries=3):
    for attempt in range(retries):
        try:
            with fs.open(path, "rb", block_size=2**20) as fh:
                f = pq.ParquetFile(fh)
                cols = [c for c in f.schema_arrow.names if c != "image"]
                return f.read(columns=cols).to_pandas()
        except Exception as e:  # network hiccups
            if attempt == retries - 1:
                raise
            print(f"  retry {path}: {e}")
            time.sleep(5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta-out", default="data/processed/matscifig_meta.parquet")
    ap.add_argument("--counts-out", default="results/matscifig_subtypes.csv")
    args = ap.parse_args()

    files = sorted(f for f in HfApi().list_repo_files(REPO, repo_type="dataset")
                   if f.endswith(".parquet"))
    fs = HfFileSystem()
    parts, t0 = [], time.time()
    for i, f in enumerate(files):
        df = read_shard(fs, f"datasets/{REPO}/{f}")
        df["shard"] = f
        df["shard_row"] = range(len(df))
        parts.append(df)
        print(f"[{i + 1}/{len(files)}] {f}: {len(df)} rows ({time.time() - t0:.0f}s)", flush=True)

    meta = pd.concat(parts, ignore_index=True)
    os.makedirs(os.path.dirname(args.meta_out), exist_ok=True)
    meta.to_parquet(args.meta_out, index=False)

    counts = (meta.groupby(["visualization_category", "visualization_subtype"], dropna=False)
              .agg(n=("image_id", "size"), valid_share=("subtype_valid", "mean"),
                   n_images=("image_id", "nunique"))
              .reset_index().sort_values("n", ascending=False))
    os.makedirs(os.path.dirname(args.counts_out), exist_ok=True)
    counts.to_csv(args.counts_out, index=False)
    print(f"rows {len(meta)}, unique image_id {meta['image_id'].nunique()}, "
          f"subtypes {len(counts)} -> {args.counts_out}")


if __name__ == "__main__":
    main()
