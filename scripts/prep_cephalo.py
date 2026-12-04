"""Convert lamm-mit/Cephalo-Wikipedia-Materials to LLaMA-Factory sharegpt format.

Writes images to <out>/cephalo/images/, the conversations to <out>/cephalo.json and
registers the dataset in <out>/dataset_info.json (merged with existing entries).

Example:
  python scripts/prep_cephalo.py --raw data/raw/cephalo --out data/processed
"""

import argparse
import glob
import io
import json
import os

import pandas as pd
from PIL import Image


def register(out_dir, name, file_name):
    path = os.path.join(out_dir, "dataset_info.json")
    info = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            info = json.load(f)
    info[name] = {
        "file_name": file_name,
        "formatting": "sharegpt",
        "columns": {"messages": "messages", "images": "images"},
        "tags": {"role_tag": "role", "content_tag": "content",
                 "user_tag": "user", "assistant_tag": "assistant"},
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw/cephalo")
    ap.add_argument("--out", default="data/processed")
    ap.add_argument("--name", default="cephalo")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    df = pd.concat(pd.read_parquet(p) for p in sorted(glob.glob(os.path.join(args.raw, "data", "*.parquet"))))
    df = df.reset_index(drop=True)
    if args.limit:
        df = df.iloc[:args.limit]
    img_dir = os.path.abspath(os.path.join(args.out, args.name, "images"))
    os.makedirs(img_dir, exist_ok=True)

    records, skipped = [], 0
    for i, r in df.iterrows():
        try:
            im = Image.open(io.BytesIO(r["image"]["bytes"])).convert("RGB")
        except Exception:
            skipped += 1
            continue
        img_path = os.path.join(img_dir, f"{i:05d}.png")
        im.save(img_path)
        records.append({
            "id": f"cephalo-{i:05d}",
            "source_url": r["url"],
            "messages": [
                {"role": "user", "content": "<image>" + r["query"].strip()},
                {"role": "assistant", "content": r["answer"].strip()},
            ],
            "images": [img_path],
        })

    file_name = f"{args.name}.json"
    with open(os.path.join(args.out, file_name), "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=1)
    register(args.out, args.name, file_name)
    print(f"wrote {len(records)} examples ({skipped} undecodable images skipped) to {args.out}/{file_name}")


if __name__ == "__main__":
    main()
