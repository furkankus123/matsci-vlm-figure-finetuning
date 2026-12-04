"""Define an image-dependent MatQnA subset from text_only predictions.

A question is kept if the text_only model is correct in at most --max-correct of
the selection runs (e.g. option rotations 0 and 1). Evaluate on *other* rotations
so that selection noise does not bias the subset scores (regression to the mean).

Example:
  python scripts/make_subset_matqna.py results/rot_3b/rot0 results/rot_3b/rot1 \
      --out results/subsets/matqna_image_dependent_3b.json
"""

import argparse
import json
import os

import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("select_dirs", nargs="+")
    ap.add_argument("--mode", default="text_only")
    ap.add_argument("--max-correct", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    dfs = [pd.read_json(os.path.join(d, f"preds_{args.mode}.jsonl"), lines=True) for d in args.select_dirs]
    df = pd.concat(dfs)
    per_q = df.groupby("row").agg(n_correct=("correct", "sum"), category=("category", "first"))
    keep = per_q[per_q["n_correct"] <= args.max_correct]

    out = {
        "definition": f"{args.mode} correct in <= {args.max_correct} of {len(args.select_dirs)} selection runs",
        "select_dirs": args.select_dirs,
        "n": len(keep),
        "n_total": len(per_q),
        "per_category": keep["category"].value_counts().sort_index().to_dict(),
        "rows": sorted(int(r) for r in keep.index),
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print(f"{out['definition']}: kept {out['n']}/{out['n_total']}")
    print("text_only n_correct distribution:", per_q["n_correct"].value_counts().sort_index().to_dict())
    print("per category:", out["per_category"])


if __name__ == "__main__":
    main()
