"""Random subset of a registered sharegpt dataset (LLaMA-Factory's max_samples takes the first N,
and the MatSciFig files are ordered by shard/domain, so a random subset needs its own file).

Example:
  python scripts/subsample_dataset.py matscifig_desc_train 20000 --seed 0
  -> data/processed/matscifig_desc_train_20k.json, registered as matscifig_desc_train_20k
"""

import argparse
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(__file__))
from prep_cephalo import register  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("n", type=int)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dir", default="data/processed")
    args = ap.parse_args()

    with open(os.path.join(args.dir, f"{args.name}.json"), encoding="utf-8") as f:
        data = json.load(f)
    sub = random.Random(args.seed).sample(data, args.n)
    out = f"{args.name}_{args.n // 1000}k" if args.n % 1000 == 0 else f"{args.name}_{args.n}"
    with open(os.path.join(args.dir, f"{out}.json"), "w", encoding="utf-8") as f:
        json.dump(sub, f, ensure_ascii=False, indent=1)
    register(args.dir, out, f"{out}.json")
    tech = {}
    for r in sub:
        tech[r.get("technique")] = tech.get(r.get("technique"), 0) + 1
    print(f"wrote {len(sub)} of {len(data)} to {out}.json; per technique: {dict(sorted(tech.items()))}")


if __name__ == "__main__":
    main()
