"""Per-technique accuracy table with bootstrap 95% CIs from eval_matqna.py outputs.

MG (vision - text_only) uses a paired bootstrap over the same questions.
Also reports the "always A" baseline, since MatQnA gold letters are skewed.

Example:
  python scripts/report_matqna.py results/baseline_3b
"""

import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

MODE_ORDER = ["vision", "text_only", "shuffled", "blank"]


def ci(values, n_boot, rng):
    v = np.asarray(values, dtype=float)
    means = v[rng.integers(0, len(v), size=(n_boot, len(v)))].mean(axis=1)
    return v.mean(), np.percentile(means, 2.5), np.percentile(means, 97.5)


def fmt(m, lo, hi, signed=False):
    s = "+" if signed and m >= 0 else ""
    return f"{s}{100 * m:.1f} [{100 * lo:.1f}, {100 * hi:.1f}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dirs", nargs="+",
                    help="One or more runs (e.g. option rotations); per-question accuracy is averaged over them")
    ap.add_argument("--subset", default=None, help="JSON from make_subset_matqna.py; keep only its rows")
    ap.add_argument("--out", default=None, help="Output markdown (default: <run_dir>/report.md for one run)")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if args.out is None:
        if len(args.run_dirs) > 1:
            ap.error("--out is required with several run dirs")
        args.out = os.path.join(args.run_dirs[0], "report.md")

    rows = []
    for run_dir in args.run_dirs:
        for path in glob.glob(os.path.join(run_dir, "preds_*.jsonl")):
            with open(path, encoding="utf-8") as f:
                rows += [json.loads(line) for line in f]
    df = pd.DataFrame(rows)
    key = "row" if "row" in df.columns else "idx"
    if args.subset:
        with open(args.subset, encoding="utf-8") as f:
            keep = set(json.load(f)["rows"])
        df = df[df[key].isin(keep)]
    df["correct"] = df["correct"].astype(float)
    df["is_A"] = (df["gold"] == "A").astype(float)
    wide = df.groupby([key, "mode"])["correct"].mean().unstack()
    first = df[df["mode"] == df["mode"].iloc[0]]
    wide = wide.join(first.groupby(key).agg(category=("category", "first"), always_A=("is_A", "mean")))
    modes = [m for m in MODE_ORDER if m in wide.columns]
    has_mg = {"vision", "text_only"} <= set(modes)

    rng = np.random.default_rng(args.seed)
    cats = sorted(wide["category"].unique()) + ["ALL"]
    table = []
    for cat in cats:
        g = wide if cat == "ALL" else wide[wide["category"] == cat]
        rec = {"technique": cat.upper() if cat != "ALL" else "ALL", "n": len(g)}
        for m in modes:
            rec[m] = fmt(*ci(g[m], args.n_boot, rng))
        if has_mg:
            rec["MG (vision - text_only)"] = fmt(*ci(g["vision"] - g["text_only"], args.n_boot, rng), signed=True)
        rec["always A"] = f"{100 * g['always_A'].mean():.1f}"
        table.append(rec)
    out = pd.DataFrame(table)
    md = out.to_markdown(index=False)
    unparsed = df.groupby("mode")["pred"].apply(lambda s: int(s.isna().sum())).to_dict()
    text = (f"Runs: {args.run_dirs}  subset: {args.subset}\n"
            f"Accuracy % with bootstrap 95% CI (n_boot={args.n_boot}); MG uses paired bootstrap.\n"
            f"Unparsed predictions per mode: {unparsed}\n\n{md}\n")
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    main()
