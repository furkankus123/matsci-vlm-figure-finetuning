"""Select MatSciFig panels for training from the metadata (no images needed).

Keeps every panel whose subtype matches a MatQnA technique, except SEM, which is capped
by random sampling. Splits train/val by DOI so panels from one paper never cross splits.

Example:
  python scripts/select_matscifig.py --sem-cap 15000 --val-frac 0.05
"""

import argparse
import json
import os

import numpy as np
import pandas as pd

# Exact visualization_subtype names (from results/matscifig_subtypes.csv) per MatQnA technique.
TECHNIQUES = {
    "sem": ["SEM"],
    "tem": ["TEM", "TEM Image", "BF-TEM", "DF-TEM", "STEM", "BF-STEM", "DF-STEM", "HAADF-STEM"],
    "xrd": ["XRD Pattern"],
    "xps": ["XPS Spectrum"],
    "dsc": ["DSC Curve"],
    "tga": ["TGA Curve"],
    "ftir": ["FTIR Spectrum"],
    "afm": ["AFM", "Atomic Force Microscopy"],
    "raman": ["Raman Spectrum"],
    "xafs": ["XANES Spectrum", "XANES Spectra", "EXAFS Spectrum"],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", default="data/processed/matscifig_meta.parquet")
    ap.add_argument("--sem-cap", type=int, default=15000)
    ap.add_argument("--val-frac", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="data/processed/matscifig_selection.parquet")
    ap.add_argument("--summary", default="results/matscifig_selection.json")
    args = ap.parse_args()

    m = pd.read_parquet(args.meta)
    sub2tech = {s: t for t, subs in TECHNIQUES.items() for s in subs}
    m["technique"] = m["visualization_subtype"].map(sub2tech)
    m = m[m["technique"].notna() & m["subtype_valid"]
          & (m["subcaption"].fillna("").str.strip().str.len() >= 20)].copy()

    rng = np.random.default_rng(args.seed)
    sem = m.index[m["technique"] == "sem"]
    keep_sem = rng.choice(sem, size=min(args.sem_cap, len(sem)), replace=False)
    sel = m[(m["technique"] != "sem") | m.index.isin(keep_sem)].copy()

    dois = np.array(sorted(sel["doi"].unique()))
    val_dois = set(rng.choice(dois, size=int(round(args.val_frac * len(dois))), replace=False))
    sel["split"] = np.where(sel["doi"].isin(val_dois), "val", "train")
    sel = sel.sort_values(["shard", "shard_row"])

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    sel.to_parquet(args.out, index=False)
    summary = {
        "sem_cap": args.sem_cap, "val_frac": args.val_frac, "seed": args.seed,
        "n": len(sel), "n_dois": int(sel["doi"].nunique()),
        "per_split": sel["split"].value_counts().to_dict(),
        "per_technique": sel.groupby(["technique", "split"]).size().unstack(fill_value=0)
                            .to_dict(orient="index"),
    }
    os.makedirs(os.path.dirname(args.summary), exist_ok=True)
    with open(args.summary, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
