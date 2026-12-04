"""Seed-pooled deltas for the two R2 controls (R2-8k size-matched, R2shuf deranged images).

Same method as scripts/paper_assets.py: full objective set, rotations 0-3, per-question scores averaged
over the 3 seeds, paired image-cluster bootstrap (2,000 resamples, seed 0). Writes only to results/
(results/controls_pooled.txt and .json); does not touch paper/.

Run from the project root:  .venv-lf/Scripts/python scripts/controls_pooled.py
"""
import json
import numpy as np, pandas as pd

ROT = [0, 1, 2, 3]
RUNS = {
    "Base": ["results/rot_3b"],
    "R1": ["results/r1_cephalo", "results/r1_cephalo_s43", "results/r1_cephalo_s44"],
    "R2": ["results/r2_20k", "results/r2_matscifig_20k_s43", "results/r2_matscifig_20k_s44"],
    "R2-8k": ["results/r2_matscifig_8k", "results/r2_matscifig_8k_s43", "results/r2_matscifig_8k_s44"],
    "R2shuf": ["results/r2shuf_matscifig_20k", "results/r2shuf_matscifig_20k_s43", "results/r2shuf_matscifig_20k_s44"],
}
COMPARISONS = [("R2-8k", "R1"), ("R2-8k", "R2"), ("R2shuf", "R2"), ("R2shuf", "R1"), ("R2shuf", "Base")]  # same order as paper_assets.py CONTROLS


def read(d, k, m):
    return [json.loads(l) for l in open(f"{d}/rot{k}/preds_{m}.jsonl", encoding="utf-8")]


def load(d):
    df = pd.DataFrame([r for k in ROT for m in ("vision", "text_only") for r in read(d, k, m)])
    g = df.assign(correct=df.correct.astype(float)).groupby(["row", "mode"]).correct
    return {"circ": g.min().unstack(), "mean": g.mean().unstack()}


per_seed = {n: [load(d) for d in ds] for n, ds in RUNS.items()}
rows = per_seed["Base"][0]["circ"].index
for runs in per_seed.values():
    for s in runs:
        assert (s["circ"].index == rows).all()
ph = pd.read_parquet("data/processed/matqna_phash.parquet").set_index("row").phash.loc[rows].values
rng = np.random.default_rng(0)


def pooled(n, metric):
    return sum(s[metric] for s in per_seed[n]) / len(per_seed[n])


def scores(f):
    v, t = f.vision.values * 100, f.text_only.values * 100
    return {"vision": v, "text": t, "MG": v - t}


def boot(vals, n=2000):
    u, inv = np.unique(ph, return_inverse=True)
    s, c = np.bincount(inv, weights=vals), np.bincount(inv)
    idx = rng.integers(0, len(u), (n, len(u)))
    m = s[idx].sum(1) / c[idx].sum(1)
    return [float(vals.mean()), *map(float, np.percentile(m, [2.5, 97.5]))]


out, lines = {}, []
for metric, label in (("circ", "CircularEval"), ("mean", "mean over rotations")):
    lines.append(f"== {label}, 3 seeds pooled (Base: 1 run), delta [95% CI]")
    lines.append(f"{'':16s}{'vision':>22s}{'text':>22s}{'MG':>22s}")
    for a, b in COMPARISONS:
        sa, sb = scores(pooled(a, metric)), scores(pooled(b, metric))
        e = {k: boot(sa[k] - sb[k]) for k in ("vision", "text", "MG")}
        out[f"{metric}:{a}-{b}"] = e
        lines.append(f"{a + ' - ' + b:16s}" + "".join(
            f"{e[k][0]:+6.1f} [{e[k][1]:+5.1f},{e[k][2]:+5.1f}]".rjust(22) for k in ("vision", "text", "MG")))
    lines.append("")
open("results/controls_pooled.txt", "w").write("\n".join(lines))
json.dump(out, open("results/controls_pooled.json", "w"), indent=1)
print("\n".join(lines))
