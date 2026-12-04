"""Tables (LaTeX) and figures (PDF) for the ICMLT paper from the MatQnA predictions.

All numbers: full objective set (2,219 q), option rotations 0-3, vision and text_only modes.
CircularEval = correct under all 4 rotations (MMBench); "mean" = mean accuracy over the 4 rotations.
Seed pooling: per-question scores are averaged over the 3 seeds of a run before the bootstrap.
CIs: image-cluster bootstrap (phash clusters), 2,000 resamples, seed 0, same draws for every metric.

Run from the project root with the training env (it has matplotlib):
  .venv-lf/Scripts/python scripts/paper_assets.py
Outputs: paper/tables/*.tex, paper/figs/*.pdf, results/paper_numbers.json
"""
import json, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROT = [0, 1, 2, 3]
RUNS = {
    "Base": ["results/rot_3b"],
    "R1": ["results/r1_cephalo", "results/r1_cephalo_s43", "results/r1_cephalo_s44"],
    "R2": ["results/r2_20k", "results/r2_matscifig_20k_s43", "results/r2_matscifig_20k_s44"],
    "R2v": ["results/r2v_matscifig_20k", "results/r2v_matscifig_20k_s43", "results/r2v_matscifig_20k_s44"],
    # controls (2026-12-04): R2 data size-matched to R1, and R2 with images deranged
    "R2-8k": ["results/r2_matscifig_8k", "results/r2_matscifig_8k_s43", "results/r2_matscifig_8k_s44"],
    "R2-shuf": ["results/r2shuf_matscifig_20k", "results/r2shuf_matscifig_20k_s43", "results/r2shuf_matscifig_20k_s44"],
}
# Control comparisons, computed last with a fresh RNG(0) in the order of scripts/controls_pooled.py,
# so the rows above keep their bootstrap draws and the numbers match results/controls_pooled.txt.
CONTROLS = [("R2-8k", "R1"), ("R2-8k", "R2"), ("R2-shuf", "R2"), ("R2-shuf", "R1"), ("R2-shuf", "Base")]
CONTROL_ROWS = [("R2-8k", "R1"), ("R2-8k", "R2"), ("R2-shuf", "R2"), ("R2-shuf", "Base")]  # shown in the delta table
SEEDS = [42, 43, 44]
COMPARISONS = [("R1", "Base"), ("R2", "Base"), ("R2v", "Base"), ("R2", "R1"), ("R2v", "R2")]
TECH = {"afm": "AFM", "dsc": "DSC", "ftir": "FTIR", "raman": "Raman", "sem": "SEM",
        "tem": "TEM", "tga": "TGA", "xafs": "XAFS", "xps": "XPS", "xrd": "XRD"}
# Panels per technique in the 20k R2 training subset (results/EXPERIMENTS.md, 2026-11-27).
TRAIN_PANELS = {"SEM": 13757, "TEM": 3111, "XRD": 1320, "XPS": 476, "DSC": 457, "TGA": 269,
                "FTIR": 252, "AFM": 214, "Raman": 111, "XAFS": 33}
# Reference palette, light mode, categorical slots 1-3 (validated all-pairs in the dataviz skill).
C = {"R1-Base": "#257de0", "R2-R1": "#f47230", "R2v-R2": "#00b894"}
INK, INK2, GRID = "#191919", "#666666", "#d9d9d9"
os.makedirs("paper/tables", exist_ok=True); os.makedirs("paper/figs", exist_ok=True)


def read(d, k, m):
    return [json.loads(l) for l in open(f"{d}/rot{k}/preds_{m}.jsonl", encoding="utf-8")]


def load(d):
    """Per-question circular and mean scores (0-1) for vision and text_only."""
    df = pd.DataFrame([r for k in ROT for m in ("vision", "text_only") for r in read(d, k, m)])
    g = df.assign(correct=df.correct.astype(float)).groupby(["row", "mode"]).correct
    return {"circ": g.min().unstack(), "mean": g.mean().unstack()}


per_seed = {name: [load(d) for d in dirs] for name, dirs in RUNS.items()}
base0 = pd.DataFrame(read("results/rot_3b", 0, "vision")).set_index("row")
rows = per_seed["Base"][0]["circ"].index
for runs in per_seed.values():
    for s in runs:
        assert (s["circ"].index == rows).all()
cat = base0.category.loc[rows].map(TECH).values
ph = pd.read_parquet("data/processed/matqna_phash.parquet").set_index("row").phash.loc[rows].values


def pooled(name, metric):
    return sum(s[metric] for s in per_seed[name]) / len(per_seed[name])


def scores(frame):
    """vision, text, MG per question (percent)."""
    v, t = frame.vision.values * 100, frame.text_only.values * 100
    return {"vision": v, "text": t, "MG": v - t}


rng = np.random.default_rng(0)


def boot(vals, mask=None, n=2000):
    """Image-cluster bootstrap of the mean: (estimate, lo, hi)."""
    vals, cl = (vals, ph) if mask is None else (vals[mask], ph[mask])
    u, inv = np.unique(cl, return_inverse=True)
    s, c = np.bincount(inv, weights=vals), np.bincount(inv)
    idx = rng.integers(0, len(u), (n, len(u)))
    m = s[idx].sum(1) / c[idx].sum(1)
    return float(vals.mean()), *map(float, np.percentile(m, [2.5, 97.5]))


def ci(e):
    return tex(f"{e[0]:+.1f} [{e[1]:+.1f}, {e[2]:+.1f}]")


def tex(s):
    """Typeset minus signs in a numeric cell."""
    return s.replace("-", "$-$")


num = {"absolute": {}, "deltas": {}, "per_seed_deltas": {}, "technique": {}, "base_modes": {}}

# ---------- Table: absolute scores (seed mean +- sd) ----------
lines = []
for name in RUNS:
    cells = []
    for metric in ("circ", "mean"):
        for key in ("vision", "text", "MG"):
            vals = [scores(s[metric])[key].mean() for s in per_seed[name]]
            num["absolute"].setdefault(name, {})[f"{metric}_{key}"] = vals
            fmt = "{:+.1f}" if key == "MG" else "{:.1f}"
            cell = tex(fmt.format(np.mean(vals)))
            if len(vals) > 1:
                cell += r"\,$\pm$\," + f"{np.std(vals, ddof=1):.1f}"
            cells.append(cell)
    lines.append(f"{name} & " + " & ".join(cells) + r" \\")
open("paper/tables/main.tex", "w").write("\n".join(lines) + "\n")

# ---------- Table: pooled paired deltas, CircularEval and mean ----------
lines = []
for a, b in COMPARISONS:
    cells = []
    for metric in ("circ", "mean"):
        sa, sb = scores(pooled(a, metric)), scores(pooled(b, metric))
        for key in ("vision", "text", "MG"):
            e = boot(sa[key] - sb[key])
            num["deltas"][f"{a}-{b}_{metric}_{key}"] = e
            # per-seed, same-seed pairing when both runs have seeds
            if len(per_seed[b]) > 1:
                ps = [boot(scores(per_seed[a][i][metric])[key] - scores(per_seed[b][i][metric])[key]) for i in range(3)]
            else:
                ps = [boot(scores(per_seed[a][i][metric])[key] - scores(per_seed[b][0][metric])[key]) for i in range(3)]
            num["per_seed_deltas"][f"{a}-{b}_{metric}_{key}"] = ps
            if metric == "circ":
                star = r"$^\ast$" if e[1] > 0 or e[2] < 0 else ""
                cells.append(ci(e) + star)
    lines.append(f"{a} $-$ {b} & " + " & ".join(cells) + r" \\")
open("paper/tables/deltas.tex", "w").write("\n".join(lines) + "\n")

# ---------- Table: base model, image ablations (rotation 0) ----------
lines = []
# baseline_3b has no `row`; its `idx` order is the rot-0 order (rot 0 reproduced it exactly)
idx2row = pd.DataFrame(read("results/rot_3b", 0, "vision")).set_index("idx").row
modes = {m: pd.read_json(f"results/baseline_3b/preds_{m}.jsonl", lines=True, encoding="utf-8")
         .assign(row=lambda d: d.idx.map(idx2row)).set_index("row").correct.astype(float).loc[rows].values * 100
         for m in ("vision", "text_only", "shuffled", "blank")}
label = {"vision": "Real image", "text_only": "No image", "shuffled": "Image of another question", "blank": "Blank gray image"}
for m, v in modes.items():
    e = boot(v); num["base_modes"][m] = e
    lines.append(f"{label[m]} & {e[0]:.1f} [{e[1]:.1f}, {e[2]:.1f}] \\\\")
e = boot(modes["vision"] - modes["text_only"]); num["base_modes"]["MG_rot0"] = e
open("paper/tables/base_modes.tex", "w").write("\n".join(lines) + "\n")

# ---------- Table: per technique (CircularEval, seed-pooled) ----------
lines = []
b_c, r1_c, r2_c = (scores(pooled(n, "circ")) for n in ("Base", "R1", "R2"))
for t in sorted(TRAIN_PANELS, key=TRAIN_PANELS.get, reverse=True):
    mask = cat == t
    nq, ni = int(mask.sum()), len(set(ph[mask]))
    dv = boot(r2_c["vision"] - r1_c["vision"], mask)
    dm = boot(r2_c["MG"] - r1_c["MG"], mask)
    num["technique"][t] = {"n_q": nq, "n_img": ni, "train": TRAIN_PANELS[t],
                           "base_vision": float(b_c["vision"][mask].mean()), "base_MG": float(b_c["MG"][mask].mean()),
                           "R2-R1_vision": dv, "R2-R1_MG": dm}
    lines.append(f"{t} & {nq} & {ni} & {TRAIN_PANELS[t]:,} & {b_c['vision'][mask].mean():.1f} & "
                 f"{tex(format(b_c['MG'][mask].mean(), '+.1f'))} & {ci(dv)} & {ci(dm)} \\\\")
open("paper/tables/technique.tex", "w").write("\n".join(lines) + "\n")

# ---------- Controls: appended to the delta table below a rule ----------
rng = np.random.default_rng(0)
num["controls"] = {}
for metric in ("circ", "mean"):
    for a, b in CONTROLS:
        sa, sb = scores(pooled(a, metric)), scores(pooled(b, metric))
        for key in ("vision", "text", "MG"):
            num["controls"][f"{a}-{b}_{metric}_{key}"] = boot(sa[key] - sb[key])
for a, b in CONTROLS:  # per seed (same-seed pairing; Base has one run), CircularEval MG only
    nb = len(per_seed[b])
    num["controls"][f"{a}-{b}_circ_MG_per_seed"] = [
        boot(scores(per_seed[a][i]["circ"])["MG"] - scores(per_seed[b][i if nb > 1 else 0]["circ"])["MG"]) for i in range(3)]
lines = [r"\midrule"]
for a, b in CONTROL_ROWS:
    cells = []
    for key in ("vision", "text", "MG"):
        e = num["controls"][f"{a}-{b}_circ_{key}"]
        cells.append(ci(e) + (r"$^\ast$" if e[1] > 0 or e[2] < 0 else ""))
    lines.append(f"{a} $-$ {b} & " + " & ".join(cells) + r" \\")
open("paper/tables/deltas.tex", "a").write("\n".join(lines) + "\n")

json.dump(num, open("results/paper_numbers.json", "w"), indent=1)

# ---------- Figures ----------
plt.rcParams.update({"font.family": "serif", "font.size": 7.5, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "pdf.fonttype": 42})

# Fig. 1: forest plot, CircularEval, three comparisons x three metrics
comps = [("R1", "Base"), ("R2", "R1"), ("R2v", "R2")]
fig, axes = plt.subplots(1, 3, figsize=(3.5, 1.55), sharey=True)
for ax, key, title in zip(axes, ("vision", "text", "MG"), ("Vision", "No image", "Multimodal gain")):
    ax.axvline(0, color=INK2, lw=0.6, ls=(0, (3, 2)), zorder=0)
    ax.grid(axis="x", color=GRID, lw=0.5); ax.set_axisbelow(True)
    for y, (a, b) in enumerate(comps):
        col = C[f"{a}-{b}"]
        for j, s in enumerate(num["per_seed_deltas"][f"{a}-{b}_circ_{key}"]):
            ax.plot(s[0], y + 0.22, "o", ms=3.2, mfc="white", mec=col, mew=0.9)
        e = num["deltas"][f"{a}-{b}_circ_{key}"]
        ax.plot([e[1], e[2]], [y - 0.1, y - 0.1], color=col, lw=2, solid_capstyle="round")
        ax.plot(e[0], y - 0.1, "D", ms=4.2, color=col, mec="white", mew=0.6)
    ax.set_title(title, fontsize=7.5, pad=3)
    ax.set_xlim(-5, 5.5); ax.set_xticks([-4, 0, 4])
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
axes[0].set_yticks(range(3)); axes[0].set_yticklabels([f"{a}$-${b}" for a, b in comps])
axes[0].set_ylim(2.6, -0.6)
fig.supxlabel("Paired difference (pp), CircularEval", fontsize=7.5, y=0.02)
h = [plt.Line2D([], [], marker="o", ls="", ms=3.2, mfc="white", mec=INK2, label="single seed"),
     plt.Line2D([], [], marker="D", ls="-", lw=2, ms=4.2, color=INK2, mec="white", label="3 seeds pooled, 95% CI")]
fig.tight_layout(pad=0.3, w_pad=0.6, rect=(0, 0.1, 1, 1))
fig.legend(handles=h, loc="lower center", ncol=2, frameon=False, fontsize=6.8, bbox_to_anchor=(0.55, -0.1))
fig.savefig("paper/figs/forest.pdf", bbox_inches="tight"); fig.savefig("paper/figs/forest.png", dpi=200, bbox_inches="tight")

# Fig. 2: per-technique R2-R1 (seed-pooled), techniques ordered by training panels
techs = sorted(TRAIN_PANELS, key=TRAIN_PANELS.get, reverse=True)
fig, axes = plt.subplots(1, 2, figsize=(3.5, 2.0), sharey=True)
for ax, key, title in zip(axes, ("vision", "MG"), ("Vision", "Multimodal gain")):
    ax.axvline(0, color=INK2, lw=0.6, ls=(0, (3, 2)), zorder=0)
    ax.grid(axis="x", color=GRID, lw=0.5); ax.set_axisbelow(True)
    for y, t in enumerate(techs):
        e = num["technique"][t][f"R2-R1_{key}"]
        ax.plot([e[1], e[2]], [y, y], color=C["R2-R1"], lw=1.6, solid_capstyle="round", alpha=0.6)
        ax.plot(e[0], y, "o", ms=3.8, color=C["R2-R1"], mec="white", mew=0.5)
    e = num["deltas"][f"R2-R1_circ_{key}"]
    y = len(techs) + 0.3
    ax.plot([e[1], e[2]], [y, y], color=INK, lw=1.6, solid_capstyle="round")
    ax.plot(e[0], y, "D", ms=4, color=INK, mec="white", mew=0.5)
    ax.set_title(title, fontsize=7.5, pad=3); ax.set_xlim(-7, 17); ax.set_xticks([-5, 0, 5, 10, 15])
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
axes[0].set_yticks(list(range(len(techs))) + [len(techs) + 0.3])
axes[0].set_yticklabels([f"{t} ({TRAIN_PANELS[t]:,})" for t in techs] + ["All"], fontsize=6.5)
axes[0].set_ylim(len(techs) + 0.9, -0.7)
fig.supxlabel("R2$-$R1 (pp), CircularEval, 3 seeds pooled", fontsize=7.5, y=0.02)
fig.tight_layout(pad=0.3, w_pad=0.8)
fig.savefig("paper/figs/technique.pdf", bbox_inches="tight"); fig.savefig("paper/figs/technique.png", dpi=200, bbox_inches="tight")
print("written: paper/tables/{main,deltas,base_modes,technique}.tex, paper/figs/{forest,technique}.pdf, results/paper_numbers.json")
