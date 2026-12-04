"""Unblind the author's grades (grading.csv, saved by Excel with stray quotes/semicolons) with key.json,
summarise per model, and compare with Claude's blind grades (grades_claude.py). Writes grading_user.csv,
summary_user.json and agreement_user_vs_claude.json."""
import csv, json
from collections import defaultdict
import numpy as np
from grades_claude import G

key = json.load(open("key.json"))
U = {}
for line in open("grading.csv", encoding="utf-8-sig").read().splitlines()[1:]:
    p = line.lstrip('"').split(",", 7)
    note = p[7].rstrip(';"').replace('""', '"').strip('"') if len(p) > 7 else ""
    U[(p[0], p[1], p[2])] = (*map(int, p[3:7]), note)
assert len(U) == 78 and set(U) == set(G)
K = ("tech", "content", "halluc", "overall")
agg = defaultdict(lambda: defaultdict(list))
with open("grading_user.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f); w.writerow(["image", "prompt", "label", "model", *K, "note"])
    for (im, pk, lab), v in sorted(U.items()):
        m = key[f"{im}|{pk}|{lab}"]; w.writerow([im, pk, lab, m, *v])
        for g in ("all", pk, "optical (Fig 4.4)" if im.startswith("fig4.4") else "SEM (Fig 4.1-4.3)"):
            for k, x in zip(K, v[:4]): agg[(m, g)][k].append(x)
summ = {f"{m}|{g}": {k: float(np.mean(v)) for k, v in d.items()} | {"n": len(d["tech"])} for (m, g), d in agg.items()}
json.dump(summ, open("summary_user.json", "w"), indent=1)
claude = json.load(open("summary_claude.json"))
for g in ("all", "train_prompt", "neutral", "SEM (Fig 4.1-4.3)", "optical (Fig 4.4)"):
    print(g)
    for m in ("base", "R1", "R2"):
        u, c = summ[f"{m}|{g}"], claude[f"{m}|{g}"]
        print(f"  {m:5s} n={u['n']:2d} " + "  ".join(f"{k} {u[k]:.2f} (C {c[k]:.2f})" for k in K))
ks = sorted(U)
agree = {}
for i, k in enumerate(K):
    a, b = np.array([U[x][i] for x in ks]), np.array([G[x][i] for x in ks])
    agree[k] = {"exact": float((a == b).mean()), "pearson": float(np.corrcoef(a, b)[0, 1])}
# per-image-prompt ranking agreement: does each rater put the same model on top?
json.dump(agree, open("agreement_user_vs_claude.json", "w"), indent=1)
print("agreement", {k: {kk: round(vv, 2) for kk, vv in v.items()} for k, v in agree.items()})
