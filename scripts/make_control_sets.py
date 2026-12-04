"""Training sets for the two R2 controls (ICMLT review, 2026-12-03).

- matscifig_desc_train_8k: random 8,188 examples of the R2 20k subset (same size as R1/Cephalo,
  so R2-8k and R1 have the same number of steps).
- matscifig_desc_train_20k_shuf: the R2 20k subset with images permuted by a random derangement,
  so every caption is paired with the wrong panel (text targets unchanged).

Run from the project root:  .venv/Scripts/python scripts/make_control_sets.py
"""
import json
import numpy as np

D = "data/processed"
src = json.load(open(f"{D}/matscifig_desc_train_20k.json", encoding="utf-8"))
n_r1 = len(json.load(open(f"{D}/cephalo.json", encoding="utf-8")))
rng = np.random.default_rng(0)

sub = [src[i] for i in sorted(rng.choice(len(src), n_r1, replace=False))]
json.dump(sub, open(f"{D}/matscifig_desc_train_8k.json", "w", encoding="utf-8"), ensure_ascii=False)

perm = rng.permutation(len(src))
while (perm == np.arange(len(src))).any():  # derangement: no example keeps its own image
    fixed = np.flatnonzero(perm == np.arange(len(src)))
    j = rng.integers(len(src), size=len(fixed))
    perm[fixed], perm[j] = perm[j], perm[fixed]
shuf = [{**ex, "images": src[p]["images"], "image_from": src[p]["id"]} for ex, p in zip(src, perm)]
json.dump(shuf, open(f"{D}/matscifig_desc_train_20k_shuf.json", "w", encoding="utf-8"), ensure_ascii=False)

info = json.load(open(f"{D}/dataset_info.json", encoding="utf-8"))
for name in ("matscifig_desc_train_8k", "matscifig_desc_train_20k_shuf"):
    info[name] = {**info["matscifig_desc_train_20k"], "file_name": f"{name}.json"}
json.dump(info, open(f"{D}/dataset_info.json", "w", encoding="utf-8"), indent=1)

same_tech = np.mean([ex["technique"] == src[p]["technique"] for ex, p in zip(src, perm)])
print(f"8k: {len(sub)} examples; techniques:",
      {t: sum(e['technique'] == t for e in sub) for t in sorted({e['technique'] for e in sub})})
print(f"shuffled: {len(shuf)} examples, fixed points {(perm == np.arange(len(src))).sum()}, "
      f"same technique by chance {same_tech:.1%}")
