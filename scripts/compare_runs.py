"""Paired comparison of a fine-tuned run vs the base model on MatQnA (default rotations 2+3).

Per-question score = mean over rotations (--circular: 1 only if correct under every rotation,
as in MMBench CircularEval); deltas are paired; 95% CI from an image-cluster
bootstrap (clusters = identical MatQnA images by phash), 2,000 resamples, seed 0.

Example:
  python scripts/compare_runs.py results/r2_20k --base results/rot_3b
"""
import argparse, json, numpy as np, pandas as pd
ap=argparse.ArgumentParser(); ap.add_argument("run"); ap.add_argument("--base",default="results/rot_3b")
ap.add_argument("--subset",default="results/subsets/matqna_image_dependent_3b.json",
                help="empty string to skip (the subset was selected on base rot 0+1)")
ap.add_argument("--rotations",type=int,nargs="+",default=[2,3])
ap.add_argument("--circular",action="store_true")
args=ap.parse_args()
def load(d):
    r=[]
    for k in args.rotations:
        for m in ("vision","text_only"):
            r+=[json.loads(l) for l in open(f"{d}/rot{k}/preds_{m}.jsonl", encoding="utf-8")]
    df=pd.DataFrame(r); df["correct"]=df.correct.astype(float)
    g=df.groupby(["row","mode"]).correct
    return (g.min() if args.circular else g.mean()).unstack()
b=load(args.base); a=load(args.run)
assert (a.index==b.index).all()
ph=pd.read_parquet("data/processed/matqna_phash.parquet").set_index("row").phash
sub=set(json.load(open(args.subset))["rows"]) if args.subset else None
rng=np.random.default_rng(0)
def boot(vals, clus, n=2000):
    # image-cluster bootstrap of the mean
    u,inv=np.unique(clus,return_inverse=True)
    s=np.bincount(inv,weights=vals); c=np.bincount(inv)
    idx=rng.integers(0,len(u),(n,len(u)))
    m=s[idx].sum(1)/c[idx].sum(1)
    return vals.mean()*100,*np.percentile(m*100,[2.5,97.5])
sets=[("full",np.ones(len(a),bool))]+([("subset",a.index.isin(sub))] if sub else [])
for name,mask in sets:
    A,B=a[mask],b[mask]; cl=ph.loc[A.index].values
    print(f"\n{name} n={mask.sum()} images={len(set(cl))}")
    for lab,v in [("base vision",B.vision),("run vision",A.vision),("base text",B.text_only),("run text",A.text_only),
                  ("base MG",B.vision-B.text_only),("run MG",A.vision-A.text_only),
                  ("d vision (run-base)",A.vision-B.vision),("d text (run-base)",A.text_only-B.text_only),
                  ("d MG (run-base)",(A.vision-A.text_only)-(B.vision-B.text_only))]:
        print(f"  {lab:20s} %+.1f [%+.1f, %+.1f]"%boot(v.values,cl))
