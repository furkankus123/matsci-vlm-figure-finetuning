"""Panel-level leakage check: does any selected MatSciFig panel appear inside a MatQnA figure?

MatQnA images are whole multi-panel figures; MatSciFig images are single panels, so whole-image
hashes cannot match them. This script:
  1. embeds every selected MatSciFig panel with DINOv2 (CLS token, letterboxed to 224x224);
  2. embeds multi-scale sliding-window crops of every unique MatQnA figure;
  3. for each figure keeps the --top-k panels with the highest crop-panel cosine similarity;
  4. verifies each candidate with SIFT + ratio test + RANSAC (partial affine) and counts inliers.
Positive control: synthetic 2x2 and 3x3 figures built from random selected panels (downscaled to
MatQnA size, JPEG-recompressed) go through the same pipeline; their recall calibrates the result.

Writes results/leakage/panel_candidates.csv, panel_summary.json, and
data/processed/matscifig_dinov2s.npy (+ _index.parquet).

Example:
  python scripts/leakage_panels.py --top-k 50 --workers 6
"""

import argparse
import io
import json
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(__file__))
from eval_matqna import decode_images  # noqa: E402

SIZE = 224
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
GRIDS = [1, 2, 3, 4]  # window = 1/g of width (and independently of height), stride half a window


def letterbox(img, size=SIZE):
    img = img.convert("RGB")
    w, h = img.size
    s = size / max(w, h)
    img = img.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BILINEAR)
    canvas = Image.new("RGB", (size, size), "white")
    canvas.paste(img, ((size - img.size[0]) // 2, (size - img.size[1]) // 2))
    return np.asarray(canvas)


def crops(img):
    w, h = img.size
    out = []
    for gx in GRIDS:
        for gy in GRIDS:
            cw, ch = w / gx, h / gy
            for ix in range(2 * gx - 1):
                for iy in range(2 * gy - 1):
                    x0, y0 = ix * cw / 2, iy * ch / 2
                    out.append(letterbox(img.crop((round(x0), round(y0), round(x0 + cw), round(y0 + ch)))))
    return out


def open_panel(raw_bytes, draft=None):
    img = Image.open(io.BytesIO(raw_bytes))
    if draft:
        img.draft("RGB", draft)
    return img


def iter_rows(path, rows):
    """Yield (shard_row, image_bytes) for the wanted rows of a local shard."""
    rows, start = set(rows), 0
    f = pq.ParquetFile(path)
    for g in range(f.metadata.num_row_groups):
        n = f.metadata.row_group(g).num_rows
        want = [r for r in range(start, start + n) if r in rows]
        if want:
            col = f.read_row_group(g, columns=["image"]).column("image")
            for r in want:
                yield r, col[r - start]["bytes"].as_py()
        start += n


def prep_shard(task):
    path, rows = task
    ids, arrs = [], []
    for r, b in iter_rows(path, rows):
        try:
            arrs.append(letterbox(open_panel(b, (2 * SIZE, 2 * SIZE))))
            ids.append(r)
        except Exception:
            pass
    return ids, np.stack(arrs) if arrs else np.zeros((0, SIZE, SIZE, 3), np.uint8)


class Embedder:
    def __init__(self, name="facebook/dinov2-small"):
        from transformers import AutoModel
        self.model = AutoModel.from_pretrained(name, dtype=torch.float16).cuda().eval()

    @torch.no_grad()
    def __call__(self, arrs, bs=256):
        out = []
        for i in range(0, len(arrs), bs):
            x = (arrs[i:i + bs].astype(np.float32) / 255 - MEAN) / STD
            x = torch.from_numpy(x).permute(0, 3, 1, 2).cuda().half()
            e = self.model(pixel_values=x).pooler_output.float()
            out.append(torch.nn.functional.normalize(e, dim=-1).cpu().numpy().astype(np.float16))
        return np.concatenate(out) if out else np.zeros((0, 384), np.float16)


def gray_for_sift(img, max_side):
    g = np.asarray(img.convert("L"))
    s = max_side / max(g.shape)
    if s < 1:
        g = cv2.resize(g, (round(g.shape[1] * s), round(g.shape[0] * s)), interpolation=cv2.INTER_AREA)
    return g


def sift_inliers(sift, kd_a, kd_b, ratio=0.75):
    (ka, da), (kb, db) = kd_a, kd_b
    if da is None or db is None or len(ka) < 3 or len(kb) < 3:
        return 0, 0, None
    m = cv2.BFMatcher(cv2.NORM_L2).knnMatch(da, db, k=2)
    good = [p[0] for p in m if len(p) == 2 and p[0].distance < ratio * p[1].distance]
    # One-to-one: many panel keypoints matching one figure keypoint let RANSAC fit a
    # degenerate near-zero-scale transform with hundreds of "inliers".
    best = {}
    for g in good:
        if g.trainIdx not in best or g.distance < best[g.trainIdx].distance:
            best[g.trainIdx] = g
    good = list(best.values())
    if len(good) < 4:
        return len(good), 0, None
    src = np.float32([ka[g.queryIdx].pt for g in good])
    dst = np.float32([kb[g.trainIdx].pt for g in good])
    M, mask = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=4.0)
    if M is None or not 0.05 <= float(np.hypot(M[0, 0], M[1, 0])) <= 3.0:
        return len(good), 0, None
    return len(good), int(mask.sum()), M


def warp_ncc(panel_gray, fig_gray, M, min_area=0.01):
    """Pixel correlation between the panel warped into the figure and the figure region it covers.
    Axis-label keypoints can give consistent transforms for unrelated plots; their NCC stays low."""
    if M is None:
        return float("nan")
    h, w = fig_gray.shape
    warped = cv2.warpAffine(panel_gray.astype(np.float32), M, (w, h), flags=cv2.INTER_AREA)
    mask = cv2.warpAffine(np.ones_like(panel_gray, np.float32), M, (w, h)) > 0.99
    if mask.sum() < min_area * h * w:
        return float("nan")
    a, b = warped[mask], fig_gray[mask].astype(np.float32)
    if a.std() < 1e-3 or b.std() < 1e-3:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def figure_feats(fig_imgs):
    """{key: (gray_x2, (keypoints, descriptors))}; small figures are upscaled x2 for keypoints."""
    sift = cv2.SIFT_create(nfeatures=4000)
    out = {}
    for k, im in fig_imgs.items():
        g = cv2.resize(gray_for_sift(im, 10_000), None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        out[k] = (g, sift.detectAndCompute(g, None))
    return out


def verify_shard(task):
    """task = (path, {shard_row: [fig_key, ...]}, fig_png_bytes {fig_key: bytes})."""
    path, wanted, fig_bytes = task
    sift = cv2.SIFT_create(nfeatures=2000)
    figs = figure_feats({k: Image.open(io.BytesIO(b)) for k, b in fig_bytes.items()})
    out = []
    for r, b in iter_rows(path, list(wanted)):
        pg = gray_for_sift(open_panel(b), 800)
        kd = sift.detectAndCompute(pg, None)
        for k in wanted[r]:
            fg, fkd = figs[k]
            n_good, n_in, M = sift_inliers(sift, kd, fkd)
            ncc = warp_ncc(pg, fg, M) if n_in >= 8 else float("nan")
            out.append((r, k, n_good, n_in, ncc))
    return out


def png_bytes(img):
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def synthetic_figures(sel, raw_dir, n_each, seed):
    """Grid figures from random selected panels, sized like MatQnA (500 px wide), JPEG q85."""
    rng = random.Random(seed)
    specs = [(2, 2)] * n_each + [(3, 3)] * n_each
    picks = sel.sample(n=sum(a * b for a, b in specs), random_state=seed)
    by_shard = picks.groupby("shard")["shard_row"].apply(list).to_dict()
    imgs = {}
    for s, rows in by_shard.items():
        for r, b in iter_rows(os.path.join(raw_dir, s), rows):
            imgs[(s, r)] = open_panel(b).convert("RGB")
    keys = list(zip(picks["shard"], picks["shard_row"]))
    rng.shuffle(keys)
    figs, planted, i = {}, [], 0
    for f, (gx, gy) in enumerate(specs):
        W, H = 500, 416
        canvas = Image.new("RGB", (W, H), "white")
        cw, ch = W // gx, H // gy
        for ix in range(gx):
            for iy in range(gy):
                s, r = keys[i]
                i += 1
                p = imgs[(s, r)].copy()
                p.thumbnail((cw - 8, ch - 8))
                canvas.paste(p, (ix * cw + 4, iy * ch + 4))
                planted.append((f"syn{f}", s, r, f"{gx}x{gy}"))
        buf = io.BytesIO()
        canvas.save(buf, format="JPEG", quality=85)
        figs[f"syn{f}"] = Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
    return figs, pd.DataFrame(planted, columns=["fig", "shard", "shard_row", "grid"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selection", default="data/processed/matscifig_selection.parquet")
    ap.add_argument("--raw-dir", default="data/raw/MatSciFig")
    ap.add_argument("--matqna", default="data/raw/matQnA/matQnA.parquet")
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--n-synthetic", type=int, default=10, help="per grid size (2x2 and 3x3)")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--emb-out", default="data/processed/matscifig_dinov2s.npy")
    ap.add_argument("--out-dir", default="results/leakage")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    t0 = time.time()
    log = lambda m: print(f"[{time.time() - t0:5.0f}s] {m}", flush=True)

    sel = pd.read_parquet(args.selection)
    tasks = [(os.path.join(args.raw_dir, s), g["shard_row"].tolist()) for s, g in sel.groupby("shard")]
    emb = Embedder()

    # 1. Panel embeddings (cached).
    idx_path = args.emb_out.replace(".npy", "_index.parquet")
    if os.path.exists(args.emb_out) and os.path.exists(idx_path):
        P = np.load(args.emb_out)
        pidx = pd.read_parquet(idx_path)
        log(f"loaded {len(P)} cached panel embeddings")
    else:
        parts, ids = [], []
        with ProcessPoolExecutor(args.workers) as ex:
            for i, ((path, _), (rows, arrs)) in enumerate(zip(tasks, ex.map(prep_shard, tasks))):
                shard = os.path.relpath(path, args.raw_dir).replace("\\", "/")
                parts.append(emb(arrs))
                ids += [(shard, r) for r in rows]
                if (i + 1) % 10 == 0:
                    log(f"embedded {i + 1}/{len(tasks)} shards")
        P = np.concatenate(parts)
        pidx = pd.DataFrame(ids, columns=["shard", "shard_row"])
        np.save(args.emb_out, P)
        pidx.to_parquet(idx_path, index=False)
        log(f"embedded {len(P)} panels")

    # 2. Figures: unique MatQnA images + synthetic controls.
    q = pd.read_parquet(args.matqna, columns=["images", "category"])
    codes, uniq = pd.factorize(q["images"])
    figs = {f"mq{c}": decode_images(uniq[c])[0] for c in range(len(uniq))}
    fig_rows = {f"mq{c}": np.nonzero(codes == c)[0].tolist() for c in range(len(uniq))}
    syn, planted = synthetic_figures(sel, args.raw_dir, args.n_synthetic, args.seed)
    figs.update(syn)
    log(f"{len(uniq)} MatQnA figures + {len(syn)} synthetic")

    # 3. Retrieval: max over crops of cosine similarity, top-k panels per figure.
    Pt = torch.from_numpy(P).cuda()
    cand = []
    for k, img in figs.items():
        C = torch.from_numpy(emb(np.stack(crops(img)))).cuda()
        best = (C @ Pt.T).float().max(dim=0).values
        val, ind = best.topk(args.top_k)
        cand += [(k, rank, float(v), int(j)) for rank, (v, j) in enumerate(zip(val.tolist(), ind.tolist()))]
    cand = pd.DataFrame(cand, columns=["fig", "rank", "cos", "_j"]).join(pidx, on="_j").drop(columns="_j")
    log(f"{len(cand)} candidates")

    # 4. SIFT verification, one task per shard.
    fig_png = {k: png_bytes(im) for k, im in figs.items()}
    vtasks = []
    for s, g in cand.groupby("shard"):
        wanted = g.groupby("shard_row")["fig"].apply(list).to_dict()
        needed = {k for ks in wanted.values() for k in ks}
        vtasks.append((os.path.join(args.raw_dir, s), wanted, {k: fig_png[k] for k in needed}))
    res = []
    with ProcessPoolExecutor(args.workers) as ex:
        for (path, _, _), out in zip(vtasks, ex.map(verify_shard, vtasks)):
            shard = os.path.relpath(path, args.raw_dir).replace("\\", "/")
            res += [(shard, *o) for o in out]
    res = pd.DataFrame(res, columns=["shard", "shard_row", "fig", "n_good", "inliers", "ncc"])
    cand = cand.merge(res, on=["shard", "shard_row", "fig"], how="left")
    cand = cand.merge(sel[["shard", "shard_row", "image_id", "panel_suffix", "technique", "split", "doi"]],
                      on=["shard", "shard_row"], how="left")
    planted["planted"] = True
    cand = cand.merge(planted[["fig", "shard", "shard_row", "planted", "grid"]],
                      on=["fig", "shard", "shard_row"], how="left")
    cand["planted"] = cand["planted"].fillna(False).astype(bool)
    cand["matqna_rows"] = [",".join(map(str, fig_rows.get(k, []))) for k in cand["fig"]]
    cand = cand.sort_values("ncc", ascending=False)
    cand.to_csv(os.path.join(args.out_dir, "panel_candidates.csv"), index=False)
    log("verification done")

    # 5. Calibration from the synthetic control.
    real = cand[cand.fig.str.startswith("mq")]
    syn_c = cand[cand.fig.str.startswith("syn")]
    hit = syn_c[syn_c.planted]
    summary = {
        "top_k": args.top_k, "panels": int(len(P)), "matqna_figures": len(uniq),
        "crops_per_figure": len(crops(next(iter(figs.values())))),
        "synthetic": {
            "planted": int(len(planted)),
            "retrieved_in_top_k": {g: int((hit.grid == g).sum()) for g in ("2x2", "3x3")},
            "planted_per_grid": planted.grid.value_counts().to_dict(),
            "planted_inliers_quantiles": hit.inliers.quantile([0, .1, .25, .5]).round(1).tolist(),
            "nonplanted_inliers_max": int(syn_c[~syn_c.planted].inliers.max()),
            "nonplanted_inliers_p999": float(syn_c[~syn_c.planted].inliers.quantile(.999)),
            "planted_ncc_quantiles": hit.ncc.quantile([0, .1, .25, .5]).round(3).tolist(),
            "planted_ncc_nan": int(hit.ncc.isna().sum()),
            "nonplanted_ncc_top5": syn_c[~syn_c.planted].ncc.nlargest(5).round(3).tolist(),
        },
        "real": {
            "inliers_max": int(real.inliers.max()),
            "inliers_quantiles_99_999": real.inliers.quantile([.99, .999]).round(1).tolist(),
            "pairs_inliers_ge": {t: int((real.inliers >= t).sum()) for t in (8, 10, 15, 20, 30)},
            "ncc_top10": real.ncc.nlargest(10).round(3).tolist(),
            "pairs_ncc_ge": {t: int((real.ncc >= t).sum()) for t in (0.5, 0.6, 0.7, 0.8, 0.9)},
        },
        "seconds": round(time.time() - t0),
    }
    with open(os.path.join(args.out_dir, "panel_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
