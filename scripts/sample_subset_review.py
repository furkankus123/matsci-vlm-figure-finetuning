"""Draw a stratified sample from a MatQnA subset and write an HTML page for manual review.

Each card shows the image, question, options (original order), the gold letter and the
model's picks in every rotation (mapped back to the original letters). The page has a
verdict per question and a button that downloads the verdicts as CSV.

Example:
  python scripts/sample_subset_review.py --subset results/subsets/matqna_image_dependent_3b.json \
      --runs results/rot_3b/rot0 results/rot_3b/rot1 results/rot_3b/rot2 results/rot_3b/rot3 \
      --n 30 --out results/subset_review
"""

import argparse
import base64
import html
import io
import json
import os
import random
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from eval_matqna import LETTERS, decode_images, parse_choices  # noqa: E402

VERDICTS = [
    ("ok_needs_image", "Gold correct, needs the image"),
    ("ok_text_enough", "Gold correct, solvable without the image"),
    ("wrong_gold", "Gold wrong"),
    ("ambiguous", "Ambiguous / more than one correct option"),
    ("bad_image", "Image unreadable / does not match the question"),
]


def reencode_png(b64):
    """Decode with PIL (as the model sees it) and re-encode; a few source PNGs do not render in browsers."""
    buf = io.BytesIO()
    decode_images(b64)[0].save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def stratified_sample(rows_by_cat, n, seed):
    """Proportional allocation with at least one item per category (largest remainder)."""
    total = sum(len(v) for v in rows_by_cat.values())
    cats = sorted(rows_by_cat)
    alloc = {c: 1 for c in cats}
    rest = n - len(cats)
    quota = {c: rest * len(rows_by_cat[c]) / total for c in cats}
    for c in cats:
        alloc[c] += int(quota[c])
    left = n - sum(alloc.values())
    for c in sorted(cats, key=lambda c: quota[c] - int(quota[c]), reverse=True)[:left]:
        alloc[c] += 1
    rng = random.Random(seed)
    out = []
    for c in cats:
        out += rng.sample(sorted(rows_by_cat[c]), min(alloc[c], len(rows_by_cat[c])))
    return out


def picks_original(run_dirs, mode):
    """{row: [(rotation, original_letter_or_None), ...]} for one mode."""
    out = {}
    for d in run_dirs:
        df = pd.read_json(os.path.join(d, f"preds_{mode}.jsonl"), lines=True)
        for r in df.itertuples():
            k = int(r.rotate)
            orig = LETTERS[(LETTERS.index(r.pred) + k) % 4] if isinstance(r.pred, str) else None
            out.setdefault(int(r.row), []).append((k, orig))
    return {row: sorted(v) for row, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", required=True)
    ap.add_argument("--runs", nargs="+", required=True, help="Rotation run dirs with row/rotate fields")
    ap.add_argument("--dataset", default="data/raw/matQnA/matQnA.parquet")
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/subset_review")
    args = ap.parse_args()

    with open(args.subset, encoding="utf-8") as f:
        subset_rows = json.load(f)["rows"]
    data = pd.read_parquet(args.dataset)
    by_cat = {}
    for r in subset_rows:
        by_cat.setdefault(data.at[r, "category"].lower(), []).append(r)
    sample = stratified_sample(by_cat, args.n, args.seed)

    vis = picks_original(args.runs, "vision")
    txt = picks_original(args.runs, "text_only")
    os.makedirs(args.out, exist_ok=True)

    records, cards = [], []
    for i, r in enumerate(sample, 1):
        row = data.loc[r]
        gold = row["scholar_reference_answer"].strip()
        choices = parse_choices(row["choices"])
        fmt_picks = lambda p: " ".join(f"r{k}:{l or '?'}" for k, l in p[r])
        records.append({"n": i, "row": r, "category": row["category"], "gold": gold,
                        "vision_picks": fmt_picks(vis), "text_only_picks": fmt_picks(txt)})
        opts = "".join(
            f'<li class="{"gold" if c[:1] == gold else ""}">{html.escape(c)}</li>' for c in choices)
        radios = "".join(
            f'<label><input type="radio" name="v{r}" value="{v}"> {html.escape(t)}</label>'
            for v, t in VERDICTS)
        cards.append(f"""
<section class="card" data-row="{r}">
  <h2>#{i} · {row['category'].upper()} · row {r}</h2>
  <p class="sub">{html.escape(str(row['type']))}</p>
  <img src="data:image/png;base64,{reencode_png(row['images'])}" alt="figure for row {r}">
  <p class="q">{html.escape(row['question'])}</p>
  <ul class="opts">{opts}</ul>
  <p class="meta">Gold: <b>{gold}</b> · vision: {fmt_picks(vis)} · text_only: {fmt_picks(txt)}
     <span class="hint">(letters refer to the original option order)</span></p>
  <div class="verdict">{radios}</div>
  <textarea name="note{r}" placeholder="Note (optional)"></textarea>
</section>""")

    pd.DataFrame(records).to_csv(os.path.join(args.out, "sample.csv"), index=False)
    page = TEMPLATE.replace("{{CARDS}}", "\n".join(cards)).replace("{{N}}", str(len(sample)))
    with open(os.path.join(args.out, "review.html"), "w", encoding="utf-8") as f:
        f.write(page)
    print(f"wrote {len(sample)} items to {args.out}/review.html and sample.csv")
    print("per category:", {c: sum(1 for r in sample if r in set(v)) for c, v in by_cat.items()})


TEMPLATE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>MatQnA Subset Review</title>
<style>
:root { --bg:#fafaf8; --fg:#1d1d1b; --muted:#6b6b66; --card:#fff; --line:#e3e2dc; --gold:#e6f4ea; --accent:#2b6cb0; }
@media (prefers-color-scheme: dark) { :root { --bg:#161615; --fg:#ecebe6; --muted:#9a9993; --card:#1f1f1d; --line:#34332f; --gold:#1e3a28; --accent:#7fb2e5; } }
body { background:var(--bg); color:var(--fg); font:15px/1.5 system-ui, sans-serif; margin:0; padding:16px; }
main { max-width:900px; margin:0 auto; }
header { position:sticky; top:0; background:var(--bg); padding:8px 0 12px; border-bottom:1px solid var(--line); z-index:1; }
h1 { font-size:20px; margin:0 0 4px; }
.card { background:var(--card); border:1px solid var(--line); border-radius:10px; padding:16px; margin:16px 0; }
.card h2 { font-size:16px; margin:0; }
.sub, .hint { color:var(--muted); font-size:13px; }
img { max-width:100%; height:auto; display:block; margin:8px auto; background:#fff; border-radius:4px; }
.opts { list-style:none; padding-left:0; }
.opts li { padding:4px 6px; border-radius:4px; margin:2px 0; }
.opts li.gold { background:var(--gold); }
.verdict { display:flex; flex-wrap:wrap; gap:6px 16px; margin:8px 0; }
textarea { width:100%; box-sizing:border-box; min-height:40px; background:var(--bg); color:var(--fg); border:1px solid var(--line); border-radius:6px; padding:6px; }
button { background:var(--accent); color:#fff; border:0; border-radius:6px; padding:8px 14px; font-size:14px; cursor:pointer; }
.card.done { border-color:var(--accent); }
</style></head>
<body><main>
<header>
  <h1>MatQnA image-dependent subset — manual review</h1>
  <span id="progress">0 / {{N}}</span> ·
  <button id="dl">Download verdicts as CSV</button>
  <p class="hint">The green row is the dataset's gold answer. Choices are kept in this browser; when done, save the CSV as results/subset_review/verdicts.csv.</p>
</header>
{{CARDS}}
</main>
<script>
const KEY = "matqna-review-v1";
let state = {};
try { state = JSON.parse(localStorage.getItem(KEY) || "{}"); } catch (e) {}
const cards = [...document.querySelectorAll(".card")];
function save() { try { localStorage.setItem(KEY, JSON.stringify(state)); } catch (e) {} }
function refresh() {
  let done = 0;
  cards.forEach(c => { const ok = !!(state[c.dataset.row] || {}).verdict; c.classList.toggle("done", ok); done += ok; });
  document.getElementById("progress").textContent = done + " / " + cards.length;
}
cards.forEach(c => {
  const row = c.dataset.row, s = state[row] || {};
  c.querySelectorAll("input[type=radio]").forEach(r => {
    if (r.value === s.verdict) r.checked = true;
    r.addEventListener("change", () => { state[row] = { ...(state[row] || {}), verdict: r.value }; save(); refresh(); });
  });
  const t = c.querySelector("textarea");
  t.value = s.note || "";
  t.addEventListener("input", () => { state[row] = { ...(state[row] || {}), note: t.value }; save(); });
});
document.getElementById("dl").addEventListener("click", () => {
  const esc = v => '"' + String(v || "").replace(/"/g, '""') + '"';
  const lines = ["row,verdict,note"].concat(cards.map(c => {
    const s = state[c.dataset.row] || {}; return [c.dataset.row, s.verdict || "", esc(s.note)].join(",");
  }));
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([lines.join("\\n")], { type: "text/csv" }));
  a.download = "verdicts.csv"; a.click();
});
refresh();
</script></body></html>
"""

if __name__ == "__main__":
    main()
