"""Unblind Claude's grades (grades_claude.py) with key.json; write grading_claude.csv, summary_claude.json
and grading_filled.html (self-contained, images embedded). The blank grading.html/.csv stay for the author."""
import base64, html, json, mimetypes, os, re
from collections import defaultdict
from grades_claude import G

key = json.load(open("key.json"))
ans = {(a["image"], a["prompt"], a["model"]): a["answer"] for a in json.load(open("answers_unblinded.json", encoding="utf-8"))}
TRUTH = {"4.1": "SEM, raw carbon powders (thesis: a) CNT, b) graphene)", "4.2": "SEM, raw metal powders (thesis: a) Fe, b) FeMnSi, c) FeNiCo)",
         "4.3": "SEM, epoxy composite surfaces at 100-250x (Fe-CNT, Fe-graphene, FeMnSi-CNT, FeNiCo-CNT/graphene)",
         "4.4": "Optical microscopy, epoxy composites (same four samples); dark round features = particles/agglomerates or voids"}
rows, agg = [], defaultdict(lambda: defaultdict(list))
for (im, pk, lab), (t, c, h, o, note) in G.items():
    m = key[f"{im}|{pk}|{lab}"]
    rows.append((im, pk, lab, m, t, c, h, o, note))
    for grp in (pk, "all", "SEM (Fig 4.1-4.3)" if not im.startswith("fig4.4") else "optical (Fig 4.4)"):
        for k, v in zip(("tech", "content", "halluc", "overall"), (t, c, h, o)):
            agg[(m, grp)][k].append(v)
assert len(rows) == 78
summ = {f"{m}|{g}": {k: sum(v) / len(v) for k, v in d.items()} | {"n": len(d["tech"])} for (m, g), d in agg.items()}
json.dump(summ, open("summary_claude.json", "w"), indent=1)
with open("grading_claude.csv", "w", encoding="utf-8") as f:
    f.write("image,prompt,label,model,technique_correct(0/1),content_correct(0-2),hallucination(0/1),overall(1-5),note\n")
    for r in rows:
        f.write(",".join(map(str, r[:8])) + ',"' + r[8].replace('"', "'") + '"\n')

groups = ["all", "train_prompt", "neutral", "SEM (Fig 4.1-4.3)", "optical (Fig 4.4)"]
def cell(m, g, k, pct=False):
    v = summ[f"{m}|{g}"][k]; return f"{v*100:.0f}%" if pct else f"{v:.2f}"
tab = "<table><tr><th>Subset</th><th>Model</th><th>n</th><th>Technique correct</th><th>Content (0-2)</th><th>Hallucination</th><th>Overall (1-5)</th></tr>"
for g in groups:
    for m in ("base", "R1", "R2"):
        tab += f"<tr><td>{g}</td><td><b>{m}</b></td><td>{summ[f'{m}|{g}']['n']}</td><td>{cell(m,g,'tech',1)}</td><td>{cell(m,g,'content')}</td><td>{cell(m,g,'halluc',1)}</td><td>{cell(m,g,'overall')}</td></tr>"
tab += "</table>"
cards = []
for im in sorted({r[0] for r in rows}):
    p = f"images/{im}"; uri = f"data:{mimetypes.guess_type(p)[0]};base64," + base64.b64encode(open(p, "rb").read()).decode()
    fig = re.search(r"fig(4\.\d)", im).group(1)
    sec = f"<section><h3>{im}</h3><img src='{uri}'><p class='t'><b>Ground truth:</b> {html.escape(TRUTH[fig])}</p>"
    for pk in ("train_prompt", "neutral"):
        sec += f"<h4>{'Prompt: Interpret this characterization image.' if pk == 'train_prompt' else 'Prompt: technique + what it shows (3-4 sentences)'}</h4>"
        for r in sorted((r for r in rows if r[0] == im and r[1] == pk), key=lambda r: r[2]):
            _, _, lab, m, t, c, h, o, note = r
            sec += (f"<div class='a'><div class='g'><b>{lab} = {m}</b> &middot; technique {'✓' if t else '✗'} &middot; content {c}/2 &middot; "
                    f"{'<span class=h>hallucination</span>' if h else 'no hallucination'} &middot; overall <b>{o}/5</b><br><i>{html.escape(note)}</i></div>"
                    f"{html.escape(ans[(im, pk, m)])}</div>")
    cards.append(sec + "</section>")
open("grading_filled.html", "w", encoding="utf-8").write(
    "<!doctype html><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'><title>Thesis micrograph case study - graded</title><style>"
    "body{font:15px/1.5 system-ui;max-width:900px;margin:20px auto;padding:0 12px;color:#191919}img{max-width:100%;max-height:380px;border:1px solid #ccc}"
    ".a{margin:8px 0;padding:8px;background:#f4f4f4;border-radius:6px}.g{margin-bottom:4px;font-size:13px}.h{color:#b3261e;font-weight:600}"
    "table{border-collapse:collapse;font-size:13px;width:100%}td,th{border:1px solid #ddd;padding:3px 6px;text-align:right}td:nth-child(-n+2),th:nth-child(-n+2){text-align:left}"
    ".t{font-size:13px;background:#eef4fb;padding:6px}</style><h1>Thesis micrograph case study &mdash; graded</h1>"
    "<p>13 micrographs from the MSc thesis (Fig. 4.1&ndash;4.4), base Qwen2.5-VL-3B vs R1 (Cephalo) vs R2 (MatSciFig), seed 42, two prompts each. "
    "Graded blind by Claude (labels A/B/C only, key opened afterwards). Exploratory; not part of the paper.</p>"
    "<p><b>Rubric.</b> Technique: named correctly (SEM for 4.1&ndash;4.3, optical microscopy for 4.4). Content: 0 boilerplate/wrong, 1 one correct image-specific observation, "
    "2 specific and mostly correct. Hallucination: invents sample identity, process or test conditions. Overall 1&ndash;5.</p>" + tab + "".join(cards))
for g in groups:
    print(g); [print(f"  {m:5s}", {k: round(v, 2) for k, v in summ[f'{m}|{g}'].items()}) for m in ("base", "R1", "R2")]
