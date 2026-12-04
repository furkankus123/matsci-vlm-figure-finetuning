"""Exploratory case study (NOT part of the paper yet): base vs R1 vs R2 on the 13 micrographs of
the author's MSc thesis (Fig. 4.1-4.4: SEM of raw powders and composites, optical micrographs).

Each model answers two prompts per image; answers are written blinded (labels A/B/C shuffled per
image) to grading.html / grading.csv for the domain expert, with the key in key.json.

Run from the project root (eval env, GPU free):
  .venv/Scripts/python case_study_thesis/run_case_study.py
"""
import glob, html, json, os, random, sys

import torch
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

sys.path.insert(0, "scripts")
from gen_subjective_matqna import generate  # same decoding as the subjective MatQnA answers

OUT = "case_study_thesis"
BASE = "Qwen/Qwen2.5-VL-3B-Instruct"
MODELS = {"base": None, "R1": "checkpoints/r1_cephalo", "R2": "checkpoints/r2_matscifig_20k"}  # seed 42
PROMPTS = {
    "train_prompt": "Interpret this characterization image.",  # R2's training prompt: favours R2
    "neutral": "Which characterization technique produced this image, and what does it show about the "
               "material (morphology, phases, particle size, dispersion)? Answer in 3-4 sentences.",
}
images = sorted(glob.glob(f"{OUT}/images/*"))
processor = AutoProcessor.from_pretrained(BASE)
answers = {}  # (image, prompt, model) -> text
for name, adapter in MODELS.items():
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(BASE, dtype="auto", device_map="auto")
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    for img_path in images:
        img = Image.open(img_path).convert("RGB")
        for pk, prompt in PROMPTS.items():
            ans, n_tok = generate(model, processor, prompt, [img], 896, 256)
            answers[(os.path.basename(img_path), pk, name)] = ans
            print(name, os.path.basename(img_path), pk, n_tok, flush=True)
    del model; torch.cuda.empty_cache()

json.dump([{"image": i, "prompt": p, "model": m, "answer": a} for (i, p, m), a in answers.items()],
          open(f"{OUT}/answers_unblinded.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

# blinded grading sheet: random A/B/C per (image, prompt)
rng = random.Random(0)
key, rows, cards = {}, [], []
for img_path in images:
    im = os.path.basename(img_path)
    for pk in PROMPTS:
        order = list(MODELS); rng.shuffle(order)
        for lab, m in zip("ABC", order):
            key[f"{im}|{pk}|{lab}"] = m
            rows.append([im, pk, lab, "", "", "", "", ""])
        cards.append(f"<section><h3>{im} &mdash; {pk}</h3><img src='images/{im}'><p><i>{html.escape(PROMPTS[pk])}</i></p>"
                     + "".join(f"<div class='a'><b>{lab}.</b> {html.escape(answers[(im, pk, m)])}</div>"
                               for lab, m in zip("ABC", order)) + "</section>")
json.dump(key, open(f"{OUT}/key.json", "w"), indent=1)
with open(f"{OUT}/grading.csv", "w", encoding="utf-8") as f:
    f.write("image,prompt,label,technique_correct(0/1),content_correct(0-2),hallucination(0/1),overall(1-5),note\n")
    for r in rows:
        f.write(",".join(r) + "\n")
open(f"{OUT}/grading.html", "w", encoding="utf-8").write(
    "<!doctype html><meta charset='utf-8'><title>Thesis micrograph case study</title><style>"
    "body{font:15px/1.5 system-ui;max-width:900px;margin:24px auto;padding:0 16px}"
    "img{max-width:100%;max-height:420px;border:1px solid #ccc}.a{margin:8px 0;padding:8px;background:#f4f4f4}"
    "</style><h1>Blinded answers</h1><p>Grade each answer in grading.csv. The model behind each letter is in key.json "
    "(do not open it before grading).</p>" + "".join(cards))
print("written", len(answers), "answers;", f"{OUT}/grading.html, grading.csv, key.json")
