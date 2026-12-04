"""Evaluate a Qwen2.5-VL model on MatQnA objective (multiple-choice) questions.

Modes:
  vision     - image + question (standard)
  text_only  - image removed
  shuffled   - image from a different question
  blank      - uniform gray image

Outputs (in --out):
  preds_<mode>.jsonl        per-question predictions
  summary.csv               accuracy per technique and mode, with bootstrap 95% CI
  summary.md                same table plus multimodal gain (vision - text_only)

NOTE: Column names come from the dataset viewer and are not yet verified on
the real data. Check them on first run (see CLAUDE.md).

Example:
  python scripts/eval_matqna.py --model Qwen/Qwen2.5-VL-3B-Instruct \
      --modes vision text_only --limit 20 --out results/baseline_3b
"""

import argparse
import ast
import base64
import io
import json
import os
import random
import re

import numpy as np
import pandas as pd
import torch
from datasets import load_dataset
from PIL import Image
from tqdm import tqdm
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

LETTERS = "ABCD"
PROMPT_SUFFIX = "\n\nAnswer with only the letter of the correct option (A, B, C, or D)."


LABEL_RE = re.compile(r"^\s*[A-D]\s*[.．:、)]\s*")
# List element separator: closing quote, whitespace and/or comma, opening quote.
# The closing quote is optional because a few rows lack it.
NP_SEP_LABELED = re.compile(r"""['"]?(?:\s*,\s*|\s+)['"](?=\s*[A-D]\s*[.．:、)])""")
NP_SEP = re.compile(r"""['"](?:\s*,\s*|\s+)['"]""")
TEXT_SEP = re.compile(r"\s*\n\s*(?=[B-D]\s*[.．:、)])")


def parse_choices(raw):
    """Parse MatQnA `choices` into ['A. ...', 'B. ...', ...].

    The column is a str() of a numpy array (no commas, unescaped apostrophes,
    so not a valid Python literal), sometimes without letter labels, and
    sometimes plain text with one 'A. ...' option per line.
    """
    if raw is None:
        return []
    if isinstance(raw, (list, tuple)):
        parts = [str(c) for c in raw]
    else:
        s = str(raw).strip()
        if s.startswith("[") and s.endswith("]"):
            s = s[1:-1].strip()
            if s[:1] in "'\"":
                s = s[1:]
            if s[-1:] in "'\"":
                s = s[:-1]
            parts = NP_SEP_LABELED.split(s)
            if len(parts) != len(LETTERS):
                alt = NP_SEP.split(s)
                if len(alt) == len(LETTERS) or len(parts) < 2:
                    parts = alt
        else:
            parts = TEXT_SEP.split(s)
    parts = [LABEL_RE.sub("", p.strip()) for p in parts if p.strip()]
    return [f"{LETTERS[i]}. {p}" if i < len(LETTERS) else p for i, p in enumerate(parts)]


def decode_images(raw):
    """Return a list of PIL images from a base64 string, a list of them, or PIL objects."""
    if raw is None:
        return []
    if isinstance(raw, Image.Image):
        return [raw.convert("RGB")]
    items = raw
    if isinstance(raw, str):
        s = raw.strip()
        if s.startswith("["):
            try:
                items = ast.literal_eval(s)
            except (ValueError, SyntaxError):
                items = [s]
        else:
            items = [s]
    out = []
    for it in items:
        if isinstance(it, Image.Image):
            out.append(it.convert("RGB"))
            continue
        b64 = str(it)
        if "," in b64[:100] and b64.startswith("data:"):
            b64 = b64.split(",", 1)[1]
        try:
            out.append(Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB"))
        except Exception:
            pass
    return out


def gold_letter(ans):
    m = re.search(r"\b([A-D])\b", str(ans).strip().upper())
    return m.group(1) if m else None


def pred_letter(text):
    t = text.strip().upper()
    if t[:1] in LETTERS:
        return t[0]
    m = re.search(r"\b([A-D])\b", t)
    return m.group(1) if m else None


def bootstrap_ci(correct, n_boot=1000, seed=0):
    arr = np.asarray(correct, dtype=float)
    if len(arr) == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    means = rng.choice(arr, size=(n_boot, len(arr)), replace=True).mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def load_items(dataset_name, limit, seed):
    if dataset_name.endswith(".parquet"):
        ds = load_dataset("parquet", data_files=dataset_name)
    else:
        ds = load_dataset(dataset_name)
    split = "train" if "train" in ds else list(ds.keys())[0]
    ds = ds[split]
    items = []
    for r, row in enumerate(ds):
        if str(row.get("qa_type", "")).lower() != "objective":
            continue
        gold = gold_letter(row.get("scholar_reference_answer"))
        if gold is None:
            continue
        items.append({
            "row": r,
            "question": row["question"],
            "choices": parse_choices(row.get("choices")),
            "images": decode_images(row.get("images")),
            "gold": gold,
            "category": str(row.get("category", "unknown")).lower(),
            "subtype": row.get("type"),
        })
    random.Random(seed).shuffle(items)
    if limit:
        items = items[:limit]
    for i, it in enumerate(items):
        it["idx"] = i
    return items


def rotate_options(items, k):
    """Cyclically shift option contents by k (new A = old option k) and remap gold."""
    if k % len(LETTERS) == 0:
        return
    for it in items:
        n = len(it["choices"])
        if n != len(LETTERS):
            continue
        texts = [LABEL_RE.sub("", c) for c in it["choices"]]
        texts = texts[k % n:] + texts[:k % n]
        it["choices"] = [f"{LETTERS[i]}. {t}" for i, t in enumerate(texts)]
        it["gold"] = LETTERS[(LETTERS.index(it["gold"]) - k) % n]


def build_prompt(item):
    q = item["question"].strip()
    if item["choices"]:
        q += "\n\nOptions:\n" + "\n".join(item["choices"])
    return q + PROMPT_SUFFIX


def images_for_mode(items, mode, seed):
    if mode == "vision":
        return [it["images"] for it in items]
    if mode == "text_only":
        return [[] for _ in items]
    if mode == "blank":
        return [[Image.new("RGB", (448, 448), (128, 128, 128))] if it["images"] else [] for it in items]
    if mode == "shuffled":
        # Derangement: each question gets the image(s) of a different question.
        order = list(range(len(items)))
        random.Random(seed + 1).shuffle(order)
        rolled = order[1:] + order[:1]
        mapping = dict(zip(order, rolled))
        return [items[mapping[i]]["images"] for i in range(len(items))]
    raise ValueError(mode)


@torch.inference_mode()
def answer(model, processor, prompt, images, max_side):
    content = []
    imgs = []
    for img in images:
        if max(img.size) > max_side:
            img = img.copy()
            img.thumbnail((max_side, max_side))
        imgs.append(img)
        content.append({"type": "image"})
    content.append({"type": "text", "text": prompt})
    messages = [{"role": "user", "content": content}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=imgs or None, return_tensors="pt").to(model.device)
    out = model.generate(**inputs, max_new_tokens=8, do_sample=False)
    gen = out[0, inputs["input_ids"].shape[1]:]
    return processor.decode(gen, skip_special_tokens=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-VL-3B-Instruct")
    ap.add_argument("--adapter", default=None, help="Optional LoRA adapter path")
    ap.add_argument("--dataset", default="richardhzgg/matQnA")
    ap.add_argument("--modes", nargs="+", default=["vision", "text_only"],
                    choices=["vision", "text_only", "shuffled", "blank"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-side", type=int, default=896)
    ap.add_argument("--rotate", type=int, default=0,
                    help="Cyclically shift option contents by k positions (0-3); gold is remapped")
    ap.add_argument("--out", default="results/baseline")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    items = load_items(args.dataset, args.limit, args.seed)
    rotate_options(items, args.rotate)
    n_noimg = sum(1 for it in items if not it["images"])
    print(f"Loaded {len(items)} objective questions ({n_noimg} without a decodable image)")

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model, dtype="auto", device_map="auto")
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()
    processor = AutoProcessor.from_pretrained(args.model)

    rows = []
    for mode in args.modes:
        imgs_per_item = images_for_mode(items, mode, args.seed)
        path = os.path.join(args.out, f"preds_{mode}.jsonl")
        with open(path, "w", encoding="utf-8") as f:
            for it, imgs in tqdm(zip(items, imgs_per_item), total=len(items), desc=mode):
                raw = answer(model, processor, build_prompt(it), imgs, args.max_side)
                pred = pred_letter(raw)
                rec = {"idx": it["idx"], "row": it["row"], "rotate": args.rotate,
                       "mode": mode, "category": it["category"],
                       "subtype": it["subtype"], "gold": it["gold"], "pred": pred,
                       "raw": raw, "correct": pred == it["gold"]}
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                rows.append(rec)

    df = pd.DataFrame(rows)
    summary = []
    for (mode, cat), g in list(df.groupby(["mode", "category"])) + \
            [((m, "ALL"), df[df["mode"] == m]) for m in args.modes]:
        lo, hi = bootstrap_ci(g["correct"].tolist())
        summary.append({"mode": mode, "category": cat, "n": len(g),
                        "acc": g["correct"].mean(), "ci_low": lo, "ci_high": hi,
                        "unparsed": int(g["pred"].isna().sum())})
    sdf = pd.DataFrame(summary).sort_values(["category", "mode"])
    sdf.to_csv(os.path.join(args.out, "summary.csv"), index=False)

    pivot = sdf.pivot(index="category", columns="mode", values="acc")
    if {"vision", "text_only"} <= set(pivot.columns):
        pivot["MG (vision-text_only)"] = pivot["vision"] - pivot["text_only"]
    md = pivot.round(3).to_markdown() if hasattr(pivot, "to_markdown") else pivot.round(3).to_string()
    with open(os.path.join(args.out, "summary.md"), "w", encoding="utf-8") as f:
        f.write(f"model: {args.model}  adapter: {args.adapter}  n: {len(items)}\n\n{md}\n")
    print(md)


if __name__ == "__main__":
    main()
