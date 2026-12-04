"""Generate answers for a fixed-seed sample of MatQnA subjective (open-ended) questions.

The output is scored later with an LLM-as-judge against `scholar_reference_answer`.
The sample (rows) depends only on --n and --seed, so every model is judged on the same questions.

Example:
  python scripts/gen_subjective_matqna.py --dataset data/raw/matQnA/matQnA.parquet \
      --n 100 --out results/subjective_3b
"""

import argparse
import json
import os

import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

from eval_matqna import decode_images


@torch.inference_mode()
def generate(model, processor, question, images, max_side, max_new_tokens):
    imgs = []
    for img in images:
        if max(img.size) > max_side:
            img = img.copy()
            img.thumbnail((max_side, max_side))
        imgs.append(img)
    content = [{"type": "image"} for _ in imgs] + [{"type": "text", "text": question.strip()}]
    text = processor.apply_chat_template([{"role": "user", "content": content}],
                                         tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=imgs or None, return_tensors="pt").to(model.device)
    out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    gen = out[0, inputs["input_ids"].shape[1]:]
    return processor.decode(gen, skip_special_tokens=True).strip(), int(gen.shape[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-VL-3B-Instruct")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--dataset", default="data/raw/matQnA/matQnA.parquet")
    ap.add_argument("--modes", nargs="+", default=["vision"], choices=["vision", "text_only"])
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-side", type=int, default=896)
    ap.add_argument("--max-new-tokens", type=int, default=384)
    ap.add_argument("--out", default="results/subjective")
    args = ap.parse_args()

    df = pd.read_parquet(args.dataset)
    sub = df[df["qa_type"].str.lower() == "subjective"].sample(n=args.n, random_state=args.seed)
    os.makedirs(args.out, exist_ok=True)

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(args.model, dtype="auto", device_map="auto")
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()
    processor = AutoProcessor.from_pretrained(args.model)

    for mode in args.modes:
        path = os.path.join(args.out, f"answers_{mode}.jsonl")
        n_truncated = 0
        with open(path, "w", encoding="utf-8") as f:
            for row, r in tqdm(sub.iterrows(), total=len(sub), desc=mode):
                images = decode_images(r["images"]) if mode == "vision" else []
                ans, n_tok = generate(model, processor, r["question"], images,
                                      args.max_side, args.max_new_tokens)
                n_truncated += n_tok >= args.max_new_tokens
                rec = {"row": int(row), "mode": mode, "category": r["category"], "type": r["type"],
                       "question": r["question"], "reference": r["scholar_reference_answer"],
                       "answer": ans, "n_tokens": n_tok}
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"{mode}: wrote {len(sub)} answers to {path} ({n_truncated} hit max_new_tokens)")
    print("categories:", sub["category"].value_counts().to_dict())


if __name__ == "__main__":
    main()
