# Experiments log

## 2026-11-23 — Stage 2 baseline: Qwen2.5-VL-3B-Instruct (no fine-tuning) on MatQnA objective

**Setup**
- Model: `Qwen/Qwen2.5-VL-3B-Instruct`, bf16, greedy decoding, `max_new_tokens=8`, no adapter.
- Data: `richardhzgg/matQnA` (MIT), `matQnA.parquet`, all 2,219 objective questions, seed 42.
- Hardware: RTX 4070 12 GB, torch 2.11+cu128, transformers 5.24. ~7 min per image mode, ~3 min text_only.
- Prompt: question + "Options:" + four `A. …`–`D. …` lines + "Answer with only the letter…".
- Modes: `vision` (real image), `text_only` (no image), `shuffled` (image from another question), `blank` (448×448 gray).
- CIs: bootstrap 95% (2,000 resamples); MG uses a paired bootstrap over the same questions.

**Commands**
```
python scripts/eval_matqna.py --dataset data/raw/matQnA/matQnA.parquet \
    --modes vision text_only shuffled blank --out results/baseline_3b
python scripts/report_matqna.py results/baseline_3b
```

**Results** (accuracy %, [95% CI]); unparsed predictions: 0 in every mode.

| technique   |    n | vision            | text_only         | shuffled          | blank             | MG (vision - text_only)   |   always A |
|:------------|-----:|:------------------|:------------------|:------------------|:------------------|:--------------------------|-----------:|
| AFM         |  118 | 78.8 [71.2, 85.6] | 73.7 [65.3, 81.4] | 74.6 [66.1, 82.2] | 75.4 [66.9, 83.1] | +5.1 [0.0, 11.0]          |       39.8 |
| DSC         |  127 | 81.1 [74.0, 87.4] | 74.8 [66.9, 81.9] | 78.7 [71.7, 85.8] | 74.8 [66.9, 81.9] | +6.3 [0.0, 12.6]          |       33.9 |
| FTIR        |   81 | 90.1 [82.7, 96.3] | 87.7 [80.2, 93.8] | 85.2 [77.8, 92.6] | 88.9 [81.5, 95.1] | +2.5 [-3.7, 8.6]          |       45.7 |
| RAMAN       |  119 | 86.6 [79.8, 92.4] | 83.2 [76.5, 89.9] | 86.6 [80.7, 92.4] | 85.7 [79.0, 91.6] | +3.4 [-3.4, 10.1]         |       42.9 |
| SEM         |  370 | 81.6 [77.3, 85.4] | 81.6 [77.6, 85.7] | 78.1 [73.8, 82.4] | 81.9 [77.8, 85.7] | +0.0 [-3.2, 3.2]          |       33.2 |
| TEM         |  335 | 83.6 [79.7, 87.2] | 81.2 [77.0, 85.1] | 82.7 [78.5, 86.9] | 81.8 [77.6, 86.0] | +2.4 [-0.6, 5.7]          |       38.8 |
| TGA         |  143 | 83.2 [76.2, 88.8] | 79.7 [72.7, 86.0] | 76.9 [69.9, 83.2] | 81.1 [74.8, 87.4] | +3.5 [-2.8, 10.5]         |       48.3 |
| XAFS        |   97 | 81.4 [73.2, 88.7] | 76.3 [67.0, 84.5] | 77.3 [69.1, 85.6] | 77.3 [69.1, 85.6] | +5.2 [-1.0, 11.3]         |       55.7 |
| XPS         |  373 | 80.7 [76.4, 84.5] | 81.2 [77.5, 85.0] | 80.7 [76.7, 84.7] | 81.2 [76.9, 85.0] | -0.5 [-3.5, 2.7]          |       47.2 |
| XRD         |  456 | 78.3 [74.3, 82.0] | 76.3 [72.4, 80.0] | 74.3 [70.2, 78.3] | 78.1 [73.9, 81.8] | +2.0 [-0.9, 4.8]          |       42.5 |
| ALL         | 2219 | 81.6 [79.9, 83.2] | 79.5 [77.8, 81.2] | 78.9 [77.2, 80.5] | 80.4 [78.7, 82.0] | +2.0 [0.6, 3.4]           |       41.6 |

Predicted-letter distribution (vision): B 39.4%, A 37.0%, C 19.7%, D 3.9% (gold: A 41.6, B 38.4, C 18.1, D 1.8).

**Observations**
- The image adds little: overall MG = +2.0 pp [0.6, 3.4]. text_only already reaches 79.5%; blank (80.4%) is within the vision CI.
  Most objective questions can be answered from the question and option text alone.
- No technique has an MG CI clearly above zero (AFM and DSC touch 0.0). SEM and XPS show no gain at all.
- Gold letters are heavily skewed (D only 1.8%), and the model's letter distribution matches it closely.
- Implication for Stages 3–4: on the full objective set, a visual improvement from fine-tuning can move accuracy by at most a few points
  and would be hard to separate from text-knowledge gains. Consider an image-dependent subset (e.g. questions text_only gets wrong)
  and/or option-order permutation as extra controls.

**Data format notes (verified on the real parquet)**
- `images`: one base64 PNG string per question (no list, no data-URI prefix), max side 500 px. All 2,219 decode.
- `choices`: a str() of a numpy array, not a valid Python literal (no commas, unescaped apostrophes). Variants: labeled, unlabeled,
  comma-separated Python list, and plain text with one `A. …` per line. The original `ast.literal_eval` parser merged all options into
  one string for 2,101/2,219 questions; `parse_choices` was rewritten and now yields 4 options for all 2,219.
- `scholar_reference_answer`: a single letter A–D for objective questions.

## 2026-11-23 — Option rotations and an image-dependent subset (Qwen2.5-VL-3B, no fine-tuning)

**Why:** on the full objective set text_only is 79.5%, so a visual gain is hard to see. Selecting "questions text_only gets wrong"
with the same deterministic model makes base text_only 0% on the subset by construction and inflates any later change
(regression to the mean). So the subset is selected on option rotations 0+1 and evaluated on rotations 2+3.

**Setup**
- `--rotate k` cyclically shifts option contents (new A = old option k) and remaps gold. Rotation 0 = original order;
  it reproduced the earlier `baseline_3b` predictions exactly (vision and text_only, 100% identical).
- Subset: `text_only` wrong in both rotation 0 and rotation 1 → 309 / 2,219 questions,
  saved in `results/subsets/matqna_image_dependent_3b.json` (row = index in `matQnA.parquet`).
  Distribution of text_only correct over rotations 0+1: 0/2 → 309, 1/2 → 349, 2/2 → 1,561.
- Per-question score = mean over the listed rotations; bootstrap over questions (2,000), MG paired.

**Commands**
```
for k in 0 1 2 3; do python scripts/eval_matqna.py --dataset data/raw/matQnA/matQnA.parquet \
    --modes vision text_only --rotate $k --out results/rot_3b/rot$k; done
python scripts/make_subset_matqna.py results/rot_3b/rot0 results/rot_3b/rot1 \
    --out results/subsets/matqna_image_dependent_3b.json
python scripts/report_matqna.py results/rot_3b/rot2 results/rot_3b/rot3 \
    --subset results/subsets/matqna_image_dependent_3b.json --out results/rot_3b/report_subset_heldout.md
python scripts/report_matqna.py results/rot_3b/rot0 results/rot_3b/rot1 results/rot_3b/rot2 results/rot_3b/rot3 \
    --out results/rot_3b/report_all_rotations.md
```

**Full set, per rotation (ALL, accuracy %)**

| rotation | vision | text_only | MG | gold = A (%) |
|---|---|---|---|---|
| 0 | 81.6 [79.9, 83.1] | 79.5 [77.8, 81.2] | +2.0 [0.6, 3.4] | 41.6 |
| 1 | 79.3 [77.5, 81.0] | 76.9 [75.1, 78.5] | +2.4 [0.9, 3.8] | 38.4 |
| 2 | 79.7 [78.0, 81.4] | 75.6 [73.8, 77.4] | +4.1 [2.7, 5.5] | 18.1 |
| 3 | 81.1 [79.5, 82.7] | 77.2 [75.5, 79.0] | +3.8 [2.4, 5.2] | 1.8 |
| mean of 4 | 80.4 [79.0, 81.8] | 77.3 [75.9, 78.7] | +3.1 [2.1, 4.0] | 25.0 |

The predicted-letter distribution follows the gold letter under rotation, so the model is not relying on position;
the original A/B skew costs little.

**Image-dependent subset (n = 309), held-out rotations 2+3**

| technique   |   n | vision            | text_only         | MG (vision - text_only)   |
|:------------|----:|:------------------|:------------------|:--------------------------|
| AFM         |  26 | 23.1 [9.6, 38.5]  | 9.6 [1.9, 17.3]   | +13.5 [1.9, 26.9]         |
| DSC         |  19 | 39.5 [21.1, 60.5] | 13.2 [0.0, 28.9]  | +26.3 [2.6, 47.4]         |
| FTIR        |   7 | 21.4 [0.0, 50.0]  | 14.3 [0.0, 28.6]  | +7.1 [-21.4, 42.9]        |
| RAMAN       |   8 | 25.0 [0.0, 50.0]  | 12.5 [0.0, 31.2]  | +12.5 [0.0, 31.2]         |
| SEM         |  49 | 32.7 [22.4, 44.9] | 19.4 [10.2, 28.6] | +13.3 [5.1, 22.4]         |
| TEM         |  45 | 32.2 [22.2, 44.4] | 24.4 [14.4, 36.7] | +7.8 [-2.2, 17.8]         |
| TGA         |  19 | 50.0 [34.2, 65.8] | 26.3 [13.2, 42.1] | +23.7 [5.3, 42.1]         |
| XAFS        |  15 | 26.7 [10.0, 43.3] | 16.7 [3.3, 33.3]  | +10.0 [-6.7, 26.7]        |
| XPS         |  44 | 28.4 [17.0, 39.8] | 18.2 [10.2, 27.3] | +10.2 [-1.1, 22.7]        |
| XRD         |  77 | 28.6 [19.5, 38.3] | 19.5 [13.0, 27.3] | +9.1 [-0.0, 18.8]         |
| ALL         | 309 | 30.9 [26.4, 35.3] | 18.8 [15.2, 22.3] | +12.1 [7.9, 16.3]         |

For comparison: the same subset scored on the *selection* rotations 0+1 gives text_only 0.0 and MG +24.9 — the inflation
the held-out split avoids. The other 1,910 questions on rotations 2+3: vision 88.4, text_only 85.7, MG +2.7 [1.6, 3.7].

**Observations**
- On the subset the base model is near chance (25%) with the image (30.9%) and below chance without it (18.8%):
  text alone pulls it toward a specific wrong option. There is plenty of room for a visual gain here.
- n = 309 gives about ±4.5 pp CI overall; per-technique subsets are small (FTIR 7, Raman 8), so no per-technique claims on the subset.
- The subset may contain mislabeled or ambiguous items (MatQnA questions were generated by GPT-4.1, gold only spot-checked).
  A manual check of a sample is advisable before relying on it.
- Protocol for Stage 4: evaluate each fine-tuned model with `--rotate 2` and `--rotate 3` (vision, text_only; ~20 min on the 4070),
  report the full set and `--subset results/subsets/matqna_image_dependent_3b.json` side by side, always against the base model
  on the same rotations.

## 2026-11-23 — Manual review of the image-dependent subset (30 questions)

**Setup:** stratified sample (seed 0, proportional, ≥1 per technique) of the 309-question subset, reviewed by the user
with `results/subset_review/review.html` (`scripts/sample_subset_review.py`). Verdicts: `results/subset_review/verdicts.csv`.

| verdict | n |
|---|---|
| Gold correct, needs the image | 15 |
| Gold correct, solvable without the image | 3 |
| Image unreadable / does not match the question | 7 |
| Ambiguous / more than one correct option | 3 |
| Gold wrong | 2 |

- Problematic items (last three rows): 12/30 = 40% (Wilson 95% CI 24.6–57.7%). Clean and image-dependent: 15/30 = 50% (33.2–66.8%).
- Typical problems in the notes: the question refers to a technique or a reference sample that is not in the figure
  (e.g. TEM asked but the information is in the XAS panels; "fresh vs deactivated" without a fresh spectrum), peak values not
  readable at 500 px, untranslated Chinese text in options, gold contradicted by labels in the figure.
- Base model (held-out rotations 2+3): vision 33% / text_only 14% on gold-correct items (n=18) vs vision 12% / text_only 21% on
  problematic items (n=12).
- Implication: a large part of the subset is noise. A fine-tuned model's ceiling on it is far below 100%, so gains will look smaller.
  The subset stays usable for *relative* comparisons (same rows, same rotations for every model). Sample-based estimates only;
  do not drop or relabel subset rows based on 30 items.

## 2026-11-23 — Subjective answers for LLM-as-judge (Qwen2.5-VL-3B, no fine-tuning)

- `python scripts/gen_subjective_matqna.py --n 100 --out results/subjective_3b` (seed 42, vision only, greedy, max 384 new tokens).
- 100 answers in `results/subjective_3b/answers_vision.jsonl` with `row`, question, reference and answer.
  Categories: XPS 22, XRD 18, TEM 15, TGA 14, SEM 14, AFM 7, Raman 4, XAFS 3, FTIR 2, DSC 1.
- Answers are longer than references (median 88 vs 34 words); 9/100 hit the 384-token limit (truncated). ~7 s/question.
- Not scored yet; the judge (model, rubric) is still to be chosen. Use the same `--n 100 --seed 42` for every model.

## 2026-11-23 — Cephalo-Wikipedia-Materials inspection

- Downloaded to `data/raw/cephalo` (2 parquet files, ~507 MB); no license field on the card. Converted with
  `python scripts/prep_cephalo.py` to `data/processed/cephalo.json` (LLaMA-Factory sharegpt, 8,188 examples, 0 failed images).
- Every example has the same query: "What is shown in this image?". Answers: median 54 words (Idefics-2 generated).
  All images are from en.wikipedia.org (1,717 pages); small (sampled max side: median 220 px, p95 ~434 px).
- Characterization content is rare: keyword search over caption+answer finds any of SEM/TEM/XRD/XPS/Raman/FTIR/DSC/TGA/AFM/XAFS
  in only 73/8,188 (0.9%); "micrograph/microscope" in 235. Many items are generic (buildings, drawings, objects).
- Implication: Cephalo is a weak match for MatQnA. R1 (Cephalo only) works best as a "generic domain data" control rather than
  as a source of characterization skills.

## 2026-11-23 — LLaMA-Factory setup and LoRA smoke test

- Separate env `.venv-lf` (Python 3.12, torch 2.11+cu128, llamafactory 0.9.5, transformers 5.6.0, peft 0.18.1); `pip check` clean.
  Kept separate from `.venv` (eval, transformers 5.24).
- `.venv-lf/Scripts/llamafactory-cli train configs/smoke_lora_3b.yaml`: Qwen2.5-VL-3B, LoRA r=8 on all linear layers of the LLM,
  vision tower and projector frozen, image_max_pixels 262,144, bf16, batch 1 × grad-accum 4, 10 steps on 32 Cephalo examples.
- Result: ran without errors; loss 2.30 → 1.78; 2.23 samples/s; peak GPU memory 11.1 GB of 12.3 GB (nvidia-smi, 2 s sampling,
  ~1.5 GB used by other apps before start). Short Cephalo samples; longer MatSciFig targets will need more memory.
- The adapter loads in the eval env (`--adapter`): 252 LoRA modules, all non-zero, none in the vision tower; 20-question check ran.
- Throughput estimate at this speed: ~1 h per epoch for Cephalo (8k), ~2.5 h per 20k examples. Real runs will be slower with
  longer sequences.

## 2026-11-26 — MatSciFig access and subtype counts (Stage 1, step 1)
- Access approved 2026-11-26 (`HfApi().auth_check` passes).
- Command: `python scripts/count_matscifig.py` (reads all columns except `image` over HTTP, 92 shards, 455 s, no retries).
- Output: `data/processed/matscifig_meta.parquet` (391,285 panels, 147,501 `image_id`, 15,136 DOIs; `subtype_valid` 97.6%) and `results/matscifig_subtypes.csv` (357 subtypes).
- Panels per MatQnA technique (subtype names matched exactly; infrared thermography excluded from FTIR):

| Technique | Subtypes | Panels |
|---|---|---|
| SEM | SEM | 60,851 |
| TEM | TEM 6,299; BF-TEM 3,597; HAADF-STEM 1,649; STEM 1,399; DF-TEM 858 | ~13.8k |
| XRD | XRD Pattern | 5,871 |
| XPS | XPS Spectrum | 2,305 |
| DSC | DSC Curve | 2,077 |
| TGA | TGA Curve | 1,237 |
| FTIR | FTIR Spectrum | 1,144 |
| AFM | AFM | 921 |
| Raman | Raman Spectrum | 541 |
| XAFS | XANES 93; EXAFS 54 | 148 |

- Total ≈ 88.9k panels, 68% SEM. Spectroscopy techniques (XPS, Raman, FTIR, XAFS) are scarce relative to their MatQnA share (XPS 861 / Raman 265 / XAFS 224 questions).
- Related subtypes not counted above: SAED 2,669, EDX Spectrum 2,815, EDS Map 5,989.

## 2026-11-26 — MatSciFig panel selection (Stage 1, step 2)
- Command: `python scripts/select_matscifig.py --sem-cap 1000000 --val-frac 0.05 --seed 0` (user chose to keep all SEM; a first run with `--sem-cap 15000` gave 43,044 panels and was replaced).
- Filters: subtype in the MatQnA technique map (`TECHNIQUES` in the script), `subtype_valid`, subcaption ≥ 20 chars. Train/val split by DOI (5% of DOIs to val).
- Output: `data/processed/matscifig_selection.parquet`, summary `results/matscifig_selection.json`. 88,894 panels from 9,083 DOIs: train 84,386, val 4,508.
- Per technique: SEM 60,850, TEM 13,802, XRD 5,871, XPS 2,305, DSC 2,077, TGA 1,237, FTIR 1,144, AFM 920, Raman 541, XAFS 147.
- Leakage risk: median MatSciFig paper year is 2024, overlapping MatQnA sources (late 2024–early 2025), so the phash check is required before training.
- Selected images ≈ 15.7 GB, but every row group contains selected rows, so the full dataset (43.8 GB) was downloaded to `data/raw/MatSciFig/` (user approved).
- Download: `snapshot_download(..., local_dir="data/raw/MatSciFig", max_workers=8)`, 398 s. Verified: 92 shards, sizes match the repo, 391,285 rows.

## 2026-11-26 — phash leakage check, MatSciFig selection vs MatQnA (Stage 1, step 5) — INCONCLUSIVE
- Command: `python scripts/leakage_phash.py` (68 s, 10 workers). Hashes: `data/processed/{matscifig,matqna}_phash.parquet`; output `results/leakage/phash_summary.json`, `phash_matches.csv` (empty).
- Result: 0 pairs at Hamming ≤ 6 (88,894 panels vs 4,968 MatQnA questions). Nearest distance per unique MatQnA image: 8 (1 image), 10 (7), 12 (51), 14+ (rest). The 12 nearest pairs (`results/leakage/nearest_pairs.png`) are all unrelated figures.
- Controls: resize ×1.6 + JPEG q80 → distance 0 (200/200 ≤ 6); 3% border crop → median 8, only 28% ≤ 6; fast JPEG `draft` decode vs full decode → median 0, max 4.
- **Why inconclusive:** MatQnA images are whole multi-panel figures (median 500×416 px), MatSciFig images are single panels (median 1189×1010 px). phash compares whole images, so a MatSciFig panel cut from a MatQnA figure would not match. This check does not show the selection is leakage-free. Needs a panel-level method (crop/embedding retrieval + keypoint verification).

## 2026-11-26 — MatQnA image clustering and CI width
- MatQnA has only **270 unique images** for 4,968 questions; the 2,219 objective questions use all 270 (median 6.5, max 47 questions per image). Per technique: SEM 61, XPS 51, TEM 50, XRD 48, DSC/TGA/Raman/XAFS 18 each, AFM 16, FTIR 12.
- Question-level vs image-cluster bootstrap (2,000 resamples, seed 0, 3B base):

| Set | Metric | Value | Question-level CI | Image-cluster CI |
|---|---|---|---|---|
| Full objective, rot 0–3 mean | vision acc | 80.4 | [79.0, 81.7] | [78.5, 82.2] |
| Full objective, rot 0–3 mean | MG | +3.1 | [2.1, 4.1] | [2.1, 4.1] |
| Image-dependent subset (309 q, 167 images), rot 2+3 | vision acc | 30.9 | [26.5, 35.3] | [26.4, 35.7] |
| Image-dependent subset, rot 2+3 | MG | +12.1 | [8.1, 16.3] | [7.5, 16.9] |

- Conclusions unchanged; accuracy CIs widen ~1.4× on the full set. `report_matqna.py` still uses question-level resampling.

## 2026-11-26 — Panel-level leakage check, MatSciFig selection vs MatQnA (Stage 1, step 5) — no leakage found
- Command: `python scripts/leakage_panels.py --top-k 50 --n-synthetic 10 --workers 6` (1,545 s). Outputs: `results/leakage/panel_candidates.csv`, `panel_summary.json`, `top_real_pairs.png`; panel embeddings `data/processed/matscifig_dinov2s.npy`.
- Method: DINOv2-small CLS embeddings of the 88,894 panels and of 256 multi-scale sliding-window crops per MatQnA figure (270 unique figures); top 50 panels per figure by max crop–panel cosine; SIFT (ratio 0.75, one-to-one) + RANSAC partial affine (scale 0.05–3); the panel is warped into the figure and the pixel correlation (NCC) of the covered region is the verification score.
- Development notes: (1) without one-to-one matching RANSAC fit degenerate near-zero-scale transforms with hundreds of "inliers" on unrelated figures; (2) even after that, plots reach ~60 inliers from axis tick labels and fonts, so inlier count alone cannot separate copies; warp NCC does.
- Positive control: 20 synthetic figures (10 2×2, 10 3×3, 500×416 px, JPEG q85) built from 130 random selected panels. Retrieved in top 50: 2×2 34/40, 3×3 52/90. Verified (NCC ≥ 0.6): 2×2 34/40 (85%), 3×3 51/90 (57%); planted NCC min 0.71, median 0.85. Non-planted control hits with NCC > 0.8 were all exact duplicates of a planted panel stored under another `image_id` of the same DOI (duplicates inside MatSciFig; the DOI split keeps them in one split).
- Real MatQnA figures: max NCC 0.51 (one pair), 0 pairs ≥ 0.6. Top 6 pairs inspected visually: all unrelated.
- Conclusion: no leakage detected; `results/leakage/exclude_dois.txt` is empty. Limits: per-panel detection rate is ~57–85% depending on panel size, so a single leaked small panel could be missed; a leaked figure with several selected panels would very likely be caught. Only technique-matched panels (the training pool) were searched.

## 2026-11-26 — MatSciFig chat-format conversion (Stage 1, step 3)
- Command: `python scripts/prep_matscifig.py --exclude-dois results/leakage/exclude_dois.txt` (empty exclusion list).
- Prompt: `<image>Interpret this characterization image.`; target = subcaption + blank line + summary (summary alone when it already starts with the subcaption, 10.2% of rows). User choice; summaries are LLM-generated (~4.8% hallucination per the dataset authors).
- Images resized to max side 1024, JPEG q95: `data/processed/matscifig/images/` (88,894 files, 17 GB, 0 undecodable).
- Datasets registered in `data/processed/dataset_info.json`: `matscifig_desc_train` 84,386, `matscifig_desc_val` 4,508 (DOI-level split).
- Target length (Qwen2.5-VL tokenizer, every 50th train example): median 89, p95 125, max 173 tokens.

## 2026-11-27 — R2: LoRA on MatSciFig description, 20k subset (Stage 3)
- Command: `.venv-lf/Scripts/llamafactory-cli train configs/r2_matscifig_20k.yaml`; log `results/r2_matscifig_20k_train.log`; adapter `checkpoints/r2_matscifig_20k/` (1.2 GB incl. checkpoints 1500/2000/2500).
- Data: `matscifig_desc_train_20k` (random 20,000 of 84,386, seed 0; SEM 13,757, TEM 3,111, XRD 1,320, XPS 476, DSC 457, TGA 269, FTIR 252, AFM 214, Raman 111, XAFS 33). Eval: `matscifig_desc_val_500` (500 random val panels, DOI-disjoint from train).
- Settings: Qwen2.5-VL-3B-Instruct, LoRA r16 / α32 / dropout 0.05 / target all (vision tower + projector frozen), 29.9M trainable params (0.79%), image_max_pixels 262,144, cutoff 1024, batch 1 × grad-accum 8, lr 1e-4 cosine, warmup 0.03, 1 epoch (2,500 steps), bf16, seed 42 (single seed).
- Dry run first (200 samples, 15 steps): rc 0, peak GPU memory 11,982 MiB.
- Started 03:37 after the user's caxton training ended (03:32); train_runtime 10,785 s (3.0 h), 1.85 samples/s.
- Loss: train first-10-steps 2.31 → last 1.53; train_loss (mean) 1.588. Eval loss at steps 500/1000/1500/2000/2500: 1.637 / 1.595 / 1.567 / 1.551 / 1.548 (still falling slowly, no overfitting at 1 epoch). Plots: `training_loss.png`, `training_eval_loss.png` in the adapter dir.
- Not yet evaluated on MatQnA.

## 2026-11-27 — R2 (20k) MatQnA eval vs base, rotations 2+3 (Stage 4)
- Commands: `eval_matqna.py --dataset data/raw/matQnA/matQnA.parquet --adapter checkpoints/r2_matscifig_20k --modes vision text_only --rotate {2,3} --out results/r2_20k/rot{2,3}` (max-side 896, same as base; training used image_max_pixels 262,144); `report_matqna.py` → `results/r2_20k/report_full.md`, `report_subset.md`; paired vs base: `python scripts/compare_runs.py results/r2_20k` → `results/r2_20k/compare_base.txt` (new script, image-cluster bootstrap by phash; phash merges 270 images into 264 clusters). Log `results/r2_20k_eval.log`. 0 unparsed predictions.

| Set | Metric | Base | R2 20k | R2 − base (paired) |
|---|---|---|---|---|
| Full (2,219 q) | vision | 80.4 [78.4, 82.4] | 81.7 [80.0, 83.5] | +1.3 [+0.2, +2.3] |
| Full | text_only | 76.4 [74.4, 78.4] | 78.3 [76.4, 80.2] | +1.9 [+1.0, +2.8] |
| Full | MG | +4.0 [2.9, 5.2] | +3.4 [2.4, 4.4] | −0.6 [−1.9, +0.5] |
| Image-dependent subset (309 q) | vision | 30.9 [26.5, 35.8] | 36.6 [32.2, 41.0] | +5.7 [+1.8, +9.3] |
| Subset | text_only | 18.8 [15.3, 22.5] | 24.1 [20.3, 28.0] | +5.3 [+2.4, +8.2] |
| Subset | MG | +12.1 [7.7, 17.1] | +12.5 [8.6, 16.5] | +0.3 [−4.5, +4.8] |

- Reading (decision table row 2, "vision ↑ ≈ text_only ↑"): R2 raises vision and text_only by the same amount; MG is unchanged. The gain does not come from better visual reading.
- Possible partial cause of the text_only gain: R2 text_only predicts C more often (35.4% → 38.0%) and B less (28.2% → 25.6%); gold under rotations 2+3 is C 40.0%, B 21.7%. So part of the gain may be a shift in answer prior, not knowledge.
- Single seed, 20k subset, 1 epoch: no claims yet.

## 2026-11-30 — R1: LoRA on Cephalo only, train + MatQnA eval (Stages 3–4)
- Command: `.venv-lf/Scripts/llamafactory-cli train configs/r1_cephalo.yaml` (R2 config with `dataset: cephalo`, output `checkpoints/r1_cephalo`, save/eval every 250 steps); log `results/r1_cephalo_train.log`. 8,188 examples, 1 epoch = 1,024 steps, seed 42 (single seed). Same LoRA/training settings as R2.
- Training: 21:02–22:22, train_runtime 4,533 s, 1.81 samples/s. Train loss first 10 steps 2.09 → last 1.53 (mean 1.547).
- Eval loss on `matscifig_desc_val_500` (same set as R2): 2.336 / 2.338 / 2.337 / 2.339 / 2.339 at steps 250/500/750/1000/1024 — flat; Cephalo captioning does not transfer to MatSciFig descriptions (R2 reached 1.548).
- MatQnA eval: same commands as R2 with `--adapter checkpoints/r1_cephalo --out results/r1_cephalo/rot{2,3}`; `results/r1_cephalo/report_full.md`, `report_subset.md`, `compare_base.txt`; R2 vs R1: `python scripts/compare_runs.py results/r2_20k --base results/r1_cephalo` → `results/r2_20k/compare_r1.txt`. 0 unparsed.

| Set | Metric | Base | R1 Cephalo | R2 20k | R1 − base | R2 − R1 |
|---|---|---|---|---|---|---|
| Full (2,219 q) | vision | 80.4 | 80.8 | 81.7 | +0.4 [−0.3, +1.2] | +0.9 [−0.1, +1.9] |
| Full | text_only | 76.4 | 77.7 | 78.3 | +1.3 [+0.6, +2.1] | +0.6 [−0.3, +1.5] |
| Full | MG | +4.0 | +3.1 | +3.4 | −0.9 [−1.9, +0.1] | +0.2 [−0.9, +1.3] |
| Subset (309 q) | vision | 30.9 | 34.5 | 36.6 | +3.6 [+1.1, +6.4] | +2.1 [−1.7, +5.5] |
| Subset | text_only | 18.8 | 22.2 | 24.1 | +3.4 [+0.8, +6.1] | +1.9 [−1.0, +4.9] |
| Subset | MG | +12.1 | +12.3 | +12.5 | +0.2 [−3.8, +3.9] | +0.2 [−4.2, +4.3] |

(Paired deltas, image-cluster bootstrap 95% CI, rotations 2+3.)
- Answer-letter shares (pred, rot 2+3; gold A 10.0 / B 21.7 / C 40.0 / D 28.3): R1 vision C 41.6% (base 39.2), text_only C 38.9% (base 35.4). Same drift toward C as R2.
- Reading: fine-tuning on generic Wikipedia materials captions (R1) already gives about two thirds of R2's gain, with the same pattern (vision ≈ text_only, MG unchanged). R2 is not significantly better than R1 on any MatQnA metric despite a much lower MatSciFig eval loss. The MatQnA gain looks like a generic effect of any SFT on this model (answer-prior shift and/or format), not MatSciFig-specific visual or domain learning. Single seed each; no claims yet.

## 2026-12-01 — Letter-bias check and CircularEval, R1 and R2 on rotations 0–3
- Commands: R1/R2 evaluated on `--rotate 0` and `--rotate 1` (same settings as rot 2+3). Logs `results/{r1_cephalo,r2_20k}_eval_rot*.log`. Per-rotation table: scratchpad `letter_bias.py` → `results/letter_bias_rot0123.txt`. `scripts/compare_runs.py` got `--rotations`, optional `--subset ""` and `--circular` (question counts as correct only if correct under all listed rotations, MMBench CircularEval); default output unchanged (checked by diff).
- **Letter bias ruled out.** Gold-C share by rotation: 18.1 / 1.8 / 41.6 / 38.4 %. Accuracy gain over base, vision (text_only): R1 +2.1 (+1.6), +0.9 (+1.1), +0.1 (+0.9), +0.8 (+1.7); R2 +2.2 (+2.0), +1.8 (+1.6), +1.6 (+2.1), +1.0 (+1.8) for rot 0/1/2/3. Gains persist under rot 1 where C is almost never gold; predicted-letter shares of R1/R2 stay within ~3 pp of base on every rotation. The C drift seen on rot 2+3 was small and not the cause.
- Mean over rot 0–3, full set, paired vs base: R1 vision +0.9 [+0.4, +1.5], text_only +1.3 [+0.8, +1.9], MG −0.4 [−1.1, +0.3]; R2 vision +1.7 [+0.8, +2.5], text_only +1.9 [+1.1, +2.6], MG −0.2 [−1.0, +0.5]. R2 − R1: vision +0.7 [−0.0, +1.5], MG +0.2 [−0.6, +0.9].
- **CircularEval, rot 0–3, full set (2,219 q)**, files `results/*/compare_base_circular.txt`, `results/r2_20k/compare_r1_circular.txt`:

| Metric | Base | R1 | R2 | R1 − base | R2 − base | R2 − R1 |
|---|---|---|---|---|---|---|
| vision | 68.6 | 69.1 | 71.7 | +0.5 [−0.7, +1.6] | +3.0 [+1.7, +4.3] | +2.6 [+1.3, +3.8] |
| text_only | 62.9 | 65.8 | 66.1 | +2.9 [+1.8, +4.0] | +3.2 [+2.0, +4.4] | +0.3 [−0.9, +1.4] |
| MG | +5.7 | +3.3 | +5.6 | −2.4 [−3.8, −1.3] | −0.1 [−1.9, +1.4] | +2.3 [+0.9, +3.7] |

- Reading: under the stricter consistency metric, generic captions (R1) improve only text_only consistency and *lower* MG; MatSciFig (R2) adds a vision-specific gain on top of that control (R2 − R1: vision +2.6, MG +2.3, text_only ≈ 0). Against the base model alone R2 still looks like row 2 of the decision table (vision ≈ text_only gain). Single seed; seeds 43/44 running.
- Subset CircularEval is **not valid against base**: the image-dependent subset was selected with base rot 0+1 text_only errors, so base text_only circular = 0 by construction and rot 0/1 favour any other model (regression to the mean). R2 − R1 on the subset (both unselected): vision +5.5 [+1.6, +9.2], text_only +2.6 [+0.7, +4.7], MG +2.9 [−1.0, +6.3].
- Seeds 43/44 for R1 and R2 started 2026-12-01 17:0x: `bash scripts/run_seeds.sh r1_cephalo_s43 r1_cephalo_s44 r2_matscifig_20k_s43 r2_matscifig_20k_s44` (configs `configs/*_s4{3,4}.yaml`, train + eval rot 0–3, resumable), ~14 h.

## 2026-12-01 — R1 seeds 43/44 (CircularEval rot 0–3)
- `bash scripts/run_seeds.sh r1_cephalo_s43 r1_cephalo_s44 ...`: both R1 seeds trained and evaluated on rot 0–3 (logs `results/r1_cephalo_s4{3,4}_*.log`). Comparison: `compare_runs.py results/<run> --rotations 0 1 2 3 --circular --subset ""` → `results/r1_seeds_circular.txt`.

| R1 seed | vision | text_only | MG | Δ vision vs base | Δ text_only | Δ MG |
|---|---|---|---|---|---|---|
| 42 | 69.1 | 65.8 | +3.3 | +0.5 [−0.7, +1.6] | +2.9 [+1.8, +4.0] | −2.4 [−3.8, −1.3] |
| 43 | 69.7 | 66.6 | +3.1 | +1.0 [−0.2, +2.3] | +3.7 [+2.5, +4.8] | −2.6 [−4.1, −1.2] |
| 44 | 68.8 | 66.4 | +2.4 | +0.1 [−1.1, +1.3] | +3.5 [+2.3, +4.6] | −3.3 [−4.8, −1.9] |

- R1 pattern replicates across 3 seeds: text_only consistency up ~3 pp, vision unchanged, MG down 2.4–3.3 pp (all CIs exclude 0). Base: vision 68.6, text_only 62.9, MG +5.7.
- `scripts/run_seeds.sh` saves a checkpoint every 100 steps (`save_steps=100` CLI override, no effect on training) and resumes from the last checkpoint (`overwrite_output_dir=false`) when one exists; GPU telemetry every 10 s in `results/gpu_telemetry.csv`.

## 2026-12-02/03 — R2 seeds 43/44 and R2v (vision-tower LoRA, seed 42)
- `scripts/compare_runs.py`: preds are now read as UTF-8 (cp1254 default failed on R2 seed 44 preds).
- Comparisons: `results/r2_seeds_{circular,mean}.txt` (each R2 seed vs base and vs R1 of the same seed), `results/r2v_seeds_{circular,mean}.txt` (R2v vs base and vs R2 of the same seed); full set, rot 0–3, image-cluster bootstrap.
- **R2 vs R1, same seed, CircularEval:**

| Seed | Δ vision | Δ text_only | Δ MG |
|---|---|---|---|
| 42 | +2.6 [+1.3, +3.8] | +0.3 [−0.9, +1.4] | +2.3 [+0.9, +3.7] |
| 43 | +0.5 [−0.7, +1.7] | −0.9 [−1.9, +0.2] | +1.4 [−0.0, +2.8] |
| 44 | +2.3 [+1.0, +3.6] | −0.7 [−1.7, +0.4] | +2.9 [+1.5, +4.2] |

- R2 vs base, CircularEval: vision +3.0 / +1.5 / +2.4, text_only +3.2 / +2.8 / +2.8, MG −0.1 / −1.3 / −0.4 (seeds 42/43/44; MG CIs include 0). Mean over rotations, R2 − R1 MG: +0.2 / +0.2 / +0.6 (CIs include 0): the R2 > R1 MG effect shows mainly under the stricter CircularEval.
- **R2v seed 42** (`configs/r2v_matscifig_20k.yaml`, `freeze_vision_tower: false`, 19:32–00:50 train, ~7.2 s/step vs ~4.9 for R2; dry run peak 11,982 MiB): CircularEval vision 70.9, text_only 66.2, MG +4.7. vs R2 seed 42: vision −0.8 [−1.7, +0.2], text_only +0.1, MG −0.9 [−2.0, +0.3]; mean over rotations vision +0.1 [−0.4, +0.6], MG +0.3 [−0.2, +0.9]. No gain from adapting the vision tower at this data size (single seed).
- R2v seeds 43/44 queued overnight (configs `configs/r2v_matscifig_20k_s4{3,4}.yaml`, started 01:59 Dec 3), est. done ~15:00.
- **R2v seeds 43/44 done** (Dec 3, 01:59–11:40). R2v vs R2 of the same seed, CircularEval: vision −0.8 / −0.1 / +0.1, text_only +0.1 / +0.2 / −0.1, MG −0.9 [−2.0, +0.3] / −0.3 [−1.5, +0.8] / +0.2 [−1.0, +1.3] (seeds 42/43/44); mean over rotations all |Δ| ≤ 0.3, all CIs include 0. R2v vs base, CircularEval: vision +2.3 / +1.4 / +2.5, MG −1.0 / −1.6 / −0.2. **Conclusion (3 seeds): vision-tower LoRA gives no gain over LLM-only LoRA at 20k MatSciFig examples, at ~1.5× the training time.**

## 2026-12-03 — Paper assets (ICMLT draft)
- `.venv-lf/Scripts/python scripts/paper_assets.py` → `paper/tables/{base_modes,main,deltas,technique}.tex`, `paper/figs/{forest,technique}.pdf`, `results/paper_numbers.json`. Seed pooling: per-question scores averaged over seeds 42/43/44, then image-cluster bootstrap (2,000, seed 0).
- Pooled CircularEval deltas: R1 − base vision +0.5 [−0.6, +1.7], no image +3.3 [+2.3, +4.4], MG −2.8 [−4.1, −1.6]; R2 − R1 vision +1.8 [+0.7, +2.9], no image −0.4 [−1.3, +0.5], MG +2.2 [+1.2, +3.2]; R2v − R2 all |Δ| ≤ 0.3 (CIs include 0). Mean over rotations: R2 − R1 MG +0.3 [−0.4, +1.0].
- Per technique (R2 − R1 MG, pooled CircularEval): positive point estimate in all 10 techniques, CI excludes 0 only for AFM (+6.8 [+2.8, +11.7]); no relation to training panels per technique.
- Draft: `paper/main.tex` + `paper/refs.bib` (IEEEtran conference; 15 references verified against OpenAlex/arXiv, MatSciFig cited as the HF dataset). Not compiled yet (no LaTeX installed).

## 2026-12-03 — Controls requested by the self-review: R2-8k (size-matched) and R2-shuffled (deranged images)
- Why: R1 vs R2 differ in data size and steps (8,188 vs 20,000 examples; 1,024 vs 2,500 steps) and nothing showed the R2 gain needs correct image–text pairs.
- Data: `python scripts/make_control_sets.py` → `matscifig_desc_train_8k` (8,188 random examples of the R2 20k subset, seed 0; SEM 5,613, TEM 1,288, XRD 553, DSC 194, XPS 179, TGA 118, AFM 94, FTIR 92, Raman 47, XAFS 10) and `matscifig_desc_train_20k_shuf` (R2 20k with images permuted by a derangement, seed 0; 0 fixed points, 50.2% of pairs share the technique by chance). Registered in `data/processed/dataset_info.json` (backup `.bak`).
- Configs: `configs/r2_matscifig_8k{,_s43,_s44}.yaml` (R2 settings, dataset 8k, save/eval every 250) and `configs/r2shuf_matscifig_20k{,_s43,_s44}.yaml` (R2 settings, shuffled dataset). 3-step dry runs passed.
- Queue started 15:3x: `run_seeds.sh` for the six runs (8k first), analysis after each run → `results/controls_{circular,mean}.txt` (R2-8k vs R1 and vs R2; R2shuf vs R2, vs R1, vs base; same seed). Estimated ~21 h.
- 2026-12-03: exploratory case study prepared in `case_study_thesis/` (NOT used in the paper; user asked to keep it separate until we decide): the 13 micrographs of the author's MSc thesis (Fig. 4.1–4.4, extracted from the thesis PDF), base vs R1 vs R2 (seed 42), two prompts each (R2's training prompt and a neutral one), blinded grading sheet (`grading.html`/`grading.csv`, key in `key.json`). Queued to run after the control queue finishes.
- 2026-12-04 17:29: all six control runs trained and evaluated (rot 0–3); thesis case study ran 17:29–17:36 (78 answers, `case_study_thesis/grading.html`).

### Controls result (3 seeds pooled, `scripts/controls_pooled.py` → `results/controls_pooled.{txt,json}`; same method as paper_assets)
| CircularEval Δ [95% CI] | vision | text | MG |
|---|---|---|---|
| R2-8k − R1 | +0.6 [−0.4, +1.7] | −1.6 [−2.5, −0.7] | **+2.2 [+1.1, +3.4]** |
| R2-8k − R2 | −1.1 [−1.8, −0.5] | −1.2 [−1.8, −0.6] | +0.0 [−0.8, +0.8] |
| R2shuf − R2 | −4.8 [−5.9, −3.7] | −1.4 [−2.1, −0.6] | **−3.4 [−4.6, −2.2]** |
| R2shuf − R1 | −3.0 [−4.4, −1.7] | −1.8 [−2.8, −0.8] | −1.2 [−2.5, +0.0] |
| R2shuf − Base | −2.5 [−3.9, −1.0] | +1.5 [+0.4, +2.7] | **−4.0 [−5.6, −2.4]** |
Mean over rotations: R2-8k − R2 MG +0.0 [−0.3, +0.4]; R2shuf − R2 MG −2.0 [−2.7, −1.4]; R2shuf − Base MG −2.4 [−3.3, −1.5]; R2 − R1 MG +0.3 [−0.4, +1.0] (unchanged).
- Conclusion: (1) data size/steps explain none of R2's MG advantage over R1 (R2-8k gives the same +2.2; 20k vs 8k only adds ~1 pp to vision and text alike). (2) Correct image–caption pairing is necessary: with deranged images the MG falls 3.4 pp below R2 and 4.0 pp below the untuned base (vision drops, text-only rises), and this holds under both metrics. Paper not yet updated (waiting for the user).
- Note (2026-12-04, later): `controls_pooled.py` no longer re-bootstraps R2−R1 and R1−Base between the CircularEval and mean blocks, so its RNG order equals `paper_assets.py`; all 30 control values now match `results/paper_numbers.json` exactly. CircularEval numbers above are unchanged; mean-accuracy intervals moved by ≤0.1 (e.g. R2shuf − Base MG −2.4 [−3.2, −1.5]).

## 2026-12-04 — Paper updated with the controls (user request)
- `scripts/paper_assets.py`: RUNS += R2-8k, R2-shuf (rows in Table II); control rows appended below a rule in Table III (R2-8k − R1, R2-8k − R2, R2-shuf − R2, R2-shuf − Base), bootstrapped last with a fresh RNG(0) so every pre-existing number, table and figure is byte-identical (checked against `paper/_backup_before_controls/`).
- `paper/main.tex`: abstract (controls sentence; "consistency-based multimodal gain"; mean-accuracy caveat), intro bullet + main finding, Method paragraph "Controls (R2-8k, R2-shuf)", new Results subsection IV-C "Data size or image–text pairing?", Table II/III captions, Discussion account, limitations (i)/(ii) rewritten (size control done; R1/R2 still differ in image source and prompt), Conclusion. Still exactly 5 pages, no TeX warnings. Case study NOT added.

## 2026-12-04 — Thesis case study graded (exploratory, not in the paper)
- Graded blind by Claude from `grading.html` (labels only), then unblinded with `key.json`: `case_study_thesis/grades_claude.py` → `build_graded.py` → `grading_claude.csv`, `summary_claude.json`, `grading_filled.html` (self-contained). Blank `grading.html/.csv` kept for the author's own grading.
- Means over 26 answers per model (13 images × 2 prompts): content (0–2) base 1.38, R1 0.19, R2 0.27; hallucination base 12%, R1 23%, R2 58%; overall (1–5) base 2.54, R1 1.69, R2 1.58; technique correct ~0.7 for all (SEM always right; optical micrographs called SEM/TEM by every model).
- With R2's own training prompt, R2 hallucinated in 13/13 answers (paper-style context: "3D-printed sample", "fracture surface tested at 100 MPa" from "100x", "after 100 h at 750 °C"); R1 6/13; base 3/13. With the neutral prompt: R2 2/13, R1 0/13, base 0/13, but both fine-tuned models mostly give boilerplate.
- Reading: description fine-tuning helps the multiple-choice multimodal gain but degrades free-form description of out-of-distribution lab images (style/context copying from captions). n = 13 images, one seed, one grader → exploratory only.
- 2026-12-04: on the user's request, added limitation (vii) to the paper: one sentence on the thesis case study (13 micrographs, one seed, one blinded rater; R1/R2 describe less accurately than base, R2 adds caption-style context with its training prompt). Still 5 pages, no warnings. The rater was Claude; the author should regrade or state an LLM rater before submission.

## 2026-12-04 — Thesis case study: author's blind grades
- The author graded the blank, blinded `case_study_thesis/grading.csv` (labels A/B/C only). Unblinded with `case_study_thesis/grades_user_summary.py` → `grading_user.csv`, `summary_user.json`, `agreement_user_vs_claude.json`.
- Author, all 26 answers per model (Claude's grades in brackets):
  - base: technique 85% (73%), content 1.12/2 (1.38), hallucination 62% (12%), overall 2.38/5 (2.54)
  - R1: technique 65% (65%), content 0.19 (0.19), hallucination 50% (23%), overall 1.58 (1.69)
  - R2: technique 69% (69%), content 0.35 (0.27), hallucination 58% (58%), overall 1.42 (1.58)
- With the training prompt: R2 hallucinated in 13/13 answers (invented sample or test context, e.g. "3D printed", "tested at 100 MPa"), R1 in 10/13, base in 10/13. The author is stricter than Claude on the base model; the base model's hallucinations are mostly misread data-bar values (WD, HFW, magnification), not invented sample context.
- Agreement between the author and Claude per item: technique 96% exact (r 0.91), content 78% (r 0.79), hallucination 72% (r 0.53), overall 69% (r 0.71). Both raters rank the models base > R1 ≈ R2.
- Paper limitation (vii) now gives the overall scores ("1.4 and 1.6 vs. 2.4 out of 5") and "in all 13 answers". Still 5 pages. Backup: `paper/_backup_before_controls/main_before_grading.tex`.
- Confirmed by the author: grades are their own, without AI help. "One blinded rater" in limitation (vii) now refers to the author (it previously referred to Claude); the wording stays.
