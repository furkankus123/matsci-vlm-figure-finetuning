# matsci-vlm-figure-finetuning

Code, configs and predictions for the paper on LoRA fine-tuning of Qwen2.5-VL-3B for materials
characterization images, evaluated on the MatQnA multiple-choice questions (ICMLT 2027 submission).

## Contents
- `configs/` – LLaMA-Factory training configs for every run (R1, R2, R2-8k, R2-shuf, R2v; seeds 42/43/44).
- `scripts/` – data preparation, training queue, MatQnA evaluation, leakage checks, statistics and paper tables/figures.
- `results/` – per-question predictions (`results/<run>/rot{0..3}/preds_*.jsonl`), summaries and the experiment log `results/EXPERIMENTS.md`.
- `paper/` – LaTeX source, tables and figures.
- `case_study_thesis/` – model answers and blind grades for the exploratory test on 13 lab micrographs (images not included).

Datasets, model weights and LoRA adapters are not included.

## Data
Download into `data/raw/` (not redistributed here; see each dataset's terms):
- MatQnA (Weng et al., arXiv:2509.11335) → `data/raw/matQnA/matQnA.parquet`
- Cephalo-Wikipedia-Materials (`lamm-mit/Cephalo-Wikipedia-Materials`) → `data/raw/cephalo`
- MatSciFig (`CMEG-IITR/MatSciFig`, gated; set `HF_TOKEN`)

## Environments
- `.venv` (Python 3.12): `pip install -r requirements.txt` – evaluation and analysis.
- `.venv-lf` (Python 3.12): LLaMA-Factory 0.9.5 – training and `paper_assets.py`.

## Pipeline (run from the project root)
1. Training data: `scripts/prep_cephalo.py`; `scripts/count_matscifig.py` → `scripts/select_matscifig.py` →
   `scripts/leakage_phash.py` / `scripts/leakage_panels.py` → `scripts/prep_matscifig.py` →
   `scripts/subsample_dataset.py matscifig_desc_train 20000 --seed 0`; controls: `scripts/make_control_sets.py`.
2. Train and evaluate (4 option rotations, vision and text-only): `bash scripts/run_seeds.sh <config name> ...`
3. Tables, figures and bootstrap CIs: `.venv-lf/Scripts/python scripts/paper_assets.py`
   (controls only: `scripts/controls_pooled.py`).

Each script's docstring gives its arguments.
