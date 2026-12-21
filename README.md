# Semantic-Guided Detection of Small Tampered Fields in Financial Voucher Images

Namal University · Artificial Intelligence · Track A  

## Study scope

Seed 42 compares Swin-T with a UPerNet-style decoder, a frozen CLIP field classifier and a Fusion model with cross-attention. Swin and CLIP trained for 12 epochs. Fusion stopped after four when the GPU runtime disconnected. Three Swin runs exist separately. A single shared seed and unequal budgets limit the strength of the comparison.

CORD v2 and SROIE provide receipt images and annotations. Edits are synthetic. The source split contains 1,294 training, 277 validation and 276 test receipts. Date examples come only from SROIE. Method A is familiar. B uses a held-out editing method. JPEG qualities are 95, 75, 50 and 30. Do not treat the resulting 2,304 variants per condition as independent receipts.

## Recheck an existing run

Use a clean Colab session after the evaluation finishes. Upload Voucher_Demo_Seed42.ipynb with File > Upload notebook. The first three code cells read the private evaluation ZIP from MyDrive/tamper-detection. The final two cells use the original trusted checkpoint and EasyOCR to propose numeric candidates. Numeric IDs may be mislabeled as amounts. A review flag cannot establish fraud.

To recompute Fusion metrics from the original checkpoint, use the original Drive folder with its unchanged config, manifest, image pairs, training histories and saved seed 42 baseline outputs. Copy evaluate_four_epochs.py alongside run.py. From that directory in a Colab terminal run

    python -m pip install -r requirements.txt
    python -m pip install timm==1.0.32 transformers==4.57.6
    python evaluate_four_epochs.py --root .

The replay uses the standard inference loop without the original notebook's batch cache. It writes a separate replay ZIP under evaluation_seed42. It never trains or overwrites weights. The exact private files are required. The default config in this archive uses a system font path. Preserve the actual Drive config because the checkpoint identity includes its font path.

## New experiments only

Use a fresh folder, select an installed DejaVu Sans font in configs/config.yaml and review dataset terms before downloading. Run commands from the repository root.

    python -m unittest discover -s tests -v
    python run.py generate --root . --mode real
    python run.py audit --root . --mode real
    python run.py train --root . --mode real --model swin --seed 42
    python run.py train --root . --mode real --model clip --seed 42

For a new planned four-epoch Fusion run, copy the YAML to configs/four.yaml and change training.epochs to 4 in that copy. Run

    python run.py train --root . --mode real --model fusion --seed 42 --config configs/four.yaml
    python run.py report --root . --mode real

A planned four-epoch schedule may differ from an interrupted 12-epoch run. Keep this experiment distinct. Never edit the original run configuration to force a checkpoint match.

## Review before sharing

This is an AI-assisted working copy. Follow course rules on original code and attribution. Both partners should review, implement and explain their own contributions. Document dependencies and actual changes in version history. Keep receipts, diagnostic images, notebooks with private outputs, weights and tokens out of Git. The demo uses annotated crops for saved metrics and OCR only for live screening.

## Measured results

See metrics/all_runs.csv for the six seed 42 comparisons. On method A, Swin and Fusion pixel F1 were 0.8389 and 0.7253. On method B they were 0.1104 and 0.0341. CLIP produces no masks. Its 1,034 clean flags out of 1,104 variants per condition limit the usefulness of its high recall. The projection from annotated crops to full receipts excludes OCR failures. Each JPEG group includes clean controls. Size bins cover only positive images, with lower bounds of 0%, 0.05%, 0.2% and 1%. Missing groups have no observations.

To regenerate grouped errors and plots from a private, extracted evaluation ZIP use Python with the listed dependencies and PyTorch installed.

    python analyze_seed42.py /path/to/extracted/evaluation metrics

Read errors_by_group.csv one grouping at a time. Each grouping recounts the same predictions. A field can be clean even on a document containing a different altered field. Never pool the repeated controls across conditions as independent observations.

## Dependencies and credit

This AI-assisted prototype uses PyTorch, timm for Swin-T, Transformers for OpenAI CLIP ViT-B/32, EasyOCR for the demonstration, Hugging Face Datasets, Pillow, NumPy, pandas, Matplotlib and scikit-learn. See requirements.txt. Use Colab's PyTorch installation. The decoder is a custom implementation inspired by UPerNet. Verify dataset usage terms before sharing any images.
## Supported references
- Liu et al. (2021), Swin Transformer, https://arxiv.org/abs/2103.14030
- Radford et al. (2021), CLIP, https://proceedings.mlr.press/v139/radford21a.html
- Xiao et al. (2018), Unified Perceptual Parsing for Scene Understanding, https://arxiv.org/abs/1807.10221
- ICDAR 2019 SROIE competition, https://arxiv.org/abs/2103.10213
- CORD-v2, https://huggingface.co/datasets/naver-clova-ix/cord-v2
- SROIE dataset mirror, https://huggingface.co/datasets/jsdnrs/ICDAR2019-SROIE

