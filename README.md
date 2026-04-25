# Joint ABSA (ATE + ATSC) with DeBERTa-v3

This project implements a high-precision joint ABSA system for:

- Aspect Term Extraction (ATE) with BIO tagging + CRF
- Aspect Term Sentiment Classification (ATSC) with aspect-aware pooling

The pipeline uses:

- Shared encoder: `microsoft/deberta-v3-small`
- Joint loss: `ATE_loss + lambda * ATSC_loss`
- Advanced optimization: LLRD, warmup, gradient clipping, weight decay, label smoothing
- Post-processing: invalid span removal, overlap merge, low-confidence filtering, deduplication

## 1) Install

```bash
pip install -r requirements.txt
pip install --index-url https://download.pytorch.org/whl/cu121 torch torchvision torchaudio
```

For Google Colab (CUDA 12.1 runtime):

```bash
!pip install -r requirements.txt
!pip install --index-url https://download.pytorch.org/whl/cu121 torch torchvision torchaudio
```

## 2) Train + Evaluate

```bash
python joint_absa.py train --output_dir artifacts
```

### Lightweight smoke test (for weaker laptops)

```bash
python joint_absa.py train \
  --output_dir artifacts_smoke \
  --epochs 1 \
  --batch_size 4 \
  --max_train_batches 20 \
  --max_eval_batches 20 \
  --low_conf_threshold 0.0
```

This verifies:

- data loading and filtering
- forward/backward stability (no NaN collapse)
- end-to-end metrics pipeline

Key optional arguments:

```bash
python joint_absa.py train \
  --output_dir artifacts \
  --epochs 20 \
  --batch_size 16 \
  --encoder_lr 1e-5 \
  --head_lr 4e-4 \
  --lambda_atsc 1.0 \
  --atsc_cls_weight 0.35 \
  --llrd 0.9 \
  --dropout 0.2 \
  --low_conf_threshold 0.55
```

## 3) Evaluate a Saved Model

```bash
python joint_absa.py eval --model_dir artifacts/best
```

## 4) Inference

```bash
python joint_absa.py infer --model_dir artifacts/best --text "Great battery life but the keyboard is terrible."
```

Output format:

```json
[
  {
    "aspect": "battery life",
    "from": 6,
    "to": 18,
    "sentiment": "positive",
    "confidence": 0.91
  },
  {
    "aspect": "keyboard",
    "from": 27,
    "to": 35,
    "sentiment": "negative",
    "confidence": 0.88
  }
]
```

## Notes

- Only `positive` and `negative` are used.
- `neutral` is removed entirely.
- ATE metrics: exact span Precision/Recall/F1
- ATSC metrics: Accuracy and Macro-F1
- End-to-end metrics: exact (span + sentiment)

## Colab T4 stable-first recipe

```bash
!python joint_absa.py train \
  --output_dir artifacts_t4_run1 \
  --epochs 12 \
  --batch_size 16 \
  --encoder_lr 1e-5 \
  --head_lr 2e-4 \
  --lambda_atsc 0.8 \
  --atsc_cls_weight 0.35 \
  --dropout 0.2 \
  --llrd 0.9 \
  --low_conf_threshold 0.0
```

After model quality becomes stable, run stronger settings (optional):

```bash
!python joint_absa.py train \
  --output_dir artifacts_t4_amp \
  --epochs 16 \
  --batch_size 16 \
  --encoder_lr 8e-6 \
  --head_lr 2e-4 \
  --lambda_atsc 1.0 \
  --atsc_cls_weight 0.35 \
  --dropout 0.15 \
  --llrd 0.9 \
  --use_amp \
  --low_conf_threshold 0.0

New tuning knob:

- `--atsc_cls_weight`: scale factor in `[0, 1]` for the CLS branch in sentiment fusion.
- Lower values (e.g. `0.2-0.4`) make ATSC more aspect-focused and often reduce sentence-level leakage in multi-aspect sentences.
```

Practical tuning target:

- maximize ATE F1 first
- keep ATSC accuracy above 0.85
- then increase low_conf_threshold gradually (e.g., 0.30 -> 0.45 -> 0.55) for higher precision
