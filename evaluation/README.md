# Smell-JEPA Evaluation

> **⚠️ Work in Progress** — This evaluation pipeline is under active development. Results below are preliminary and should be interpreted with caution. The architecture, hyperparameters, and evaluation methodology are subject to change.

Self-supervised learning pipeline for 1D smell sensor data using a Siamese JEPA (Joint Embedding Predictive Architecture) with SIGReg regularization, plus a raw-feature baseline for comparison.

---

## Evaluation Strategy

### Problem Statement

The core question: **Can we learn useful representations of 15-channel smell sensor data that generalize to unseen environments for ammonia detection?**

We evaluate this through a held-out environment protocol:

1. **Training data** — All samples from non-Starbucks environments (cubicle, hallway, etc.)
2. **Validation data** — Samples from the Starbucks environment only (used for threshold tuning)
3. **Test data** — A completely separate held-out test set, collected from a single consistent sensor run where ammonia was poured in the middle of the recording. This provides the cleanest evaluation signal: the sensor response rises and falls in a controlled pattern, making it the best dataset for measuring detection performance.

This simulates real-world deployment: the model must detect ammonia in an environment it has never seen during training.

### Evaluation Protocol

For each model (JEPA encoder or raw features), we run three downstream evaluations:

| Probe | Description |
|-------|-------------|
| **Linear Probe** | Logistic regression on frozen embeddings — measures linear separability |
| **KNN (k=5)** | k-nearest neighbors on frozen embeddings — measures local neighborhood quality |
| **K-Means Silhouette** | Unsupervised clustering quality — measures inherent structure without labels |

**Threshold optimization:** For linear probe and KNN, we find the decision threshold that maximizes F1 on the held-out Starbucks validation set, then apply that threshold to the test set. This prevents test-set leakage while allowing the classifier to adapt to class imbalance.

**Embedding health metrics:** We also track embedding statistics (mean norm, std, pairwise cosine similarity) to detect representation collapse.

### Two Approaches Compared

| Approach | Description |
|----------|-------------|
| **Raw Features (Baseline)** | 15-channel normalized sensor readings fed directly to downstream classifiers — no representation learning |
| **Smell-JEPA** | Self-supervised Transformer encoder trained with JEPA + SIGReg, then frozen for downstream evaluation |

---

## Architecture: Smell-JEPA

- **Input:** 15-channel continuous sensor readings (~70,000 samples)
- **Augmentation:** Gaussian noise (σ=0.01) + 10 random crops per sample (2 global, 8 local)
- **Encoder:** Shared Transformer (3 layers, 4-8 heads, d=64-128) with learned positional embeddings
- **Loss:** MSE invariance loss between all 16 global-local pairs + SIGReg regularization on global views
- **Optimizer:** AdamW with linear warmup + cosine decay LR schedule

### Files

| File | Description |
|------|-------------|
| [`sigreg.py`](sigreg.py) | Single-GPU SIGReg module (Sketched Isotropic Gaussian Regularization) |
| [`encoder.py`](encoder.py) | Shared Transformer encoder for variable-length sensor crops |
| [`dataset.py`](dataset.py) | PyTorch Dataset with crop generation and Gaussian noise augmentation |
| [`train.py`](train.py) | Main training script with configurable hyperparameters |
| [`evaluate.py`](evaluate.py) | Downstream evaluation: linear probe, KNN, clustering, embedding stats |
| [`evaluate_baseline.py`](evaluate_baseline.py) | Baseline evaluation on raw normalized features (no JEPA) |

---

## Current Results & Shortcomings

> **Important:** The test set has 68.1% ammonia samples (678 positive, 317 negative). A classifier that always predicts "ammonia" would achieve 68.1% accuracy and F1 ≈ 0.81 by chance. All results must be interpreted with this class imbalance in mind.

### Baseline (Raw Normalized Features)

*Config: [`configs/baseline.yaml`](configs/baseline.yaml) | Results: [`baseline_results/baseline_results.json`](baseline_results/baseline_results.json)*

| Metric | Test Set |
|--------|----------|
| Linear Probe Accuracy | 58.5% |
| Linear Probe F1 | 0.708 |
| Linear Probe ROC-AUC | 0.304 |
| KNN Accuracy | 31.9% |
| KNN F1 | 0.000 |
| Silhouette Score | 0.815 |

**Confusion matrices:**

| Probe | TN | FP | FN | TP | What it actually does |
|-------|----|----|----|----|-----------------------|
| Linear Probe | 82 | 235 | 178 | 500 | Predicts both classes, but heavily biased toward "ammonia" (735 vs 260) |
| KNN (k=5) | 317 | 0 | 678 | 0 | **Degenerate** — predicts "ambient" for every single sample |

**Key observations:**
- The linear probe is the **only model across both approaches that actually discriminates between classes** — it predicts both "ammonia" and "ambient." This makes it the most honest result, even though performance is poor.
- The linear probe's F1 (0.708) is slightly below the majority-class baseline (0.81), meaning it performs *worse* than always guessing "ammonia." The ROC-AUC of 0.304 confirms near-random discrimination.
- KNN completely fails (F1=0.0), predicting all samples as "ambient" — the raw feature space has no meaningful local neighborhood structure for this task.
- High silhouette score (0.815) suggests the raw features form well-separated clusters, but these clusters don't align with the ammonia detection task.
- The optimized threshold of 0.01 reveals that the model cannot cleanly separate classes — it compensates by lowering the decision boundary to near-zero, resulting in mostly positive predictions.

### Smell-JEPA (3 Epochs)

*Config: [`configs/jepa_three.yaml`](configs/jepa_three.yaml) | Results: [`3_epoch/grid_results.json`](3_epoch/grid_results.json)*

**Training losses:**

| Epoch | L_total | L_inv | L_reg |
|-------|---------|-------|-------|
| 1 | 1.285 | 0.473 | 40.58 |
| 2 | 0.631 | 0.148 | 24.17 |
| 3 | 0.534 | 0.128 | 20.30 |

**Downstream evaluation:**

| Metric | Test Set |
|--------|----------|
| Linear Probe Accuracy | 68.1% |
| Linear Probe F1 | 0.811 |
| Linear Probe ROC-AUC | 0.410 |
| KNN Accuracy | 31.9% |
| KNN F1 | 0.000 |
| Silhouette Score | 0.723 |
| Embedding Pairwise Cosine Mean | 0.989 |

**Confusion matrices:**

| Probe | TN | FP | FN | TP | What it actually does |
|-------|----|----|----|----|-----------------------|
| Linear Probe | 0 | 317 | 0 | 678 | **Degenerate** — predicts "ammonia" for every single sample |
| KNN (k=5) | 317 | 0 | 678 | 0 | **Degenerate** — predicts "ambient" for every single sample |

**Key observations:**
- **The JEPA linear probe is degenerate.** Its confusion matrix `[[0, 317], [0, 678]]` shows it predicts "ammonia" for 100% of test samples. The F1 of 0.811 is exactly what you'd get by guessing the majority class — it is **not** evidence of learned structure.
- The apparent "improvement" over baseline (+9.6% accuracy, +0.103 F1) is an illusion caused by the baseline predicting a mix of classes (some correctly, some incorrectly) while JEPA simply predicts the majority class everywhere.
- **Critical issue — near-complete embedding collapse:** The pairwise cosine similarity of 0.989 means all embeddings point in nearly the same direction. The encoder has collapsed to a near-constant representation, which is why the linear probe can't find a meaningful decision boundary.
- KNN also fails completely (F1=0.0), predicting all samples as "ambient" — the collapsed embeddings have no meaningful local neighborhood structure.
- The SIGReg regularization loss (L_reg ≈ 20) dominates the invariance loss (L_inv ≈ 0.13) by ~150×, overwhelming the representation learning signal and driving the collapse.

### Summary of Shortcomings

1. **Embedding collapse** — The JEPA encoder produces near-identical embeddings for all inputs (cosine similarity ≈ 0.99). This is the primary failure mode and causes all downstream probes to degenerate.
2. **Degenerate classifiers** — Of the four model/probe combinations tested, three are degenerate (predict a single class). Only the baseline linear probe actually discriminates between "ammonia" and "ambient."
3. **SIGReg dominance** — The regularization loss is ~150× larger than the invariance loss, overwhelming the representation learning signal.
4. **Misleading metrics** — F1 and accuracy are inflated by class imbalance (68% ammonia). The JEPA linear probe's F1=0.811 looks reasonable but comes from a model that learned nothing — it just predicts the majority class.
5. **KNN failure** — Neither approach produces embeddings with meaningful local structure for nearest-neighbor classification.
6. **Limited training** — Only 3 epochs of pretraining; more training may help but risks further collapse without architectural changes.

### Next Steps (Planned)

- [ ] Tune λ_SIG to balance regularization and invariance loss
- [ ] Add stop-gradient or asymmetric architecture to prevent collapse (e.g., VICReg-style variance term)
- [ ] Experiment with different crop strategies and augmentation strengths
- [ ] Try alternative evaluation probes (MLP probe, semi-supervised)
- [ ] Investigate whether temperature/humidity channels are dominating the representation
- [ ] Add balanced accuracy and Matthews correlation coefficient (MCC) as evaluation metrics to better detect degenerate classifiers

---

## Usage

### Requirements

```bash
pip install torch pandas numpy scikit-learn pyyaml wandb
```

### Baseline Evaluation (Raw Features)

Run from the `Temi-VOC-Datasets/` directory:

```bash
cd Temi-VOC-Datasets
python evaluation/evaluate_baseline.py --config evaluation/configs/baseline.yaml
```

### JEPA Training + Evaluation

```bash
cd Temi-VOC-Datasets
python evaluation/train.py --config evaluation/configs/jepa_three.yaml
```

### Configurations

| Config | Epochs | Purpose |
|--------|--------|---------|
| [`configs/baseline.yaml`](configs/baseline.yaml) | N/A | Raw feature baseline evaluation |
| [`configs/jepa_single.yaml`](configs/jepa_single.yaml) | 1 | Quick single-epoch JEPA run |
| [`configs/jepa_three.yaml`](configs/jepa_three.yaml) | 3 | Three-epoch JEPA run (current best) |
| [`configs/jepa_five.yaml`](configs/jepa_five.yaml) | 5 | Five-epoch JEPA run (experimental) |

### Output

- `evaluation/baseline_results/baseline_results.json` — Baseline evaluation metrics
- `evaluation/3_epoch/grid_results.json` — JEPA training losses + evaluation metrics
- `evaluation/3_epoch/best_model.pth` — Saved encoder state dict

---

## Reference

Based on the JEPA architecture specification and SIGReg implementation. See the original [`Smell-JEPA/`](../../Smell-JEPA/) directory for the standalone version of this pipeline.
