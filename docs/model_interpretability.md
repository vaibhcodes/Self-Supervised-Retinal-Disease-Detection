# Model Interpretability, Calibration & Error Analysis (`pilot_28`)

> **Scope & Clinical Disclaimer:** All Grad-CAM visualizations, calibration metrics, and error analyses below are **research observations** on the `28×28` (resized `64×64`) `OCTMNIST` benchmark (`val` split, keeping the `1,000`-scan `test` split untouched). This codebase is **not** a clinically validated diagnostic system, and Grad-CAM heatmaps must **not** be interpreted as proof of medical correctness or causal clinical reasoning.

---

## 1. Implementation Summary

- **Grad-CAM (`src/explainability/gradcam.py`):**
  - Pure PyTorch forward + backward hooks on `model.backbone.layer4[-1]` (`ResNet-18`).
  - Supports `scratch`, `imagenet`, and `simclr` checkpoints via `load_trained_classifier()`.
  - Reproducible selection: for each class (`CNV, DME, Drusen, Normal`), selects the highest-confidence correct prediction (`selected_correct_indices: [6829, 476, 1739, 6210]`) and the top-4 highest-confidence misclassifications (`selected_high_conf_error_indices: [3975, 4817, 1775, 3871]`) on `val`.
  - Preserves original grayscale OCT scans alongside per-model heatmaps (`results/gradcam/gradcam_correct_b1_s42.png`, `results/gradcam/gradcam_high_conf_errors_b1_s42.png`).
- **Confidence Calibration (`src/evaluation/calibration.py`):**
  - Computes **Expected Calibration Error (ECE, 15 bins)** and **multi-class Brier score**.
  - Implements **validation-only temperature scaling** (`LBFGS` minimizing NLL on the first half of `val`, evaluated on the held-out second half of `val`, keeping `test` completely untouched).
  - Plots 300-DPI reliability diagrams (`results/figures/reliability_b1_s42_val.png`).

---

## 2. Observed Calibration & Error Results (`b1_s42`, 1% Budget, `val`)

| Model | Uncalibrated ECE | Calibrated ECE | Temperature $T$ | Uncalibrated Brier | Calibrated Brier |
|---|---:|---:|---:|---:|---:|
| `scratch_b1_s42` | `0.0169` | `0.0142` | `1.078` | `0.3125` | `0.3121` |
| `imagenet_b1_s42` | `0.0230` | `0.0220` | `1.130` | `0.2930` | `0.2936` |

- `simclr_b1_s42`: **Pending** (awaiting completion of `aug_v2` & `aug_v3` pre-training + val-only probe before fine-tuning).
- **Observation:** Even at 1% labeled data (`974` images), both `scratch` and `imagenet` achieve low ECE (`0.014–0.022`), though `imagenet` attains lower Brier score (`0.2936` vs `0.3121`) and higher `val_macro_f1` (`0.6184` vs `0.5941`).
- **Error Concentration:** Both models struggle severely on the minority **Drusen** class (`scratch` Drusen F1 = `0.1045`, Recall = `0.0684`; `imagenet` Drusen F1 = `0.1315`, Recall = `0.0847`), frequently confusing Drusen with CNV or Normal.

---

## 3. Limitations of Gradient-Based Explanations (Interview-Ready Notes)

1. **Spatial Coarseness:** `ResNet-18` `layer4[-1]` has spatial resolution `2×2` at `64×64` input (`7×7` at `224×224`). Bilinear upsampling to input size produces diffuse blobs that cannot resolve fine retinal layer boundaries (e.g., thin drusen deposits vs. RPE detachment).
2. **Correlation, Not Causation:** Grad-CAM highlights regions whose activations positively correlate with the predicted logit, not necessarily features that are clinically causal. A model can rely on background speckle, scan cropping borders, or brightness artifacts.
3. **High-Confidence Errors:** On `selected_high_conf_error_indices`, models can assign high softmax confidence while attending to plausible-looking retinal contours or irrelevant background regions—demonstrating why saliency maps cannot replace prospective clinical validation.
4. **Post-hoc Faithfulness:** ReLU clamping on `sum(w_k * A_k)` discards negative-evidence regions, and different initializations (`scratch` vs. `imagenet` vs. `simclr`) can produce visibly different spatial focus for identical predictions.
