# OCTMNIST Data Leakage & Duplicate Analysis

## 1. Executive Summary

Reproducing and extending the `28×28` audit in `src/data/download_and_audit.py` confirms:
- **Exact MD5 overlap (`train` vs `val`):** `1,334` **unique shared MD5 hashes**, which affect **`1,535` training images** and **`1,349` validation images (`12.45%` of `val`)**.
- **Test isolation:** `train_vs_test = 0` and `val_vs_test = 0` exact MD5 overlaps, and `0` near-duplicates at `cosine >= 0.999` or `MAE <= 0.010`.
- **Root cause:** `medmnist.INFO['octmnist']['description']` documents that MedMNIST took Kermany et al.'s `108,309` source training images and **randomly split them 9:1 into `train` (`97,477`) and `val` (`10,832`)**, while keeping the source validation set as `test` (`1,000`). Because Kermany et al.'s training archive contained duplicate/re-saved B-scans and MedMNIST performed no deduplication or patient-grouped splitting, copies landed on both sides of the `train`/`val` boundary.
- **No patient identifiers:** `octmnist.npz` contains only `['train_images', 'val_images', 'test_images', 'train_labels', 'val_labels', 'test_labels']`. **Patient-level independence cannot be claimed or verified** from the distributed MedMNIST files.

---

## 2. Detailed Findings (`28×28`)

### A. Hashing Verification (`src/data/download_and_audit.py`)
`download_and_audit.py` computes `hashlib.md5(np.ascontiguousarray(row).tobytes()).hexdigest()` on each `(28, 28)` `uint8` array:
- `within_split_exact_dups` = `len(hashes) - len(set(hashes))` (extra duplicate image count).
- `cross_split_exact_md5_dups` = `len(set(a) & set(b))` (count of **unique** shared hashes, **not** affected image count).

### B. Within-Split & Cross-Split Counts
| Scope | Split / Pair | Total | Unique Hashes | Extra / Affected Images | Label Conflict Hashes (Images) |
|---|---|---:|---:|---:|---:|
| Within-split | `train` | 97,477 | 91,052 | 6,425 (6.59%) | 222 (454) |
| Within-split | `val` | 10,832 | 10,725 | 107 (0.99%) | 5 (10) |
| Within-split | `test` | 1,000 | 975 | 25 (2.50%) | 0 (0) |
| Cross-split | `train` vs `val` | 10,832 (val) | 1,334 | **1,349 val (12.45%)** / 1,535 train | 44 (45 val / 49 train) |
| Cross-split | `train` vs `test` | 1,000 (test) | 0 | 0 (0.00%) | 0 (0) |
| Cross-split | `val` vs `test` | 1,000 (test) | 0 | 0 (0.00%) | 0 (0) |

### C. Class Skew & Label Conflicts
- Affected `val` images by class: `CNV: 962` (`25.85%` of val CNV), `Normal: 176`, `Drusen: 130` (`15.08%` of val Drusen), `DME: 81`.
- Minimum pixel `std` among the `1,334` shared hashes is `14.49` (`0` blank/constant images).
- **44 shared hashes have conflicting labels** between `train` and `val` (predominantly `CNV ↔ Drusen`: `33` of `44` hashes).

### D. Near-Duplicate Scan (`28×28` GPU Cosine / MAE / $L_\infty$)
- `val` vs `train`: `1,559` (`14.39%`) have `cosine >= 0.999`, and `1,581` (`14.60%`) have `MAE <= 0.010`.
- `test` vs `train` and `test` vs `val`: `0` (`0.00%`) at `cosine >= 0.999`, `MAE <= 0.010`, or $L_\infty \le 10$.

### E. Higher Resolutions (`64×64`, `128×128`, `224×224`)
- `medmnist.OCTMNIST` exposes `available_sizes = [28, 64, 128, 224]` (`octmnist_64.npz` = `312 MB`, `octmnist_128.npz` = `1.24 GB`, `octmnist_224.npz` = `3.78 GB`).
- **Unresolved Limitation:** Local download of `octmnist_64.npz` was throttled/aborted at `251 / 312 MB` by Zenodo rate-limiting, so higher-resolution duplicate counts are **not yet empirically measured locally** and must be audited when running `main_224` on Kaggle (`download_and_audit.py --config configs/main_224.yaml`).

---

## 3. Secondary Deduplicated Validation Protocol

To preserve official `OCTMNIST` partitions while enabling leakage-free sensitivity analysis (without touching `test`):
- `src/data/dedup_validation.py` generates `data/octmnist_28/dedup_val_indices.json`:
  - Official `val`: `10,832`
  - Excluding `train`-overlapping hashes: `9,483` (`1,349` removed)
  - Strict unique `val` (also removing remaining within-`val` duplicates): **`9,391`** (`92` additional duplicates removed)
- Automated project-level guards in `tests/test_data_integrity.py` (`7` tests, all passing) verify zero `test` split references in training/splitting modules, zero `lambda`s/vertical flips, valid 18-subset bounds, and zero `train` overlap in `dedup_val_indices.json`.

---

## 4. Valid Comparisons vs. Unverifiable Conclusions

- **Valid:** Comparing `Scratch` vs. `ImageNet` vs. `SimCLR` on the untouched `1,000`-scan `test` split after validation-only checkpoint selection; sensitivity checking checkpoint rankings on `dedup_val_indices.json` (`9,391`).
- **Cannot be established:** Patient-level independence between `train`, `val`, and `test` (no patient IDs exist in `octmnist.npz`), or whether `28×28` downsampling caused any subset of the `1,334` collisions without running the `224×224` audit.
