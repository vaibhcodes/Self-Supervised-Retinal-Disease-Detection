"""Automated data integrity, leakage prevention, and transform safety tests."""

from __future__ import annotations

import ast
import hashlib
import json
import pickle
import unittest
from pathlib import Path

import numpy as np

from src.data.augmentations import (
    build_eval_transform,
    build_finetune_transform,
    build_simclr_transform,
)
from src.data.datasets import MemmapOCTDataset, SimCLRTrainDataset
from src.data.splits import BUDGETS, SEEDS, generate_stratified_splits

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_28_DIR = PROJECT_ROOT / "data" / "octmnist_28"


class TestProjectLeakageGuards(unittest.TestCase):
    """Static and runtime checks preventing project-introduced train-val-test overlap."""

    def test_no_test_split_references_in_training_or_split_modules(self) -> None:
        forbidden_files = [
            PROJECT_ROOT / "src" / "data" / "splits.py",
            PROJECT_ROOT / "src" / "data" / "dedup_validation.py",
            PROJECT_ROOT / "src" / "train" / "pretrain_simclr.py",
            PROJECT_ROOT / "src" / "train" / "finetune.py",
            PROJECT_ROOT / "src" / "train" / "run_grid.py",
        ]
        for path in forbidden_files:
            source = path.read_text(encoding="utf-8")
            self.assertNotIn("test_images.npy", source, f"Forbidden test_images.npy reference in {path}")
            self.assertNotIn("test_labels.npy", source, f"Forbidden test_labels.npy reference in {path}")

    def test_simclr_dataset_rejects_val_and_test_paths(self) -> None:
        tx = build_simclr_transform("aug_v1", 64)
        for bad_name in ("val_images.npy", "test_images.npy"):
            with self.assertRaises(ValueError):
                SimCLRTrainDataset(DATA_28_DIR / bad_name, tx)

    def test_stratified_splits_rejects_val_and_test_labels(self) -> None:
        tmp_out = PROJECT_ROOT / "artifacts" / "_tmp_test_splits.json"
        for bad_name in ("val_labels.npy", "test_labels.npy"):
            with self.assertRaises(ValueError):
                generate_stratified_splits(DATA_28_DIR / bad_name, tmp_out)

    def test_transforms_picklable_and_no_lambdas_or_vertical_flips(self) -> None:
        aug_src = (PROJECT_ROOT / "src" / "data" / "augmentations.py").read_text(encoding="utf-8")
        tree = ast.parse(aug_src)
        lambdas = [n for n in ast.walk(tree) if isinstance(n, ast.Lambda)]
        self.assertEqual(len(lambdas), 0, "Lambda transforms found in augmentations.py")
        self.assertNotIn("VerticalFlip", aug_src, "VerticalFlip is forbidden on OCT scans")

        for aug_v in ("aug_v1", "aug_v2", "aug_v3"):
            tx = build_simclr_transform(aug_v, 64)
            pickle.dumps(tx)
        pickle.dumps(build_finetune_transform(64))
        pickle.dumps(build_eval_transform(64))


@unittest.skipUnless((DATA_28_DIR / "train_images.npy").exists(), "octmnist_28 cache not present")
class TestOctmnist28Integrity(unittest.TestCase):
    """Runtime integrity checks on cached 28x28 OCTMNIST arrays and splits."""

    def test_official_shapes_and_dtypes(self) -> None:
        expected = {"train": 97477, "val": 10832, "test": 1000}
        for split, n in expected.items():
            imgs = np.load(DATA_28_DIR / f"{split}_images.npy", mmap_mode="r")
            lbls = np.load(DATA_28_DIR / f"{split}_labels.npy", mmap_mode="r")
            self.assertEqual(imgs.dtype, np.uint8)
            self.assertEqual(lbls.dtype, np.int64)
            self.assertEqual(imgs.shape, (n, 28, 28))
            self.assertEqual(lbls.shape, (n,))

    def test_stratified_subsets_within_train_bounds_and_all_classes(self) -> None:
        splits_path = DATA_28_DIR / "splits.json"
        self.assertTrue(splits_path.is_file(), "splits.json missing")
        payload = json.loads(splits_path.read_text(encoding="utf-8"))
        self.assertEqual(payload["num_train"], 97477)
        self.assertEqual(len(payload["splits"]), len(BUDGETS) * len(SEEDS))

        train_labels = np.load(DATA_28_DIR / "train_labels.npy", mmap_mode="r")
        for b in BUDGETS:
            for s in SEEDS:
                key = f"b{b}_s{s}"
                self.assertIn(key, payload["splits"])
                idxs = np.asarray(payload["splits"][key], dtype=np.int64)
                self.assertTrue((idxs >= 0).all() and (idxs < 97477).all())
                self.assertEqual(len(np.unique(idxs)), len(idxs), f"Duplicate indices in {key}")
                self.assertEqual(set(np.unique(train_labels[idxs]).tolist()), {0, 1, 2, 3})

    def test_dedup_val_has_zero_train_overlap_and_zero_within_val_dups(self) -> None:
        dedup_path = DATA_28_DIR / "dedup_val_indices.json"
        if not dedup_path.is_file():
            self.skipTest("dedup_val_indices.json not generated yet")
        payload = json.loads(dedup_path.read_text(encoding="utf-8"))
        strict_idxs = payload["strict_unique_val_indices"]

        train_imgs = np.load(DATA_28_DIR / "train_images.npy", mmap_mode="r")
        val_imgs = np.load(DATA_28_DIR / "val_images.npy", mmap_mode="r")

        train_hashes = {
            hashlib.md5(np.ascontiguousarray(train_imgs[i]).tobytes()).hexdigest()
            for i in range(train_imgs.shape[0])
        }
        val_hashes = [
            hashlib.md5(np.ascontiguousarray(val_imgs[j]).tobytes()).hexdigest()
            for j in strict_idxs
        ]
        self.assertEqual(len(set(val_hashes) & train_hashes), 0)
        self.assertEqual(len(set(val_hashes)), len(val_hashes))


if __name__ == "__main__":
    unittest.main()
