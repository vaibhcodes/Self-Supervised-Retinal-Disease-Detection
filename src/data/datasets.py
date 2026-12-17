"""Pipeline 3: Worker-safe memory-mapped OCTMNIST datasets for Windows multiprocessing."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Sequence

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset


class MemmapOCTDataset(Dataset):
    """Memory-mapped OCTMNIST dataset opening .npy files lazily with mmap_mode='r'."""

    def __init__(
        self,
        images_path: str | Path,
        labels_path: str | Path,
        indices: Sequence[int] | np.ndarray | None = None,
        transform: Callable | None = None,
    ) -> None:
        self.images_path = Path(images_path)
        self.labels_path = Path(labels_path)
        self.transform = transform

        labels_mmap = np.load(self.labels_path, mmap_mode="r")
        total_len = int(labels_mmap.shape[0])
        images_mmap = np.load(self.images_path, mmap_mode="r")
        if int(images_mmap.shape[0]) != total_len:
            raise ValueError(
                f"Image count ({images_mmap.shape[0]}) != label count ({total_len})"
            )

        if indices is not None:
            self.indices: np.ndarray | None = np.asarray(indices, dtype=np.int64)
            self._length = int(self.indices.shape[0])
        else:
            self.indices = None
            self._length = total_len

        self._images: np.ndarray | None = None
        self._labels: np.ndarray | None = None

    def _ensure_open(self) -> None:
        if self._images is None:
            self._images = np.load(self.images_path, mmap_mode="r")
        if self._labels is None:
            self._labels = np.load(self.labels_path, mmap_mode="r")

    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        state["_images"] = None
        state["_labels"] = None
        return state

    def __len__(self) -> int:
        return self._length

    def __getitem__(self, idx: int) -> tuple[torch.Tensor | Image.Image, int]:
        self._ensure_open()
        real_idx = int(self.indices[idx]) if self.indices is not None else int(idx)
        img_arr = np.asarray(self._images[real_idx], dtype=np.uint8)
        if img_arr.ndim == 3 and img_arr.shape[-1] == 1:
            img_arr = img_arr.squeeze(-1)
        img = Image.fromarray(img_arr, mode="L")
        label = int(self._labels[real_idx])

        if self.transform is not None:
            img = self.transform(img)
        return img, label


class SimCLRTrainDataset(Dataset):
    """Unlabeled train-only memory-mapped dataset returning two augmented views for SimCLR."""

    def __init__(
        self,
        images_path: str | Path,
        two_view_transform: Callable,
    ) -> None:
        self.images_path = Path(images_path)
        if "val_" in self.images_path.name or "test_" in self.images_path.name:
            raise ValueError(
                f"SimCLRTrainDataset must only use train_images.npy, got: {self.images_path}"
            )
        self.two_view_transform = two_view_transform

        images_mmap = np.load(self.images_path, mmap_mode="r")
        self._length = int(images_mmap.shape[0])
        self._images: np.ndarray | None = None

    def _ensure_open(self) -> None:
        if self._images is None:
            self._images = np.load(self.images_path, mmap_mode="r")

    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        state["_images"] = None
        return state

    def __len__(self) -> int:
        return self._length

    def __getitem__(self, idx: int) -> tuple[tuple[torch.Tensor, torch.Tensor], int]:
        self._ensure_open()
        img_arr = np.asarray(self._images[int(idx)], dtype=np.uint8)
        if img_arr.ndim == 3 and img_arr.shape[-1] == 1:
            img_arr = img_arr.squeeze(-1)
        img = Image.fromarray(img_arr, mode="L")
        view1, view2 = self.two_view_transform(img)
        return (view1, view2), int(idx)
