from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import nibabel as nib
import numpy as np

from .case_index import DemoCase


MUSCLE_LABELS = {
    1: "腰大肌",
    2: "腰方肌",
    3: "竖脊肌",
    4: "多裂肌",
}

LABEL_COLORS = {
    1: np.array([230, 77, 61], dtype=np.float32),
    2: np.array([43, 145, 120], dtype=np.float32),
    3: np.array([55, 113, 200], dtype=np.float32),
    4: np.array([220, 168, 52], dtype=np.float32),
}


@dataclass(frozen=True)
class SegmentationResult:
    mask_path: Path
    source: str
    label_map: dict[int, str]


class SegmentationProvider(Protocol):
    def predict(self, mri_path: Path, case_id: str | None = None) -> SegmentationResult:
        ...


class ExistingAnnotationSegmentationProvider:
    """Demo segmentation provider backed by existing manual annotations."""

    def __init__(self, cases: list[DemoCase]):
        self._cases = {case.case_id: case for case in cases}

    def predict(self, mri_path: Path, case_id: str | None = None) -> SegmentationResult:
        if case_id and case_id in self._cases:
            mask_path = self._cases[case_id].mask_path
        else:
            matches = [case for case in self._cases.values() if case.mri_path == Path(mri_path)]
            if not matches:
                raise ValueError("未找到与该 MRI 匹配的演示标注。")
            mask_path = matches[0].mask_path

        return SegmentationResult(
            mask_path=mask_path,
            source="existing_annotation_demo",
            label_map=MUSCLE_LABELS.copy(),
        )


def load_nifti_array(path: Path) -> tuple[np.ndarray, nib.Nifti1Image]:
    image = nib.load(str(path))
    return image.get_fdata(), image


def best_slice_index(mask: np.ndarray) -> int:
    if mask.ndim < 3:
        return 0
    muscle_voxels = np.isin(mask, list(MUSCLE_LABELS))
    per_slice = muscle_voxels.sum(axis=(0, 1))
    if per_slice.max() == 0:
        return mask.shape[2] // 2
    return int(per_slice.argmax())


def normalize_slice(slice_2d: np.ndarray) -> np.ndarray:
    arr = np.asarray(slice_2d, dtype=np.float32)
    low, high = np.percentile(arr, [1, 99])
    if high <= low:
        high = float(arr.max())
        low = float(arr.min())
    if high <= low:
        return np.zeros(arr.shape, dtype=np.float32)
    return np.clip((arr - low) / (high - low), 0, 1)


def make_overlay(mri_slice: np.ndarray, mask_slice: np.ndarray, alpha: float = 0.42) -> np.ndarray:
    base = normalize_slice(mri_slice)
    rgb = np.repeat((base * 255).astype(np.float32)[..., None], 3, axis=2)
    for label, color in LABEL_COLORS.items():
        region = mask_slice == label
        if np.any(region):
            rgb[region] = (1 - alpha) * rgb[region] + alpha * color
    return np.clip(rgb, 0, 255).astype(np.uint8)
