from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import tempfile

import nibabel as nib
import numpy as np
from PIL import Image, ImageDraw

from .segmentation import MUSCLE_LABELS, normalize_slice


@dataclass(frozen=True)
class DisplaySlice:
    image: Image.Image
    slice_index: int
    original_shape: tuple[int, int]
    display_shape: tuple[int, int]


@dataclass(frozen=True)
class ManualLabelExport:
    path: Path
    filename: str
    label_counts: dict[int, int]
    slice_index: int


def make_display_slice(mri_data: np.ndarray, slice_index: int, max_side: int = 720) -> DisplaySlice:
    if mri_data.ndim == 2:
        slice_2d = mri_data
        safe_index = 0
    else:
        safe_index = int(np.clip(slice_index, 0, mri_data.shape[2] - 1))
        slice_2d = mri_data[:, :, safe_index]

    base = (normalize_slice(slice_2d) * 255).astype(np.uint8)
    image = Image.fromarray(base, mode="L").convert("RGB").transpose(Image.Transpose.ROTATE_270)
    height, width = base.shape
    scale = min(1.0, max_side / max(width, height))
    if scale < 1.0:
        display_size = (max(1, int(round(width * scale))), max(1, int(round(height * scale))))
        image = image.resize(display_size, Image.Resampling.BILINEAR)

    display_width, display_height = image.size
    return DisplaySlice(
        image=image,
        slice_index=safe_index,
        original_shape=(height, width),
        display_shape=(display_height, display_width),
    )


def rasterize_canvas_objects(
    canvas_objects: list[dict],
    display_shape: tuple[int, int],
    original_shape: tuple[int, int],
) -> np.ndarray:
    display_height, display_width = display_shape
    label_image = Image.new("L", (display_width, display_height), 0)
    draw = ImageDraw.Draw(label_image)

    for obj in canvas_objects:
        points = _object_points(obj, display_shape)
        if len(points) >= 3:
            draw.polygon(points, fill=1)

    label_image = label_image.transpose(Image.Transpose.ROTATE_90)
    if original_shape != display_shape:
        original_height, original_width = original_shape
        label_image = label_image.resize((original_width, original_height), Image.Resampling.NEAREST)

    return np.asarray(label_image, dtype=bool)


def merge_slice_label(
    label_volume: np.ndarray,
    slice_mask: np.ndarray,
    slice_index: int,
    label_value: int,
) -> np.ndarray:
    merged = np.asarray(label_volume).copy()
    if merged.ndim == 2:
        merged[slice_mask] = label_value
        return merged

    safe_index = int(np.clip(slice_index, 0, merged.shape[2] - 1))
    slice_data = merged[:, :, safe_index]
    slice_data[slice_mask] = label_value
    merged[:, :, safe_index] = slice_data
    return merged


def clear_slice_label(label_volume: np.ndarray, slice_index: int, label_value: int) -> np.ndarray:
    cleared = np.asarray(label_volume).copy()
    if cleared.ndim == 2:
        cleared[cleared == label_value] = 0
        return cleared

    safe_index = int(np.clip(slice_index, 0, cleared.shape[2] - 1))
    slice_data = cleared[:, :, safe_index]
    slice_data[slice_data == label_value] = 0
    cleared[:, :, safe_index] = slice_data
    return cleared


def export_label_volume(
    reference_image: nib.Nifti1Image,
    label_volume: np.ndarray,
    filename: str = "Segmentation-manual-label.nii.gz",
) -> ManualLabelExport:
    labels = np.asarray(label_volume, dtype=np.uint8)
    header = reference_image.header.copy()
    header.set_data_dtype(np.uint8)
    output_image = nib.Nifti1Image(labels, reference_image.affine, header)

    output_dir = Path(tempfile.mkdtemp(prefix="ovcf_manual_label_"))
    output_path = output_dir / filename
    nib.save(output_image, str(output_path))

    counts = {label: int((labels == label).sum()) for label in MUSCLE_LABELS}
    non_empty_slices = np.where(np.isin(labels, list(MUSCLE_LABELS)).sum(axis=(0, 1)) > 0)[0] if labels.ndim == 3 else np.array([0])
    slice_index = int(non_empty_slices[0]) if len(non_empty_slices) else 0
    return ManualLabelExport(output_path, filename, counts, slice_index)


def empty_label_volume(reference_image: nib.Nifti1Image) -> np.ndarray:
    return np.zeros(reference_image.shape, dtype=np.uint8)


def _object_points(obj: dict, display_shape: tuple[int, int]) -> list[tuple[float, float]]:
    obj_type = str(obj.get("type", "")).lower()
    left = float(obj.get("left", 0) or 0)
    top = float(obj.get("top", 0) or 0)
    scale_x = float(obj.get("scaleX", 1) or 1)
    scale_y = float(obj.get("scaleY", 1) or 1)
    width = float(obj.get("width", 0) or 0) * scale_x
    height = float(obj.get("height", 0) or 0) * scale_y

    if obj_type == "rect":
        return [(left, top), (left + width, top), (left + width, top + height), (left, top + height)]

    if obj_type in {"circle", "ellipse"}:
        radius_x = float(obj.get("radius", obj.get("rx", 0)) or 0) * scale_x
        radius_y = float(obj.get("radius", obj.get("ry", 0)) or 0) * scale_y
        center_x = left + radius_x
        center_y = top + radius_y
        angles = np.linspace(0, 2 * np.pi, 48, endpoint=False)
        return [(center_x + radius_x * np.cos(a), center_y + radius_y * np.sin(a)) for a in angles]

    if obj_type in {"polygon", "polyline"} and isinstance(obj.get("points"), list):
        raw_points = [(float(point.get("x", 0) or 0), float(point.get("y", 0) or 0)) for point in obj["points"]]
        path_offset = obj.get("pathOffset")
        if not isinstance(path_offset, dict):
            path_offset = {}
        centered = _centered_points(raw_points, obj, path_offset)
        translated = [(left + x * scale_x, top + y * scale_y) for x, y in raw_points]
        return _best_canvas_points([translated, centered, raw_points], display_shape)

    if obj_type == "path" and isinstance(obj.get("path"), list):
        raw_points: list[tuple[float, float]] = []
        for command in obj["path"]:
            if not isinstance(command, list) or len(command) < 3:
                continue
            if str(command[0]).upper() not in {"M", "L"}:
                continue
            raw_points.append((float(command[1]), float(command[2])))
        path_offset = obj.get("pathOffset")
        if not isinstance(path_offset, dict):
            path_offset = {}
        centered = _centered_points(raw_points, obj, path_offset)
        translated = [(left + x * scale_x, top + y * scale_y) for x, y in raw_points]
        return _best_canvas_points([raw_points, translated, centered], display_shape)

    return []


def _centered_points(raw_points: list[tuple[float, float]], obj: dict, path_offset: dict) -> list[tuple[float, float]]:
    left = float(obj.get("left", 0) or 0)
    top = float(obj.get("top", 0) or 0)
    width = float(obj.get("width", 0) or 0)
    height = float(obj.get("height", 0) or 0)
    scale_x = float(obj.get("scaleX", 1) or 1)
    scale_y = float(obj.get("scaleY", 1) or 1)
    offset_x = float(path_offset.get("x", width / 2) or 0)
    offset_y = float(path_offset.get("y", height / 2) or 0)
    return [
        (left + width * scale_x / 2 + (x - offset_x) * scale_x, top + height * scale_y / 2 + (y - offset_y) * scale_y)
        for x, y in raw_points
    ]


def _best_canvas_points(
    candidates: list[list[tuple[float, float]]],
    display_shape: tuple[int, int],
) -> list[tuple[float, float]]:
    display_height, display_width = display_shape

    def penalty(points: list[tuple[float, float]]) -> float:
        if not points:
            return float("inf")
        xs = [p[0] for p in points]
        ys = [p[1] for p in points]
        outside = sum(max(0.0, -x) + max(0.0, x - display_width) + max(0.0, -y) + max(0.0, y - display_height) for x, y in points)
        span = max(xs) - min(xs) + max(ys) - min(ys)
        return outside + (0.001 / max(span, 1.0))

    return min(candidates, key=penalty)
