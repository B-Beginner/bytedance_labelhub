from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

from .case_index import PROJECT_ROOT
from .segmentation import MUSCLE_LABELS


MUSCLE_KEYS = {
    1: "psoas",
    2: "quadratus",
    3: "erector",
    4: "multifidus",
}


@dataclass
class FeatureBundle:
    measurements: pd.DataFrame
    radiomics: pd.DataFrame
    model_features: pd.Series
    summary: dict[str, float | int | str]


class FeatureService:
    def __init__(self, project_root: Path = PROJECT_ROOT):
        self.project_root = project_root
        self._radiomics_df = self._load_csv(project_root / "paper" / "radiomics_features.csv")
        self._features_2d = self._load_pickle_df(project_root / "paper" / "extracted_2d_features.pkl", "df_2d")
        self._features_3d = self._load_pickle_df(project_root / "paper" / "extracted_3d_features.pkl", "df_3d")

    @staticmethod
    def _load_csv(path: Path) -> pd.DataFrame:
        if not path.exists():
            return pd.DataFrame()
        df = pd.read_csv(path)
        if "patient_id" in df.columns:
            df["patient_id"] = df["patient_id"].astype(str).str.strip()
        return df

    @staticmethod
    def _load_pickle_df(path: Path, key: str) -> pd.DataFrame:
        if not path.exists():
            return pd.DataFrame()
        import pickle

        with path.open("rb") as f:
            obj = pickle.load(f)
        df = obj.get(key, pd.DataFrame()) if isinstance(obj, dict) else pd.DataFrame()
        if "patient_id" in df.columns:
            df["patient_id"] = df["patient_id"].astype(str).str.strip()
        return df

    def extract(self, mri_path: Path, mask_path: Path, case_id: str | None = None) -> FeatureBundle:
        measurements = compute_measurements(mask_path)
        radiomics = self.get_radiomics_table(case_id)
        model_features = self.get_model_feature_vector(case_id)
        summary = {
            "case_id": case_id or "uploaded_case",
            "total_volume_cm3": float(measurements["体积(cm3)"].sum()) if not measurements.empty else 0.0,
            "feature_count": int(model_features.shape[0]),
            "radiomics_count": int(len(radiomics)),
        }
        return FeatureBundle(measurements, radiomics, model_features, summary)

    def get_radiomics_table(self, case_id: str | None, limit: int = 36) -> pd.DataFrame:
        row = self._row_for_case(self._radiomics_df, case_id)
        if row is None:
            return pd.DataFrame(columns=["特征", "数值"])

        feature_items = []
        for key, value in row.items():
            if key in {"patient_id", "target_class"}:
                continue
            if pd.isna(value):
                continue
            feature_items.append((key, float(value)))

        preferred = [
            item for item in feature_items
            if "shape" in item[0] or "firstorder_Mean" in item[0] or "glcm" in item[0]
        ]
        shown = (preferred or feature_items)[:limit]
        return pd.DataFrame(shown, columns=["特征", "数值"])

    def get_model_feature_vector(self, case_id: str | None) -> pd.Series:
        pieces: list[pd.Series] = []
        for prefix, df in [
            ("radio__", self._radiomics_df),
            ("morph2d__", self._features_2d),
            ("morph3d__", self._features_3d),
        ]:
            row = self._row_for_case(df, case_id)
            if row is None:
                continue
            row = row.drop(labels=[c for c in ["patient_id", "target_class", "slice_index"] if c in row.index])
            row = pd.to_numeric(row, errors="coerce")
            row.index = [f"{prefix}{col}" for col in row.index]
            pieces.append(row)

        if not pieces:
            return pd.Series(dtype=float)
        return pd.concat(pieces).replace([np.inf, -np.inf], np.nan).astype(float)

    @staticmethod
    def _row_for_case(df: pd.DataFrame, case_id: str | None) -> pd.Series | None:
        if df.empty or not case_id or "patient_id" not in df.columns:
            return None
        matched = df[df["patient_id"].astype(str).str.strip() == str(case_id).strip()]
        if matched.empty:
            return None
        return matched.iloc[0].copy()


def compute_measurements(mask_path: Path) -> pd.DataFrame:
    img = nib.load(str(mask_path))
    mask = img.get_fdata()
    spacing = img.header.get_zooms()[:3]
    voxel_volume_mm3 = float(np.prod(spacing))
    pixel_area_mm2 = float(spacing[0] * spacing[1])
    total_voxels = sum(int((mask == label).sum()) for label in MUSCLE_LABELS)

    records = []
    for label, cn_name in MUSCLE_LABELS.items():
        region = mask == label
        voxels = int(region.sum())
        if voxels == 0:
            records.append(_empty_record(label, cn_name))
            continue

        slice_counts = region.sum(axis=(0, 1)) if region.ndim == 3 else np.array([voxels])
        max_area_cm2 = float(slice_counts.max() * pixel_area_mm2 / 100.0)
        volume_cm3 = float(voxels * voxel_volume_mm3 / 1000.0)
        coords = np.argwhere(region)
        bbox = coords.max(axis=0) - coords.min(axis=0) + 1
        left = int(region[: region.shape[0] // 2, :, :].sum()) if region.ndim == 3 else 0
        right = voxels - left if region.ndim == 3 else 0
        symmetry = 1.0 - abs(left - right) / max(voxels, 1)
        records.append(
            {
                "肌肉": cn_name,
                "标签": label,
                "体素数": voxels,
                "最大横截面积(cm2)": round(max_area_cm2, 3),
                "体积(cm3)": round(volume_cm3, 3),
                "体积占比": round(voxels / total_voxels, 4) if total_voxels else 0.0,
                "左右对称指数": round(float(symmetry), 4),
                "包围盒长宽高(voxel)": " x ".join(str(int(x)) for x in bbox),
            }
        )

    return pd.DataFrame(records)


def _empty_record(label: int, cn_name: str) -> dict[str, float | int | str]:
    return {
        "肌肉": cn_name,
        "标签": label,
        "体素数": 0,
        "最大横截面积(cm2)": 0.0,
        "体积(cm3)": 0.0,
        "体积占比": 0.0,
        "左右对称指数": 0.0,
        "包围盒长宽高(voxel)": "-",
    }
