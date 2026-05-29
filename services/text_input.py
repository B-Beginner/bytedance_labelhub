from __future__ import annotations

from dataclasses import dataclass, field
import importlib.util
from pathlib import Path

import pandas as pd

from .case_index import PROJECT_ROOT


def _load_text_feature_extractor_class():
    module_path = PROJECT_ROOT / "modules" / "text_features.py"
    spec = importlib.util.spec_from_file_location("ovcf_demo_text_features", module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"无法加载文本特征模块: {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.TextFeatureExtractor


TextFeatureExtractor = _load_text_feature_extractor_class()

DISEASE_CATEGORIES = TextFeatureExtractor.DISEASE_CATEGORIES
IMAGING_CATEGORIES = TextFeatureExtractor.IMAGING_CATEGORIES
TCM_CATEGORIES = TextFeatureExtractor.TCM_CATEGORIES


def text_feature_columns() -> list[str]:
    return (
        ["age_zscore", "sex_male", "sex_female"]
        + [f"{d}_{v}" for d in DISEASE_CATEGORIES for v in ["有", "无"]]
        + [f"{c}_{v}" for c in IMAGING_CATEGORIES for v in ["有", "无"]]
        + [f"tcm_{c}" for c in TCM_CATEGORIES]
    )


def age_stats(project_root: Path = PROJECT_ROOT) -> tuple[float, float]:
    basic_info = pd.read_csv(project_root / "paper" / "basic_info.csv")
    ages = pd.to_numeric(basic_info["年龄(age)"], errors="coerce")
    return float(ages.mean()), float(ages.std() or 1.0)


@dataclass
class TextFeatureInput:
    age: float = 65.0
    sex: str = "女"
    diseases_present: list[str] = field(default_factory=list)
    imaging_present: list[str] = field(default_factory=list)
    tcm_present: list[str] = field(default_factory=list)

    def to_vector(self, age_mean: float, age_std: float) -> pd.DataFrame:
        values: dict[str, float] = {col: 0.0 for col in text_feature_columns()}
        values["age_zscore"] = (float(self.age) - age_mean) / (age_std or 1.0)
        values["sex_male"] = 1.0 if self.sex == "男" else 0.0
        values["sex_female"] = 1.0 if self.sex == "女" else 0.0

        for category in DISEASE_CATEGORIES:
            present = category in self.diseases_present
            values[f"{category}_有"] = 1.0 if present else 0.0
            values[f"{category}_无"] = 0.0 if present else 1.0

        for category in IMAGING_CATEGORIES:
            present = category in self.imaging_present
            values[f"{category}_有"] = 1.0 if present else 0.0
            values[f"{category}_无"] = 0.0 if present else 1.0

        for category in TCM_CATEGORIES:
            values[f"tcm_{category}"] = 1.0 if category in self.tcm_present else 0.0

        return pd.DataFrame([values], columns=text_feature_columns())


def load_text_feature_cache(project_root: Path = PROJECT_ROOT) -> pd.DataFrame:
    extractor = TextFeatureExtractor(data_dir=str(project_root / "paper"))
    return extractor.get_text_features()


def cached_text_vector(case_id: str, project_root: Path = PROJECT_ROOT) -> pd.DataFrame | None:
    df = load_text_feature_cache(project_root)
    if case_id in df.index:
        return df.loc[[case_id]].copy()
    return None
