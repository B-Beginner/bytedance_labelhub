from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .case_index import PROJECT_ROOT


DEFAULT_MODEL_PATH = PROJECT_ROOT / "demo_app" / "models" / "ovcf_demo_model.joblib"


@dataclass
class PredictionResult:
    probability: float
    risk_level: str
    model_version: str
    input_summary: dict[str, float | int | str]


class OVCFPredictor:
    def __init__(self, model_path: Path = DEFAULT_MODEL_PATH):
        self.model_path = model_path
        self.artifact = self._load_or_train()

    def _load_or_train(self) -> dict:
        if not self.model_path.exists():
            from demo_app.scripts.export_demo_model import train_and_save

            train_and_save(self.model_path)
        return joblib.load(self.model_path)

    @property
    def age_mean(self) -> float:
        return float(self.artifact.get("age_mean", 65.0))

    @property
    def age_std(self) -> float:
        return float(self.artifact.get("age_std", 1.0) or 1.0)

    @property
    def metrics(self) -> dict:
        return dict(self.artifact.get("metrics", {}))

    def predict(self, imaging_features: pd.Series, text_features: pd.DataFrame) -> PredictionResult:
        feature_columns = list(self.artifact["feature_columns"])
        text_row = text_features.iloc[0] if not text_features.empty else pd.Series(dtype=float)
        combined = pd.concat([imaging_features, text_row])
        row = pd.DataFrame([{col: combined.get(col, np.nan) for col in feature_columns}])
        row = row.apply(pd.to_numeric, errors="coerce")
        probability = float(self.artifact["pipeline"].predict_proba(row)[0, 1])
        return PredictionResult(
            probability=probability,
            risk_level=_risk_level(probability),
            model_version=str(self.artifact.get("model_version", "unknown")),
            input_summary={
                "影像特征数": int(imaging_features.dropna().shape[0]),
                "文本特征数": int(text_row.dropna().shape[0]),
                "模型特征数": int(len(feature_columns)),
                "训练样本数": int(self.metrics.get("n_samples", 0)),
                "交叉验证AUC": round(float(self.metrics.get("cv_auc", 0.0)), 4),
            },
        )


def _risk_level(probability: float) -> str:
    if probability >= 0.66:
        return "高风险"
    if probability >= 0.33:
        return "中风险"
    return "低风险"
