from __future__ import annotations

import json
import warnings
from datetime import datetime
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from demo_app.services.text_input import age_stats, load_text_feature_cache, text_feature_columns


MODEL_PATH = PROJECT_ROOT / "demo_app" / "models" / "ovcf_demo_model.joblib"


def _load_pickle_df(path: Path, key: str) -> pd.DataFrame:
    import pickle

    with path.open("rb") as f:
        obj = pickle.load(f)
    df = obj[key].copy()
    df["patient_id"] = df["patient_id"].astype(str).str.strip()
    return df


def _prefix_features(df: pd.DataFrame, prefix: str) -> pd.DataFrame:
    keep = df.copy()
    drop_cols = [col for col in ["target_class", "slice_index"] if col in keep.columns]
    keep = keep.drop(columns=drop_cols)
    renamed = {
        col: f"{prefix}{col}"
        for col in keep.columns
        if col != "patient_id"
    }
    return keep.rename(columns=renamed)


def build_training_table(project_root: Path = PROJECT_ROOT) -> tuple[pd.DataFrame, pd.Series, list[str], list[str]]:
    radiomics = pd.read_csv(project_root / "paper" / "radiomics_features.csv")
    radiomics["patient_id"] = radiomics["patient_id"].astype(str).str.strip()
    features_2d = _load_pickle_df(project_root / "paper" / "extracted_2d_features.pkl", "df_2d")
    features_3d = _load_pickle_df(project_root / "paper" / "extracted_3d_features.pkl", "df_3d")
    text = load_text_feature_cache(project_root).reset_index().rename(columns={"index": "patient_id"})
    text["patient_id"] = text["patient_id"].astype(str).str.strip()

    df = radiomics[["patient_id", "target_class"]].merge(
        _prefix_features(radiomics.drop(columns=["target_class"]), "radio__"),
        on="patient_id",
        how="inner",
    )
    df = df.merge(_prefix_features(features_2d, "morph2d__"), on="patient_id", how="inner")
    df = df.merge(_prefix_features(features_3d, "morph3d__"), on="patient_id", how="inner")
    df = df.merge(text, on="patient_id", how="inner")

    y = df["target_class"].astype(int)
    feature_columns = [col for col in df.columns if col not in {"patient_id", "target_class"}]
    X = df[feature_columns].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    observed = X.notna().any(axis=0)
    non_constant = X.nunique(dropna=True) > 1
    X = X.loc[:, observed & non_constant]
    feature_columns = list(X.columns)
    return X, y, feature_columns, text_feature_columns()


def train_demo_model(project_root: Path = PROJECT_ROOT) -> dict:
    X, y, feature_columns, text_columns = build_training_table(project_root)
    k = max(5, min(45, X.shape[0] // 2, X.shape[1]))
    pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("selector", SelectKBest(score_func=f_classif, k=k)),
            (
                "classifier",
                LogisticRegression(
                    C=0.8,
                    class_weight="balanced",
                    max_iter=3000,
                    random_state=42,
                ),
            ),
        ]
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Features .* are constant")
        warnings.filterwarnings("ignore", category=RuntimeWarning)
        cv_prob = cross_val_predict(pipeline, X, y, cv=cv, method="predict_proba")[:, 1]
    cv_pred = (cv_prob >= 0.5).astype(int)
    metrics = {
        "cv_auc": float(roc_auc_score(y, cv_prob)),
        "cv_accuracy": float(accuracy_score(y, cv_pred)),
        "n_samples": int(X.shape[0]),
        "n_features": int(X.shape[1]),
        "selected_features": int(k),
    }

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Features .* are constant")
        warnings.filterwarnings("ignore", category=RuntimeWarning)
        pipeline.fit(X, y)
    age_mean, age_std = age_stats(project_root)
    artifact = {
        "model_version": "ovcf-demo-logreg-v1",
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "pipeline": pipeline,
        "feature_columns": feature_columns,
        "text_columns": text_columns,
        "imaging_columns": [c for c in feature_columns if c not in text_columns],
        "age_mean": age_mean,
        "age_std": age_std,
        "metrics": metrics,
    }
    return artifact


def train_and_save(model_path: Path = MODEL_PATH, project_root: Path = PROJECT_ROOT) -> Path:
    model_path.parent.mkdir(parents=True, exist_ok=True)
    artifact = train_demo_model(project_root)
    joblib.dump(artifact, model_path)

    metrics_path = model_path.with_suffix(".metrics.json")
    metrics_path.write_text(
        json.dumps(
            {
                "model_version": artifact["model_version"],
                "trained_at": artifact["trained_at"],
                "metrics": artifact["metrics"],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return model_path


if __name__ == "__main__":
    path = train_and_save()
    print(f"saved demo model: {path}")
