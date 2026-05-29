from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from demo_app.services.case_index import build_case_index
from demo_app.services.features import FeatureService
from demo_app.services.predictor import OVCFPredictor
from demo_app.services.segmentation import (
    ExistingAnnotationSegmentationProvider,
    best_slice_index,
    load_nifti_array,
    make_overlay,
)
from demo_app.services.text_extraction import (
    OUTPUT_FIELDS,
    TextExtractionConfig,
    TextExtractionConfigError,
    extract_report_text,
)
from demo_app.services.text_input import TextFeatureInput, cached_text_vector


def main() -> None:
    assert len(OUTPUT_FIELDS) == 21
    assert "骨折诊断" in OUTPUT_FIELDS
    try:
        extract_report_text("", "", TextExtractionConfig(api_key=None))
    except TextExtractionConfigError:
        pass
    else:
        raise AssertionError("missing API key should raise TextExtractionConfigError")

    cases = build_case_index(PROJECT_ROOT)
    assert len(cases) == 75, f"expected 75 demo cases, got {len(cases)}"
    assert sum(c.target_class == 0 for c in cases) == 43
    assert sum(c.target_class == 1 for c in cases) == 32

    provider = ExistingAnnotationSegmentationProvider(cases)
    feature_service = FeatureService(PROJECT_ROOT)
    predictor = OVCFPredictor()

    selected = [c for c in cases if c.target_class == 0][:3] + [c for c in cases if c.target_class == 1][:3]
    for case in selected:
        segmentation = provider.predict(case.mri_path, case.case_id)
        mri, _ = load_nifti_array(case.mri_path)
        mask, _ = load_nifti_array(segmentation.mask_path)
        labels = set(mask.astype(int).ravel()) & {1, 2, 3, 4}
        assert labels == {1, 2, 3, 4}, f"{case.case_id} labels={labels}"

        idx = best_slice_index(mask)
        overlay = make_overlay(mri[:, :, min(idx, mri.shape[2] - 1)], mask[:, :, idx])
        assert overlay.ndim == 3 and overlay.shape[2] == 3 and overlay.sum() > 0

        bundle = feature_service.extract(case.mri_path, segmentation.mask_path, case.case_id)
        assert bundle.measurements.shape[0] == 4
        assert bundle.summary["total_volume_cm3"] > 0
        assert bundle.radiomics.shape[0] > 0

        text = cached_text_vector(case.case_id, PROJECT_ROOT)
        if text is None:
            text = TextFeatureInput().to_vector(predictor.age_mean, predictor.age_std)
        assert text.shape[1] == 32

        prediction = predictor.predict(bundle.model_features, text)
        assert 0 <= prediction.probability <= 1
        print(case.case_id, round(prediction.probability, 4), prediction.risk_level)

    print("demo smoke test passed")


if __name__ == "__main__":
    main()
