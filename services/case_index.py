from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class DemoCase:
    case_id: str
    group: str
    target_class: int
    mri_path: Path
    mask_path: Path

    @property
    def display_name(self) -> str:
        group_name = "OVCF" if self.target_class == 1 else "健康对照"
        return f"{self.case_id} | {group_name}"


def _sorted_files(paths: Iterable[Path]) -> list[Path]:
    return sorted(paths, key=lambda p: str(p).lower())


def find_label_file(case_dir: Path) -> Path | None:
    if not case_dir.exists():
        return None
    label_files = _sorted_files(case_dir.rglob("*label*.nii.gz"))
    if not label_files:
        label_files = _sorted_files(case_dir.rglob("*.nii.gz"))
    return label_files[-1] if label_files else None


def find_mri_file(case_image_dir: Path) -> Path | None:
    if not case_image_dir.exists():
        return None

    preferred = _sorted_files(case_image_dir.rglob("L2-L3.nii.gz"))
    if preferred:
        return preferred[0]

    candidates = []
    for path in case_image_dir.rglob("*.nii.gz"):
        name = path.name.lower()
        if "segmentation" in name or "label" in name:
            continue
        if "t2_tse_tra" in name or "t2_tse_tra_msma" in name:
            candidates.append(path)
    if candidates:
        return _sorted_files(candidates)[0]

    fallback = [
        path for path in case_image_dir.rglob("*.nii.gz")
        if "segmentation" not in path.name.lower() and "label" not in path.name.lower()
    ]
    return _sorted_files(fallback)[0] if fallback else None


def build_case_index(project_root: Path = PROJECT_ROOT) -> list[DemoCase]:
    cases: list[DemoCase] = []
    groups = [
        ("healthy", 0),
        ("patient", 1),
    ]

    for group_name, target_class in groups:
        annotate_root = project_root / group_name / "annotate"
        image_root = project_root / group_name / "image"
        if not annotate_root.exists():
            continue

        for case_dir in sorted(p for p in annotate_root.iterdir() if p.is_dir()):
            case_id = case_dir.name
            mask_path = find_label_file(case_dir)
            mri_path = find_mri_file(image_root / case_id)
            if mask_path is None or mri_path is None:
                continue
            cases.append(
                DemoCase(
                    case_id=case_id,
                    group=group_name,
                    target_class=target_class,
                    mri_path=mri_path,
                    mask_path=mask_path,
                )
            )

    return sorted(cases, key=lambda c: (c.target_class, c.case_id))


def case_by_id(cases: list[DemoCase]) -> dict[str, DemoCase]:
    return {case.case_id: case for case in cases}
