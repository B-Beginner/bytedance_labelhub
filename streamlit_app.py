from __future__ import annotations

from io import BytesIO
import hashlib
import json
from importlib import import_module
import sys
import tempfile
from pathlib import Path

import pandas as pd
import numpy as np
from PIL import Image
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from demo_app.services.case_index import DemoCase, build_case_index
from demo_app.services.features import FeatureService
from demo_app.services.manual_roi import (
    clear_slice_label,
    empty_label_volume,
    export_label_volume,
    make_display_slice,
    merge_slice_label,
    rasterize_canvas_objects,
)
from demo_app.services.predictor import OVCFPredictor
from demo_app.services.segmentation import (
    LABEL_COLORS,
    ExistingAnnotationSegmentationProvider,
    MUSCLE_LABELS,
    best_slice_index,
    load_nifti_array,
    make_overlay,
)
from demo_app.services.text_input import (
    DISEASE_CATEGORIES,
    IMAGING_CATEGORIES,
    TCM_CATEGORIES,
    TextFeatureInput,
    cached_text_vector,
)
from demo_app.services.text_extraction import (
    OUTPUT_FIELDS,
    PROMPT,
    TextExtractionConfig,
    TextExtractionConfigError,
    build_example_table,
    read_excel_preview,
    extract_text_rows,
)


st.set_page_config(layout="wide")

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.2rem; padding-bottom: 2rem; }
    [data-testid="stMetricValue"] { font-size: 1.85rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def get_cases() -> list[DemoCase]:
    return build_case_index(PROJECT_ROOT)


@st.cache_resource(show_spinner=False)
def get_feature_service() -> FeatureService:
    return FeatureService(PROJECT_ROOT)


@st.cache_resource(show_spinner=False)
def get_predictor() -> OVCFPredictor:
    return OVCFPredictor()


@st.cache_data(show_spinner=False)
def get_cached_text(case_id: str) -> pd.DataFrame | None:
    return cached_text_vector(case_id, PROJECT_ROOT)


@st.cache_resource(show_spinner=False)
def _cached_nifti(path: str):
    return load_nifti_array(Path(path))


def _save_upload(uploaded_file, suffix: str, scope: str) -> Path:
    uploads = st.session_state.setdefault("_ovcf_upload_paths", {})
    key = _upload_cache_key(uploaded_file, scope)
    if key in uploads and Path(uploads[key]).exists():
        return Path(uploads[key])

    temp_dir = Path(tempfile.mkdtemp(prefix=f"ovcf_{scope}_"))
    path = temp_dir / f"uploaded{suffix}"
    path.write_bytes(bytes(uploaded_file.getbuffer()))
    uploads[key] = str(path)
    return path


def _upload_cache_key(uploaded_file, scope: str) -> str:
    file_id = getattr(uploaded_file, "file_id", None)
    size = getattr(uploaded_file, "size", None)
    if file_id:
        fingerprint = str(file_id)
    else:
        fingerprint = hashlib.sha256(uploaded_file.getbuffer()).hexdigest()
    return f"{scope}:{uploaded_file.name}:{size}:{fingerprint}"


def _nifti_suffix(filename: str) -> str:
    name = filename.lower()
    if name.endswith(".nii.gz"):
        return ".nii.gz"
    if name.endswith(".nii"):
        return ".nii"
    return ".nii.gz"


def _manual_text_form(predictor: OVCFPredictor) -> pd.DataFrame:
    col_age, col_sex = st.columns([1, 1])
    with col_age:
        age = st.number_input("年龄", min_value=1, max_value=110, value=65, step=1)
    with col_sex:
        sex = st.radio("性别", ["女", "男"], horizontal=True)

    diseases = st.multiselect("疾病史", DISEASE_CATEGORIES)
    imaging = st.multiselect("影像报告分类", IMAGING_CATEGORIES)
    tcm = st.multiselect("中医证型", TCM_CATEGORIES)
    text_input = TextFeatureInput(float(age), sex, diseases, imaging, tcm)
    return text_input.to_vector(predictor.age_mean, predictor.age_std)


def _render_overlay(mri_path: Path, mask_path: Path, slice_idx: int | None = None) -> None:
    mri, _ = load_nifti_array(mri_path)
    mask, _ = load_nifti_array(mask_path)
    if slice_idx is None:
        slice_idx = best_slice_index(mask)
    slice_idx = max(0, min(int(slice_idx), mask.shape[2] - 1 if mask.ndim == 3 else 0))
    if mri.ndim == 3 and mask.ndim == 3 and mri.shape[:2] == mask.shape[:2]:
        mri_slice = mri[:, :, min(slice_idx, mri.shape[2] - 1)]
    else:
        mri_slice = mask[:, :, slice_idx] if mask.ndim == 3 else mask
    mask_slice = mask[:, :, slice_idx] if mask.ndim == 3 else mask
    mri_slice = np.rot90(mri_slice, k=-1)
    mask_slice = np.rot90(mask_slice, k=-1)
    overlay = make_overlay(mri_slice, mask_slice)
    image = Image.fromarray(overlay)
    target_height = 360
    target_width = max(1, round(image.width * target_height / image.height))
    resized = image.resize((target_width, target_height), Image.Resampling.LANCZOS)
    st.image(resized, caption=f"L2-L3 横断面 | slice {slice_idx}")


def _render_probability(probability: float, risk_level: str) -> None:
    st.metric("OVCF 概率", f"{probability:.1%}", risk_level)
    st.progress(min(max(probability, 0.0), 1.0))


def _canvas_label_color(label: int, alpha: float = 0.35) -> str:
    rgb = LABEL_COLORS[label].astype(int)
    return f"rgba({rgb[0]}, {rgb[1]}, {rgb[2]}, {alpha})"


def _manual_roi_background(mri_data: np.ndarray, label_volume: np.ndarray, slice_idx: int, max_side: int = 720) -> tuple[Image.Image, int]:
    display = make_display_slice(mri_data, slice_idx, max_side=max_side)
    if mri_data.ndim == 3:
        mri_slice = mri_data[:, :, display.slice_index]
        mask_slice = label_volume[:, :, display.slice_index]
    else:
        mri_slice = mri_data
        mask_slice = label_volume

    background = Image.fromarray(make_overlay(mri_slice, mask_slice))
    background = background.transpose(Image.Transpose.ROTATE_270)
    if background.size != display.image.size:
        background = background.resize(display.image.size, Image.Resampling.BILINEAR)
    return background, display.slice_index


def _load_canvas_component():
    try:
        import streamlit.elements.image as st_image
        from streamlit.elements.lib.image_utils import image_to_url
        from streamlit.elements.lib.layout_utils import LayoutConfig
    except ModuleNotFoundError:
        st_image = None
    else:
        if not hasattr(st_image, "image_to_url"):
            setattr(st_image, "image_to_url", lambda image, width, clamp, channels, output_format, image_id: image_to_url(
                image,
                LayoutConfig(width=width),
                clamp,
                channels,
                output_format,
                image_id,
            ))

    canvas_module = import_module("streamlit_drawable_canvas")
    return canvas_module.st_canvas


def _render_manual_roi(default_mri_path: Path, default_name: str) -> None:
    st.subheader("手动 ROI 标注")

    upload = st.file_uploader("导入待标注 MRI NIfTI", type=["nii", "gz"], key="manual_roi_mri")
    if upload:
        mri_path = _save_upload(upload, _nifti_suffix(upload.name), "manual_roi")
        case_name = upload.name
    else:
        mri_path = default_mri_path
        case_name = default_name

    try:
        mri_data, mri_image = _cached_nifti(str(mri_path))
    except Exception as exc:
        st.error(f"MRI 加载失败：{exc}")
        return

    state_key = f"manual_label::{mri_path}::{mri_image.shape}"
    if state_key not in st.session_state:
        st.session_state[state_key] = empty_label_volume(mri_image)

    label_options = {f"{label} | {name}": label for label, name in MUSCLE_LABELS.items()}

    left, right = st.columns([1.25, 0.75], gap="large")
    with left:
        drawing_mode = st.radio("绘制工具", ["polygon", "rect", "circle"], horizontal=True)

        max_slice = mri_data.shape[2] - 1 if mri_data.ndim == 3 else 0
        default_slice = max_slice // 2
        slice_idx = st.slider("横断层切片", 0, max_slice, default_slice, disabled=max_slice == 0)

        label_label = st.selectbox("当前 ROI 标签", list(label_options.keys()))
        label_value = label_options[label_label]

        display = make_display_slice(mri_data, slice_idx)
        label_volume = st.session_state[state_key]
        canvas_background, _ = _manual_roi_background(mri_data, label_volume, slice_idx)
        try:
            st_canvas = _load_canvas_component()
        except ModuleNotFoundError:
            st.warning("需要安装 `streamlit-drawable-canvas` 后才能在页面上画 ROI。")
            st.code("pip install streamlit-drawable-canvas", language="bash")
            return

        canvas_result = st_canvas(
            fill_color=_canvas_label_color(label_value),
            stroke_width=2,
            stroke_color=_canvas_label_color(label_value, alpha=0.95),
            background_image=canvas_background,
            update_streamlit=True,
            height=canvas_background.height,
            width=canvas_background.width,
            drawing_mode=drawing_mode,
            key=f"manual_canvas_{state_key}_{slice_idx}_{label_value}",
        )

        canvas_objects = (canvas_result.json_data or {}).get("objects", []) if canvas_result else []
        current_slice_mask = rasterize_canvas_objects(canvas_objects, display.display_shape, display.original_shape)

        c_add, c_clear = st.columns(2)
        if c_add.button("加入当前标签", type="primary"):
            if not current_slice_mask.any():
                st.warning("当前画布没有可导入的 ROI。")
            else:
                st.session_state[state_key] = merge_slice_label(
                    st.session_state[state_key],
                    current_slice_mask,
                    display.slice_index,
                    label_value,
                )
                st.success(f"已写入：{MUSCLE_LABELS[label_value]}")

        if c_clear.button("清除当前切片该标签"):
            st.session_state[state_key] = clear_slice_label(st.session_state[state_key], slice_idx, label_value)
            st.info(f"已清除当前切片的 {MUSCLE_LABELS[label_value]}")

def _render_review_roi(case: DemoCase) -> None:
    st.subheader("影像审核与修订")

    try:
        mri_data, mri_image = _cached_nifti(str(case.mri_path))
        existing_label_volume, _ = _cached_nifti(str(case.mask_path))
    except Exception as exc:
        st.error(f"影像或标注加载失败：{exc}")
        return

    state_key = f"review_label::{case.case_id}::{mri_image.shape}"
    if state_key not in st.session_state:
        st.session_state[state_key] = np.asarray(existing_label_volume, dtype=np.uint8).copy()

    label_options = {f"{label} | {name}": label for label, name in MUSCLE_LABELS.items()}
    left, right = st.columns([1.25, 0.75], gap="large")
    with left:
        drawing_mode = st.radio("审核工具", ["polygon", "rect", "circle"], horizontal=True, key=f"review_drawing_mode::{case.case_id}")

        max_slice = mri_data.shape[2] - 1 if mri_data.ndim == 3 else 0
        default_slice = best_slice_index(existing_label_volume)
        slice_idx = st.slider(
            "横断层切片",
            0,
            max_slice,
            default_slice if default_slice <= max_slice else 0,
            key=f"review_slice::{case.case_id}",
        )

        label_label = st.selectbox("当前 ROI 标签", list(label_options.keys()), key=f"review_label_choice::{case.case_id}")
        label_value = label_options[label_label]

        display = make_display_slice(mri_data, slice_idx)
        label_volume = st.session_state[state_key]
        canvas_background, _ = _manual_roi_background(mri_data, label_volume, slice_idx)
        try:
            st_canvas = _load_canvas_component()
        except ModuleNotFoundError:
            st.warning("需要安装 `streamlit-drawable-canvas` 后才能在页面上画 ROI。")
            st.code("pip install streamlit-drawable-canvas", language="bash")
            return

        canvas_result = st_canvas(
            fill_color=_canvas_label_color(label_value),
            stroke_width=2,
            stroke_color=_canvas_label_color(label_value, alpha=0.95),
            background_image=canvas_background,
            update_streamlit=True,
            height=canvas_background.height,
            width=canvas_background.width,
            drawing_mode=drawing_mode,
            key=f"review_canvas_{state_key}_{slice_idx}_{label_value}",
        )

        canvas_objects = (canvas_result.json_data or {}).get("objects", []) if canvas_result else []
        current_slice_mask = rasterize_canvas_objects(canvas_objects, display.display_shape, display.original_shape)

        c_add, c_clear, c_export = st.columns([1.0, 1.2, 1.2])
        if c_add.button("加入当前标签", type="primary", key=f"review_add::{case.case_id}"):
            if not current_slice_mask.any():
                st.warning("当前画布没有可导入的 ROI。")
            else:
                st.session_state[state_key] = merge_slice_label(
                    st.session_state[state_key],
                    current_slice_mask,
                    display.slice_index,
                    label_value,
                )
                st.success(f"已写入：{MUSCLE_LABELS[label_value]}")

        if c_clear.button("清除当前切片该标签", key=f"review_clear::{case.case_id}"):
            st.session_state[state_key] = clear_slice_label(st.session_state[state_key], slice_idx, label_value)
            st.info(f"已清除当前切片的 {MUSCLE_LABELS[label_value]}")

        if c_export.button("导出当前修订结果", disabled=not (bool(np.any(st.session_state[state_key] > 0)) or bool(current_slice_mask.any())), key=f"review_export::{case.case_id}"):
            export_volume = st.session_state[state_key]
            if current_slice_mask.any():
                export_volume = merge_slice_label(export_volume, current_slice_mask, display.slice_index, label_value)
                st.session_state[state_key] = export_volume

            export = export_label_volume(mri_image, export_volume)
            st.success(f"已生成审核修订版 label NIfTI：{export.filename}")
            st.download_button(
                "下载修订标签",
                data=export.path.read_bytes(),
                file_name=export.filename,
                mime="application/gzip",
                key=f"review_download::{case.case_id}",
            )

def _render_text_extraction_tools() -> None:
    st.subheader("文本提取")
    env_config = TextExtractionConfig.from_env()
    cfg_left, cfg_mid, cfg_right = st.columns([1.5, 1, 1.2])
    with cfg_left:
        base_url = st.text_input("Base URL", value=env_config.base_url)
    with cfg_mid:
        model_id = st.text_input("Model", value=env_config.model_id)
    with cfg_right:
        api_key = st.text_input("API Key", value=env_config.api_key or "", type="password")

    config = TextExtractionConfig(
        model_id=model_id.strip() or env_config.model_id,
        base_url=base_url.strip() or env_config.base_url,
        api_key=api_key.strip() or None,
    )

    prompt_text = st.text_area(
        "抽取提示词",
        value=PROMPT,
        height=260,
        help="这里参考 langextract.ipynb 中的 prompt，可直接修改。",
    )

    with st.expander("示范数据", expanded=True):
        st.caption("每行是一条 extraction 示例；同一个 example_text 会自动归为同一个 ExampleData。attributes 请填写 JSON 对象。")
        example_df = build_example_table().copy()
        example_df["attributes"] = example_df["attributes"].apply(
            lambda value: json.dumps(value, ensure_ascii=False)
        )
        edited_examples = st.data_editor(
            example_df,
            num_rows="dynamic",
            width="stretch",
            hide_index=True,
            column_config={
                "example_text": st.column_config.TextColumn("example_text", width="large"),
                "class": st.column_config.TextColumn("class", width="small"),
                "text": st.column_config.TextColumn("text", width="large"),
                "attributes": st.column_config.TextColumn("attributes", width="large"),
            },
            key="text_extraction_examples",
        )
        st.download_button(
            "下载示范 Excel",
            data=_excel_download_bytes(example_df),
            file_name="ovcf_text_extraction_examples.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )
        # Header row: large area for title/table, small right column for entity count
        header_cols = st.columns([0.85, 0.15])
        with header_cols[0]:
            st.subheader("输出字段（示例）")
        with header_cols[1]:
            # compact metric shown at top-right of the output-fields area
            st.metric("实体字段数", f"{len(OUTPUT_FIELDS)}")

        # 尝试从 paper CSV 中读取若干示例行，作为输出字段的示例展示（表格占满宽度）
        try:
            sample_path = PROJECT_ROOT / "paper" / "门诊健康人影像报告文本特征.csv"
            if sample_path.exists():
                sample_raw = pd.read_csv(sample_path, dtype=str)
                # 保留 OUTPUT_FIELDS 对应的列（不存在的列补空）
                for col in OUTPUT_FIELDS:
                    if col not in sample_raw.columns:
                        sample_raw[col] = ""
                sample_display = sample_raw.loc[:, OUTPUT_FIELDS].fillna("")
                sample_display = sample_display.head(3).copy()
                sample_display.insert(0, "编号", range(1, len(sample_display) + 1))
                st.dataframe(sample_display, width="stretch", hide_index=True, use_container_width=True)
                st.download_button(
                    "下载输出示例 Excel",
                    data=_excel_download_bytes(sample_display),
                    file_name="example_output_fields.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                )
            else:
                raise FileNotFoundError("示例 CSV 未找到")
        except Exception:
            # 回退：按字段列表展示单列（表格占满宽度）
            fields_df = pd.DataFrame({"输出字段": OUTPUT_FIELDS})
            fields_df.index = pd.Index(range(1, len(fields_df) + 1))
            st.dataframe(fields_df, width="stretch", hide_index=False, use_container_width=True)

    if not config.api_key:
        st.warning("请输入 API Key 后再开始抽取。")

    excel_upload = st.file_uploader("导入待提取 Excel", type=["xlsx"], key="text_extraction_excel")
    if excel_upload is None:
        st.info("上传待提取 Excel 后，可以选择原文列和行范围并开始抽取。")
        return

    try:
        preview_df = read_excel_preview(excel_upload, nrows=8)
    except Exception as exc:
        st.error(f"无法读取 Excel：{exc}")
        return

    excel_upload.seek(0)
    full_df = pd.read_excel(excel_upload)
    total_rows = len(full_df)
    st.dataframe(preview_df, width="stretch", hide_index=True)

    source_column = st.selectbox(
        "原文列",
        options=full_df.columns.tolist(),
        index=0,
        help="选择要抽取的原文文本所在列。导出时会把这一列作为结果首列“原文”。",
    )

    col_start, col_end = st.columns(2)
    with col_start:
        start_row = st.number_input("起始行", min_value=1, max_value=max(total_rows, 1), value=1, step=1)
    with col_end:
        default_end = min(max(total_rows, 1), 3)
        end_row = st.number_input(
            "结束行",
            min_value=1,
            max_value=max(total_rows, 1),
            value=default_end,
            step=1,
        )

    if st.button("开始实体抽取", type="primary"):
        progress = st.progress(0.0)
        status = st.empty()

        def update_progress(done: int, total: int) -> None:
            progress.progress(done / total if total else 1.0)
            status.write(f"已完成 {done}/{total} 行")

        try:
            result_df = extract_text_rows(
                excel_upload,
                str(source_column),
                config,
                original_column_name=str(source_column),
                prompt=prompt_text.strip() or PROMPT,
                example_rows=edited_examples,
                start_row=int(start_row),
                end_row=int(end_row),
                progress_callback=update_progress,
            )
        except (TextExtractionConfigError, ValueError) as exc:
            st.error(str(exc))
            return
        except Exception as exc:
            st.error(f"实体抽取失败：{exc}")
            return

        st.success(f"实体抽取完成：{len(result_df)} 行")
        st.dataframe(result_df, width="stretch", hide_index=True)
        st.download_button(
            "下载抽取结果 Excel",
            data=_excel_download_bytes(result_df),
            file_name="ovcf_text_extractions.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )


def _excel_download_bytes(df: pd.DataFrame) -> bytes:
    output = BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="extractions")
    return output.getvalue()


def _sample_annotation_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "患者编号": "demo001",
                "姓名": "示例患者",
                "检查日期": "2026-05-27",
                "影像表现": (
                    "腰2椎体楔形变，椎体呈T1WI低信号，T2WI压脂高信号，"
                    "腰1-2椎间盘突出，硬膜囊受压，椎管狭窄。"
                ),
                "诊断结果": "腰2椎体新发压缩骨折；腰1-2椎间盘突出。",
            }
        ]
    )


def _render_image_annotation_workbench() -> None:
    queue = _get_annotation_queue().copy()
    cases = get_cases()
    case_map = {case.case_id: case for case in cases}
    if not case_map:
        st.error("未找到可演示病例。")
        return

    st.caption("以下病例按标注队列展示，默认都处于待标注状态。选择一条病例后，可在左侧绘制 ROI，完成后提交并下载标注。")
    summary_cols = st.columns(3)
    summary_cols[0].metric("待标注", int((queue["标注状态"] == "待标注").sum()))
    summary_cols[1].metric("已标注", int((queue["标注状态"] == "已标注").sum()))
    summary_cols[2].metric("总计", len(queue))

    annotation_ids = queue["标注编号"].tolist()
    default_case_id = cases[0].case_id
    default_ann_id = queue.loc[queue["case_id"] == default_case_id, "标注编号"].iloc[0] if default_case_id in set(queue["case_id"]) else annotation_ids[0]
    selected_ann_id = st.selectbox(
        "待标注病例",
        annotation_ids,
        index=annotation_ids.index(default_ann_id),
        format_func=lambda ann_id: f"{ann_id} | {queue.loc[queue['标注编号'] == ann_id, '病例名称'].iloc[0]}",
        key="image_annotation_selected_id",
    )

    selected_idx = queue.index[queue["标注编号"] == selected_ann_id][0]
    selected_case_id = str(queue.at[selected_idx, "case_id"])
    selected_case = case_map[selected_case_id]

    st.markdown("#### 标注编辑器")
    left_col, right_col = st.columns([1.25, 0.75], gap="large")
    with left_col:
        try:
            mri_data, mri_image = _cached_nifti(str(selected_case.mri_path))
        except Exception as exc:
            st.error(f"MRI 加载失败：{exc}")
            return

        state_key = f"annotation_label::{selected_case.case_id}::{mri_image.shape}"
        if state_key not in st.session_state:
            st.session_state[state_key] = empty_label_volume(mri_image)

        label_options = {f"{label} | {name}": label for label, name in MUSCLE_LABELS.items()}
        drawing_mode = st.radio("绘制工具", ["polygon", "rect", "circle"], horizontal=True, key=f"ann_drawing::{selected_case.case_id}")

        max_slice = mri_data.shape[2] - 1 if mri_data.ndim == 3 else 0
        default_slice = max_slice // 2
        slice_idx = st.slider("横断层切片", 0, max_slice, default_slice, key=f"ann_slice::{selected_case.case_id}")

        label_label = st.selectbox("当前 ROI 标签", list(label_options.keys()), key=f"ann_label::{selected_case.case_id}")
        label_value = label_options[label_label]

        display = make_display_slice(mri_data, slice_idx)
        label_volume = st.session_state[state_key]
        canvas_background, _ = _manual_roi_background(mri_data, label_volume, slice_idx)
        try:
            st_canvas = _load_canvas_component()
        except ModuleNotFoundError:
            st.warning("需要安装 `streamlit-drawable-canvas` 后才能在页面上画 ROI。")
            st.code("pip install streamlit-drawable-canvas", language="bash")
            return

        canvas_result = st_canvas(
            fill_color=_canvas_label_color(label_value),
            stroke_width=2,
            stroke_color=_canvas_label_color(label_value, alpha=0.95),
            background_image=canvas_background,
            update_streamlit=True,
            height=canvas_background.height,
            width=canvas_background.width,
            drawing_mode=drawing_mode,
            key=f"ann_canvas_{state_key}_{slice_idx}_{label_value}",
        )

        canvas_objects = (canvas_result.json_data or {}).get("objects", []) if canvas_result else []
        current_slice_mask = rasterize_canvas_objects(canvas_objects, display.display_shape, display.original_shape)

        c_add, c_clear = st.columns(2)
        if c_add.button("加入当前标签", type="primary", key=f"ann_add::{selected_case.case_id}"):
            if not current_slice_mask.any():
                st.warning("当前画布没有可导入的 ROI。")
            else:
                st.session_state[state_key] = merge_slice_label(
                    st.session_state[state_key], current_slice_mask, display.slice_index, label_value,
                )
                st.success(f"已写入：{MUSCLE_LABELS[label_value]}")

        if c_clear.button("清除当前切片该标签", key=f"ann_clear::{selected_case.case_id}"):
            st.session_state[state_key] = clear_slice_label(st.session_state[state_key], slice_idx, label_value)
            st.info(f"已清除当前切片的 {MUSCLE_LABELS[label_value]}")

    with right_col:
        st.subheader("标注操作")
        st.caption(f"当前病例：{selected_case.display_name}")

        if st.button("提交标注", type="primary", key=f"ann_submit::{selected_case.case_id}"):
            queue.at[selected_idx, "标注状态"] = "已标注"
            queue.at[selected_idx, "标注结果"] = "已提交"
            _save_annotation_queue(queue)
            st.success(f"已提交标注：{selected_case.display_name}")

        st.divider()

        export_volume = st.session_state[state_key]
        if current_slice_mask.any():
            export_volume = merge_slice_label(export_volume, current_slice_mask, display.slice_index, label_value)
            st.session_state[state_key] = export_volume

        has_label = bool(np.any(st.session_state[state_key] > 0))
        if has_label:
            export = export_label_volume(mri_image, st.session_state[state_key])
            st.download_button(
                "下载标注",
                data=export.path.read_bytes(),
                file_name=export.filename,
                mime="application/gzip",
                key=f"ann_download::{selected_case.case_id}",
            )
        else:
            st.info("请先在左侧绘制 ROI 后再下载标注。")

    st.divider()
    st.markdown("#### 标注队列")
    queue_view = queue.loc[:, ["标注编号", "病例名称", "分组", "标注状态", "标注结果"]].copy()
    st.dataframe(queue_view, width="stretch", hide_index=True)


def _render_annotation_page() -> None:
    st.title("数据标注")

    cases = get_cases()
    if not cases:
        st.error("未找到可演示病例。")
        return

    tab_roi, tab_text = st.tabs(["影像标注", "文本提取"])
    with tab_roi:
        _render_image_annotation_workbench()
    with tab_text:
        _render_text_extraction_tools()


def _render_review_panel(title: str, summary: str, default_status: str, *, submit_label: str, success_message: str, key_prefix: str, show_header: bool = True) -> None:
    if show_header:
        st.markdown(f"### {title}")
        st.caption(summary)
    status_choices = ["通过", "不通过", "修改后通过"]
    status = st.radio(
        f"{title}审核结论",
        status_choices,
        index=status_choices.index(default_status),
        horizontal=True,
        key=f"review_status::{key_prefix}",
    )
    reason = st.text_area(
        f"{title}审核理由",
        placeholder="请输入审核理由、修改建议或补充说明。",
        key=f"review_reason::{key_prefix}",
        height=110,
    )

    if reason.strip():
        st.success("已填写审核意见")
    if st.button(submit_label, type="primary", key=f"review_submit::{key_prefix}"):
        st.success(success_message)


def _image_review_queue() -> pd.DataFrame:
    cases = get_cases()
    rows: list[dict[str, object]] = []
    for index, case in enumerate(cases, start=1):
        rows.append(
            {
                "审核编号": f"IMG-{index:02d}",
                "case_id": case.case_id,
                "病例名称": case.display_name,
                "分组": "OVCF" if case.target_class == 1 else "健康对照",
                "审核状态": "待审核",
                "审核结论": "待审核",
                "审核理由": "",
                "修订结果": "未导出",
            }
        )
    return pd.DataFrame(rows)


def _get_image_review_queue() -> pd.DataFrame:
    if "image_review_queue" not in st.session_state:
        st.session_state["image_review_queue"] = _image_review_queue()
    return st.session_state["image_review_queue"]


def _save_image_review_queue(queue: pd.DataFrame) -> None:
    st.session_state["image_review_queue"] = queue


def _annotation_queue() -> pd.DataFrame:
    cases = get_cases()
    rows: list[dict[str, object]] = []
    for index, case in enumerate(cases, start=1):
        rows.append(
            {
                "标注编号": f"ANN-{index:02d}",
                "case_id": case.case_id,
                "病例名称": case.display_name,
                "分组": "OVCF" if case.target_class == 1 else "健康对照",
                "标注状态": "待标注",
                "标注结果": "未提交",
            }
        )
    return pd.DataFrame(rows)


def _get_annotation_queue() -> pd.DataFrame:
    if "annotation_queue" not in st.session_state:
        st.session_state["annotation_queue"] = _annotation_queue()
    return st.session_state["annotation_queue"]


def _save_annotation_queue(queue: pd.DataFrame) -> None:
    st.session_state["annotation_queue"] = queue


def _render_image_review_workbench() -> None:
    queue = _get_image_review_queue().copy()
    cases = get_cases()
    case_map = {case.case_id: case for case in cases}
    if not case_map:
        st.error("未找到可演示病例。")
        return

    st.caption("以下病例按审核队列展示，默认都处于待审核状态。选择一条病例后，可在左侧修订 ROI，在右侧提交审核结论。")
    summary_cols = st.columns(4)
    summary_cols[0].metric("待审核", int((queue["审核状态"] == "待审核").sum()))
    summary_cols[1].metric("通过", int((queue["审核状态"] == "通过").sum()))
    summary_cols[2].metric("不通过", int((queue["审核状态"] == "不通过").sum()))
    summary_cols[3].metric("修改后通过", int((queue["审核状态"] == "修改后通过").sum()))

    review_ids = queue["审核编号"].tolist()
    default_case_id = next((case.case_id for case in cases if case.case_id.lower() == "health02"), cases[0].case_id)
    default_review_id = queue.loc[queue["case_id"] == default_case_id, "审核编号"].iloc[0] if default_case_id in set(queue["case_id"]) else review_ids[0]
    selected_review_default = st.session_state.get("image_review_selected_id", default_review_id)
    if selected_review_default not in review_ids:
        selected_review_default = default_review_id
    selected_review_id = st.selectbox(
        "待审核病例",
        review_ids,
        index=review_ids.index(selected_review_default),
        format_func=lambda review_id: f"{review_id} | {queue.loc[queue['审核编号'] == review_id, '病例名称'].iloc[0]}",
        key="image_review_selected_id",
    )

    selected_idx = queue.index[queue["审核编号"] == selected_review_id][0]
    selected_case_id = str(queue.at[selected_idx, "case_id"])
    selected_case = case_map[selected_case_id]

    st.markdown("#### 标注编辑器")
    left_col, right_col = st.columns([1.25, 0.75], gap="large")
    with left_col:
        _render_review_roi(selected_case)

    with right_col:
        st.subheader("审核操作")

        review_choices = ["通过", "不通过", "修改后通过"]
        default_status = queue.at[selected_idx, "审核结论"] if queue.at[selected_idx, "审核结论"] in review_choices else "通过"
        review_decision = st.radio(
            "审核结论",
            review_choices,
            index=review_choices.index(default_status),
            horizontal=True,
            key=f"image_review_decision::{selected_review_id}",
        )
        review_reason = st.text_area(
            "审核理由",
            value=str(queue.at[selected_idx, "审核理由"]),
            placeholder="请输入审核理由、修改建议或补充说明。",
            height=120,
            key=f"image_review_reason::{selected_review_id}",
        )

        if st.button("提交影像审核结果", type="primary", key=f"image_review_submit::{selected_review_id}"):
            queue.at[selected_idx, "审核状态"] = review_decision
            queue.at[selected_idx, "审核结论"] = review_decision
            queue.at[selected_idx, "审核理由"] = review_reason.strip()
            queue.at[selected_idx, "修订结果"] = "已导出修订版" if review_decision == "修改后通过" else "无需导出"
            _save_image_review_queue(queue)
            st.success(f"已提交影像审核结果：{review_decision}")


def _text_review_queue() -> pd.DataFrame:
    queue = build_example_table().copy().reset_index(drop=True)
    queue.insert(0, "审核编号", [f"TEXT-{index + 1:02d}" for index in range(len(queue))])
    queue["原文示例"] = queue["example_text"]
    queue["审核状态"] = "待审核"
    queue["审核结论"] = "待审核"
    queue["审核理由"] = ""
    queue["修订后字段"] = queue["class"]
    queue["修订后文本"] = queue["text"]
    queue["修订后属性"] = queue["attributes"].apply(lambda value: json.dumps(value, ensure_ascii=False))
    return queue


def _get_text_review_queue() -> pd.DataFrame:
    if "text_review_queue" not in st.session_state:
        st.session_state["text_review_queue"] = _text_review_queue()
    return st.session_state["text_review_queue"]


def _save_text_review_queue(queue: pd.DataFrame) -> None:
    st.session_state["text_review_queue"] = queue


def _render_text_review_workbench() -> None:
    queue = _get_text_review_queue().copy()

    st.caption("以下内容来自示例提取结果，当前按“已标注待审核”数据处理。审核员可选择通过、不通过或修改后通过。")
    summary_cols = st.columns(4)
    summary_cols[0].metric("待审核", int((queue["审核状态"] == "待审核").sum()))
    summary_cols[1].metric("通过", int((queue["审核状态"] == "通过").sum()))
    summary_cols[2].metric("不通过", int((queue["审核状态"] == "不通过").sum()))
    summary_cols[3].metric("修改后通过", int((queue["审核状态"] == "修改后通过").sum()))

    review_options = queue["审核编号"].tolist()
    if not review_options:
        st.info("当前没有可审核的文本样本。")
        return

    selected_review_id = st.selectbox("待审核样本", review_options, key="text_review_selected_id")
    selected_idx = queue.index[queue["审核编号"] == selected_review_id][0]
    selected_row = queue.loc[selected_idx]

    left_col, right_col = st.columns([1.15, 0.85], gap="large")
    with left_col:
        st.markdown("#### 待审核内容")
        st.text_area("原文示例", value=str(selected_row["原文示例"]), height=180, disabled=True)
        st.text_input("抽取字段", value=str(selected_row["class"]), disabled=True)
        st.text_area("抽取文本", value=str(selected_row["text"]), height=90, disabled=True)
        st.text_area(
            "属性",
            value=json.dumps(selected_row["attributes"], ensure_ascii=False),
            height=140,
            disabled=True,
        )

    with right_col:
        st.markdown("#### 审核操作")
        review_key = f"text_review::{selected_review_id}"
        review_choices = ["通过", "不通过", "修改后通过"]
        default_status = selected_row["审核结论"] if selected_row["审核结论"] in review_choices else "通过"
        review_decision = st.radio(
            "审核结论",
            review_choices,
            index=review_choices.index(default_status),
            key=f"{review_key}::decision",
        )
        review_reason = st.text_area(
            "审核意见",
            value=str(selected_row["审核理由"]),
            placeholder="可填写不通过原因或修改建议。",
            height=120,
            key=f"{review_key}::reason",
        )

        revised_class = str(selected_row["class"])
        revised_text = str(selected_row["text"])
        revised_attributes = json.dumps(selected_row["attributes"], ensure_ascii=False)
        if review_decision == "修改后通过":
            st.markdown("##### 修改后内容")
            revised_class = st.text_input("修订字段", value=revised_class, key=f"{review_key}::revised_class")
            revised_text = st.text_area("修订文本", value=revised_text, height=90, key=f"{review_key}::revised_text")
            revised_attributes = st.text_area(
                "修订属性(JSON)",
                value=revised_attributes,
                height=140,
                key=f"{review_key}::revised_attributes",
            )

        if st.button("提交文本审核结果", type="primary", key=f"{review_key}::submit"):
            if review_decision == "修改后通过":
                try:
                    parsed_attributes = json.loads(revised_attributes) if revised_attributes.strip() else {}
                except json.JSONDecodeError:
                    st.error("修订属性必须是合法 JSON 对象。")
                    return
                if not isinstance(parsed_attributes, dict):
                    st.error("修订属性必须是 JSON 对象。")
                    return
                queue.at[selected_idx, "class"] = revised_class.strip() or selected_row["class"]
                queue.at[selected_idx, "text"] = revised_text.strip() or selected_row["text"]
                queue.at[selected_idx, "attributes"] = parsed_attributes
                queue.at[selected_idx, "审核状态"] = "修改后通过"
            else:
                queue.at[selected_idx, "审核状态"] = review_decision

            queue.at[selected_idx, "审核结论"] = review_decision
            queue.at[selected_idx, "审核理由"] = review_reason.strip()
            queue.at[selected_idx, "修订后字段"] = queue.at[selected_idx, "class"]
            queue.at[selected_idx, "修订后文本"] = queue.at[selected_idx, "text"]
            queue.at[selected_idx, "修订后属性"] = json.dumps(queue.at[selected_idx, "attributes"], ensure_ascii=False)
            _save_text_review_queue(queue)
            st.success(f"已提交文本审核结果：{review_decision}")

    st.divider()
    st.markdown("#### 审核队列")
    queue_view = queue.loc[:, ["审核编号", "class", "text", "审核状态", "审核理由"]].copy()
    queue_view.insert(3, "属性", queue["attributes"].apply(lambda value: json.dumps(value, ensure_ascii=False)))
    st.dataframe(queue_view, width="stretch", hide_index=True)


def _render_review_page() -> None:
    st.title("数据审核")
    st.caption("演示账号：check_demo")

    image_tab, text_tab = st.tabs(["影像审核", "文本审核"])
    with image_tab:
        _render_image_review_workbench()
    with text_tab:
        _render_text_review_workbench()


def _render_prediction_page() -> None:
    st.title("数据预测")

    cases = get_cases()
    if not cases:
        st.error("未找到可演示病例。")
        return

    predictor = get_predictor()
    feature_service = get_feature_service()

    case_options = {case.display_name: case for case in cases}

    top_left, top_right = st.columns([1.15, 0.85], gap="large")
    with top_right:
        st.subheader("病例摘要")
        selected_case_name = st.selectbox("演示病例", list(case_options.keys()), index=0)
        selected_case = case_options[selected_case_name]
        mask_data, _ = _cached_nifti(str(selected_case.mask_path))
        max_slice = mask_data.shape[2] - 1 if mask_data.ndim == 3 else 0
        default_slice = best_slice_index(mask_data)
        slice_key = f"prediction_slice::{selected_case.case_id}"
        slice_idx = st.slider("切片", 0, max_slice, default_slice if default_slice <= max_slice else 0, key=slice_key)

    provider = ExistingAnnotationSegmentationProvider(cases)
    segmentation = provider.predict(selected_case.mri_path, selected_case.case_id)
    mri_path = selected_case.mri_path
    mask_path = segmentation.mask_path
    case_id = selected_case.case_id

    with st.spinner("正在自动提取影像特征并生成预测结果..."):
        bundle = feature_service.extract(mri_path, mask_path, case_id)
    cached_text = get_cached_text(case_id) if case_id else None

    with top_left:
        st.subheader("肌肉勾画")
        _render_overlay(mri_path, mask_path, slice_idx)
    with top_right:
        label_table = pd.DataFrame(
            sorted(segmentation.label_map.items()),
            columns=["label", "肌肉"],
        )
        st.table(label_table)
        c1, c2 = st.columns(2)
        c1.metric("总体积", f"{bundle.summary['total_volume_cm3']:.2f} cm3")
        c2.metric("影像特征", f"{bundle.summary['feature_count']}")

    tab_measure, tab_radio, tab_predict = st.tabs(["定量指标", "影像组学", "OVCF 概率"])

    with tab_measure:
        st.dataframe(bundle.measurements, width="stretch", hide_index=True)

    with tab_radio:
        if bundle.radiomics.empty:
            st.warning("该病例没有预计算影像组学特征。")
        else:
            st.dataframe(bundle.radiomics, width="stretch", hide_index=True)

    with tab_predict:
        use_cached_text = cached_text is not None and st.checkbox("使用病例缓存文本特征", value=True)
        if use_cached_text and cached_text is not None:
            text_vector = cached_text
            st.dataframe(text_vector, width="stretch")
        else:
            text_vector = _manual_text_form(predictor)

        with st.spinner("正在计算 OVCF 概率..."):
            result = predictor.predict(bundle.model_features, text_vector)
        prob_col, info_col = st.columns([0.8, 1.2], gap="large")
        with prob_col:
            _render_probability(result.probability, result.risk_level)
        with info_col:
            st.write(result.input_summary)
            st.caption(f"模型版本：{result.model_version}")


def main() -> None:
    st.sidebar.title("融合筋骨理论与中医病证体系的骨质疏松早筛及骨折风险预测模型")

    page = st.sidebar.radio("页面", ["数据预测", "数据标注", "数据审核"], index=0)

    if page == "数据预测":
        _render_prediction_page()
    elif page == "数据标注":
        _render_annotation_page()
    else:
        _render_review_page()


if __name__ == "__main__":
    main()
