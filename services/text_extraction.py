from __future__ import annotations

from dataclasses import dataclass
import json
import os
from typing import Callable, BinaryIO

import pandas as pd


PROMPT = """\
提取以下医学实体，并严格按在原文中的出现顺序输出，优先贴合表格字段：
1) 基于影像表现抽取：椎体排列、曲度、椎体整体-骨质、异常椎体位置、椎体形态、椎体T1WI、椎体T2WI、压脂象、腰椎间隙、腰椎间盘位置、腰椎间盘形态、腰椎间盘T1WI、腰椎间盘T2WI、腰椎间盘压脂象、硬膜囊、黄韧带、椎管、椎间孔
2) 基于诊断结果抽取：骨折诊断、腰椎间盘诊断、腰椎滑脱诊断

要求：
- extraction_text 必须是原文中的连续片段，不要意译。
- 不要输出重叠实体。
- 尽量选取能直接映射到结构化字段的原文短语。
- 影像表现字段只从影像表现段抽取，诊断字段只从诊断结果段抽取。
- 每个实体补充有意义的 attributes（如侧别、程度、序列、方向、受累结构、诊断倾向等）。
"""

OUTPUT_FIELDS = [
    "椎体排列",
    "曲度",
    "椎体整体-骨质",
    "异常椎体位置",
    "椎体形态",
    "椎体T1WI",
    "椎体T2WI",
    "压脂象",
    "腰椎间隙",
    "腰椎间盘位置",
    "腰椎间盘形态",
    "腰椎间盘T1WI",
    "腰椎间盘T2WI",
    "腰椎间盘压脂象",
    "硬膜囊",
    "黄韧带",
    "椎管",
    "椎间孔",
    "骨折诊断",
    "腰椎间盘诊断",
    "腰椎滑脱诊断",
]


@dataclass(frozen=True)
class TextExtractionConfig:
    model_id: str = "qwen3.6-flash"
    base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    api_key: str | None = None

    @classmethod
    def from_env(cls) -> "TextExtractionConfig":
        return cls(
            model_id=os.getenv("LANGEXTRACT_MODEL", cls.model_id),
            base_url=os.getenv("LANGEXTRACT_BASE_URL", cls.base_url),
            api_key=os.getenv("DASHSCOPE_API_KEY"),
        )

    def require_api_key(self) -> str:
        if not self.api_key:
            raise TextExtractionConfigError(
                "缺少 DASHSCOPE_API_KEY 环境变量，无法调用 LangExtract 实体抽取。"
            )
        return self.api_key


@dataclass(frozen=True)
class ExtractionRecord:
    extraction_class: str
    extraction_text: str
    attributes: dict


class TextExtractionConfigError(RuntimeError):
    """Raised when the LLM extraction backend is not configured."""


def _load_langextract():
    try:
        import langextract as lx
        from langextract.factory import ModelConfig
    except ImportError as exc:
        raise TextExtractionConfigError(
            "缺少 langextract 依赖，请先安装 requirements.txt 中的 langextract/openai。"
        ) from exc
    return lx, ModelConfig


def _default_example_rows() -> list[dict[str, object]]:
    return [
        {
            "example_text": (
                "所见胸椎椎体排列整齐，曲度存在，椎体信号欠均匀，约胸5椎体略变扁，"
                "并可见横行条片状T1WI稍低、T2WI稍低信号，压脂像呈高信号，部分椎体缘骨质轻度增生；"
                "部分椎间盘于T2WI信号上略减低，部分椎间盘轻度膨出，硬膜囊受压，"
                "黄韧带未见明显肥厚，椎管未见明显变窄，双侧部分椎间孔稍窄，"
                "脊髓形态、信号未见异常；椎旁软组织未见明显异常。"
            ),
            "class": "椎体排列",
            "text": "所见胸椎椎体排列整齐",
            "attributes": {"部位": "胸椎", "排列": "整齐"},
        },
        {
            "example_text": (
                "所见胸椎椎体排列整齐，曲度存在，椎体信号欠均匀，约胸5椎体略变扁，"
                "并可见横行条片状T1WI稍低、T2WI稍低信号，压脂像呈高信号，部分椎体缘骨质轻度增生；"
                "部分椎间盘于T2WI信号上略减低，部分椎间盘轻度膨出，硬膜囊受压，"
                "黄韧带未见明显肥厚，椎管未见明显变窄，双侧部分椎间孔稍窄，"
                "脊髓形态、信号未见异常；椎旁软组织未见明显异常。"
            ),
            "class": "曲度",
            "text": "曲度存在",
            "attributes": {"部位": "胸椎", "状态": "存在"},
        },
        {
            "example_text": (
                "所见胸椎椎体排列整齐，曲度存在，椎体信号欠均匀，约胸5椎体略变扁，"
                "并可见横行条片状T1WI稍低、T2WI稍低信号，压脂像呈高信号，部分椎体缘骨质轻度增生；"
                "部分椎间盘于T2WI信号上略减低，部分椎间盘轻度膨出，硬膜囊受压，"
                "黄韧带未见明显肥厚，椎管未见明显变窄，双侧部分椎间孔稍窄，"
                "脊髓形态、信号未见异常；椎旁软组织未见明显异常。"
            ),
            "class": "椎体整体-骨质",
            "text": "部分椎体缘骨质轻度增生",
            "attributes": {"部位": "椎体缘", "表现": "骨质增生", "程度": "轻度"},
        },
        {
            "example_text": (
                "所见胸椎椎体排列整齐，曲度存在，椎体信号欠均匀，约胸5椎体略变扁，"
                "并可见横行条片状T1WI稍低、T2WI稍低信号，压脂像呈高信号，部分椎体缘骨质轻度增生；"
                "部分椎间盘于T2WI信号上略减低，部分椎间盘轻度膨出，硬膜囊受压，"
                "黄韧带未见明显肥厚，椎管未见明显变窄，双侧部分椎间孔稍窄，"
                "脊髓形态、信号未见异常；椎旁软组织未见明显异常。"
            ),
            "class": "骨折诊断",
            "text": "约胸5椎体新发压缩骨折可能",
            "attributes": {"诊断倾向": "新发压缩骨折可能"},
        },
        {
            "example_text": (
                "腰5椎体向前移位，曲度存在，椎体缘及椎小关节骨质增生。胸12、腰1椎体形态异常，"
                "两个半椎体，呈蝴蝶状改变，椎体局部向后突出。腰2椎体楔形变，椎体呈T1WI低信号，"
                "T2WI压脂高信号，内见线状低信号影，腰5、骶1椎体缘见斑片状T1WI低信号，"
                "T2WI压脂高信号影。腰5-骶1椎间隙变窄，腰椎间盘T2WI信号减低，腰1-2椎间盘突出，"
                "腰2-3、腰3-4、腰4-5、腰5-骶1椎间盘不同程度膨出，硬膜囊受压，黄韧带未见明显肥厚，"
                "椎管狭窄，椎间孔变窄。脊髓、马尾终丝形态信号未见明显异常。"
            ),
            "class": "椎体排列",
            "text": "腰5椎体向前移位",
            "attributes": {"部位": "腰椎", "排列": "欠佳"},
        },
        {
            "example_text": (
                "腰5椎体向前移位，曲度存在，椎体缘及椎小关节骨质增生。胸12、腰1椎体形态异常，"
                "两个半椎体，呈蝴蝶状改变，椎体局部向后突出。腰2椎体楔形变，椎体呈T1WI低信号，"
                "T2WI压脂高信号，内见线状低信号影，腰5、骶1椎体缘见斑片状T1WI低信号，"
                "T2WI压脂高信号影。腰5-骶1椎间隙变窄，腰椎间盘T2WI信号减低，腰1-2椎间盘突出，"
                "腰2-3、腰3-4、腰4-5、腰5-骶1椎间盘不同程度膨出，硬膜囊受压，黄韧带未见明显肥厚，"
                "椎管狭窄，椎间孔变窄。脊髓、马尾终丝形态信号未见明显异常。"
            ),
            "class": "异常椎体位置",
            "text": "腰5椎体向前移位",
            "attributes": {"椎体": "腰5", "方向": "向前"},
        },
        {
            "example_text": (
                "腰5椎体向前移位，曲度存在，椎体缘及椎小关节骨质增生。胸12、腰1椎体形态异常，"
                "两个半椎体，呈蝴蝶状改变，椎体局部向后突出。腰2椎体楔形变，椎体呈T1WI低信号，"
                "T2WI压脂高信号，内见线状低信号影，腰5、骶1椎体缘见斑片状T1WI低信号，"
                "T2WI压脂高信号影。腰5-骶1椎间隙变窄，腰椎间盘T2WI信号减低，腰1-2椎间盘突出，"
                "腰2-3、腰3-4、腰4-5、腰5-骶1椎间盘不同程度膨出，硬膜囊受压，黄韧带未见明显肥厚，"
                "椎管狭窄，椎间孔变窄。脊髓、马尾终丝形态信号未见明显异常。"
            ),
            "class": "椎体形态",
            "text": "胸12、腰1椎体形态异常，两个半椎体，呈蝴蝶状改变",
            "attributes": {"椎体": ["胸12", "腰1"], "形态": "蝴蝶椎"},
        },
        {
            "example_text": (
                "腰5椎体向前移位，曲度存在，椎体缘及椎小关节骨质增生。胸12、腰1椎体形态异常，"
                "两个半椎体，呈蝴蝶状改变，椎体局部向后突出。腰2椎体楔形变，椎体呈T1WI低信号，"
                "T2WI压脂高信号，内见线状低信号影，腰5、骶1椎体缘见斑片状T1WI低信号，"
                "T2WI压脂高信号影。腰5-骶1椎间隙变窄，腰椎间盘T2WI信号减低，腰1-2椎间盘突出，"
                "腰2-3、腰3-4、腰4-5、腰5-骶1椎间盘不同程度膨出，硬膜囊受压，黄韧带未见明显肥厚，"
                "椎管狭窄，椎间孔变窄。脊髓、马尾终丝形态信号未见明显异常。"
            ),
            "class": "椎体T1WI",
            "text": "椎体呈T1WI低信号",
            "attributes": {"椎体": "腰2", "序列": "T1WI", "信号": "低"},
        },
        {
            "example_text": (
                "腰5椎体向前移位，曲度存在，椎体缘及椎小关节骨质增生。胸12、腰1椎体形态异常，"
                "两个半椎体，呈蝴蝶状改变，椎体局部向后突出。腰2椎体楔形变，椎体呈T1WI低信号，"
                "T2WI压脂高信号，内见线状低信号影，腰5、骶1椎体缘见斑片状T1WI低信号，"
                "T2WI压脂高信号影。腰5-骶1椎间隙变窄，腰椎间盘T2WI信号减低，腰1-2椎间盘突出，"
                "腰2-3、腰3-4、腰4-5、腰5-骶1椎间盘不同程度膨出，硬膜囊受压，黄韧带未见明显肥厚，"
                "椎管狭窄，椎间孔变窄。脊髓、马尾终丝形态信号未见明显异常。"
            ),
            "class": "腰椎间隙",
            "text": "腰5-骶1椎间隙变窄",
            "attributes": {"节段": ["腰5-骶1"], "程度": "变窄"},
        },
        {
            "example_text": (
                "腰5椎体向前移位，曲度存在，椎体缘及椎小关节骨质增生。胸12、腰1椎体形态异常，"
                "两个半椎体，呈蝴蝶状改变，椎体局部向后突出。腰2椎体楔形变，椎体呈T1WI低信号，"
                "T2WI压脂高信号，内见线状低信号影，腰5、骶1椎体缘见斑片状T1WI低信号，"
                "T2WI压脂高信号影。腰5-骶1椎间隙变窄，腰椎间盘T2WI信号减低，腰1-2椎间盘突出，"
                "腰2-3、腰3-4、腰4-5、腰5-骶1椎间盘不同程度膨出，硬膜囊受压，黄韧带未见明显肥厚，"
                "椎管狭窄，椎间孔变窄。脊髓、马尾终丝形态信号未见明显异常。"
            ),
            "class": "腰椎间盘形态",
            "text": "腰2-3、腰3-4、腰4-5、腰5-骶1椎间盘不同程度膨出",
            "attributes": {"形态": "膨出", "程度": "不同程度"},
        },
        {
            "example_text": (
                "腰5椎体向前移位，曲度存在，椎体缘及椎小关节骨质增生。胸12、腰1椎体形态异常，"
                "两个半椎体，呈蝴蝶状改变，椎体局部向后突出。腰2椎体楔形变，椎体呈T1WI低信号，"
                "T2WI压脂高信号，内见线状低信号影，腰5、骶1椎体缘见斑片状T1WI低信号，"
                "T2WI压脂高信号影。腰5-骶1椎间隙变窄，腰椎间盘T2WI信号减低，腰1-2椎间盘突出，"
                "腰2-3、腰3-4、腰4-5、腰5-骶1椎间盘不同程度膨出，硬膜囊受压，黄韧带未见明显肥厚，"
                "椎管狭窄，椎间孔变窄。脊髓、马尾终丝形态信号未见明显异常。"
            ),
            "class": "腰椎间盘诊断",
            "text": "腰1-2椎间盘突出，腰2-3、腰3-4、腰4-5、腰5-骶1椎间盘不同程度膨出",
            "attributes": {"诊断": "腰椎间盘退变", "椎间盘": "多节段膨出/突出"},
        },
        {
            "example_text": (
                "腰5椎体向前移位，曲度存在，椎体缘及椎小关节骨质增生。胸12、腰1椎体形态异常，"
                "两个半椎体，呈蝴蝶状改变，椎体局部向后突出。腰2椎体楔形变，椎体呈T1WI低信号，"
                "T2WI压脂高信号，内见线状低信号影，腰5、骶1椎体缘见斑片状T1WI低信号，"
                "T2WI压脂高信号影。腰5-骶1椎间隙变窄，腰椎间盘T2WI信号减低，腰1-2椎间盘突出，"
                "腰2-3、腰3-4、腰4-5、腰5-骶1椎间盘不同程度膨出，硬膜囊受压，黄韧带未见明显肥厚，"
                "椎管狭窄，椎间孔变窄。脊髓、马尾终丝形态信号未见明显异常。"
            ),
            "class": "腰椎滑脱诊断",
            "text": "腰5椎体向前移位",
            "attributes": {"诊断": "腰5前滑脱", "程度": "II°"},
        },
    ]


def build_example_table() -> pd.DataFrame:
    return pd.DataFrame(_default_example_rows())


def _normalize_example_rows(example_rows: pd.DataFrame | list[dict[str, object]] | None) -> list[dict[str, object]]:
    if example_rows is None:
        rows = _default_example_rows()
    elif isinstance(example_rows, pd.DataFrame):
        rows = example_rows.to_dict(orient="records")
    else:
        rows = list(example_rows)

    normalized_rows: list[dict[str, object]] = []
    for row in rows:
        example_text = _as_text(row.get("example_text") or row.get("example") or row.get("原文示范"))
        extraction_class = _as_text(row.get("class") or row.get("extraction_class"))
        extraction_text = _as_text(row.get("text") or row.get("extraction_text"))
        attributes = row.get("attributes", {})
        if isinstance(attributes, str):
            attributes_text = attributes.strip()
            if not attributes_text:
                attributes = {}
            else:
                try:
                    attributes = json.loads(attributes_text)
                except json.JSONDecodeError as exc:
                    raise TextExtractionConfigError(
                        f"示范数据 attributes 不是合法 JSON：{attributes_text}"
                    ) from exc
        if not isinstance(attributes, dict):
            raise TextExtractionConfigError("示范数据 attributes 必须是 JSON 对象或字典。")

        if not (example_text and extraction_class and extraction_text):
            continue

        normalized_rows.append(
            {
                "example_text": example_text,
                "class": extraction_class,
                "text": extraction_text,
                "attributes": attributes,
            }
        )

    if not normalized_rows:
        raise TextExtractionConfigError("示范数据不能为空，请至少填写一条有效样本。")

    return normalized_rows


def _build_examples(example_rows: pd.DataFrame | list[dict[str, object]] | None = None):
    lx, _ = _load_langextract()
    normalized_rows = _normalize_example_rows(example_rows)
    grouped: dict[str, list[dict[str, object]]] = {}
    for row in normalized_rows:
        grouped.setdefault(str(row["example_text"]), []).append(row)

    examples = []
    for example_text, rows in grouped.items():
        extractions = [
            lx.data.Extraction(
                extraction_class=row["class"],
                extraction_text=row["text"],
                attributes=row["attributes"],
            )
            for row in rows
        ]
        examples.append(lx.data.ExampleData(text=example_text, extractions=extractions))
    return examples


def _as_text(value) -> str:
    if pd.isna(value):
        return ""
    return str(value).strip()


def build_example_rows() -> pd.DataFrame:
    return build_example_table()


def _merge_extractions(extractions: list[ExtractionRecord]) -> dict[str, str]:
    merged: dict[str, list[str]] = {field: [] for field in OUTPUT_FIELDS}
    for extraction in extractions:
        values = merged.get(extraction.extraction_class)
        if values is not None and extraction.extraction_text and extraction.extraction_text not in values:
            values.append(extraction.extraction_text)
    return {field: "；".join(values) for field, values in merged.items()}


def _seek_start(excel_file: str | os.PathLike | BinaryIO) -> None:
    seek = getattr(excel_file, "seek", None)
    if callable(seek):
        seek(0)


def read_excel_preview(excel_file: str | os.PathLike | BinaryIO, nrows: int = 5) -> pd.DataFrame:
    _seek_start(excel_file)
    return pd.read_excel(excel_file, nrows=nrows)


def extract_text_document(
    document_text: str,
    config: TextExtractionConfig,
    prompt: str = PROMPT,
    example_rows: pd.DataFrame | list[dict[str, object]] | None = None,
) -> list[ExtractionRecord]:
    api_key = config.require_api_key()
    lx, ModelConfig = _load_langextract()

    result_docs = lx.extract(
        text_or_documents=_as_text(document_text),
        prompt_description=prompt,
        examples=_build_examples(example_rows),
        config=ModelConfig(
            model_id=config.model_id,
            provider="openai",
            provider_kwargs={
                "api_key": api_key,
                "base_url": config.base_url,
            },
        ),
    )
    doc = result_docs[0] if isinstance(result_docs, list) else result_docs
    records: list[ExtractionRecord] = []
    for extraction in doc.extractions or []:
        if getattr(extraction, "char_interval", None) is None:
            continue
        field = _as_text(getattr(extraction, "extraction_class", ""))
        text = _as_text(getattr(extraction, "extraction_text", ""))
        if field not in OUTPUT_FIELDS or not text:
            continue
        records.append(
            ExtractionRecord(
                extraction_class=field,
                extraction_text=text,
                attributes=getattr(extraction, "attributes", {}) or {},
            )
        )
    return records


def extract_report_text(
    image_text: str,
    diagnosis_text: str,
    config: TextExtractionConfig,
) -> list[ExtractionRecord]:
    input_text = f"影像表现：{_as_text(image_text)}\n诊断结果：{_as_text(diagnosis_text)}"
    return extract_text_document(input_text, config, prompt=PROMPT)


def extract_excel_rows(
    excel_file: str | os.PathLike | BinaryIO,
    start_row: int,
    end_row: int,
    config: TextExtractionConfig,
    sheet_name: int | str = 0,
    progress_callback: Callable[[int, int], None] | None = None,
) -> pd.DataFrame:
    if start_row < 1:
        raise ValueError("start_row 必须大于等于 1。")
    if end_row < start_row:
        raise ValueError("end_row 必须大于等于 start_row。")

    _seek_start(excel_file)
    df = pd.read_excel(excel_file, sheet_name=sheet_name)
    if df.shape[1] < 5:
        raise ValueError("Excel 至少需要 5 列：前 3 列基础信息，第 4 列影像表现，第 5 列诊断结果。")

    base_columns = df.columns[:3].tolist()
    selected = df.iloc[start_row - 1:end_row].copy()
    records: list[dict] = []
    total = len(selected)

    for offset, (_, row) in enumerate(selected.iterrows(), start=1):
        image_text = _as_text(row.iloc[3])
        diagnosis_text = _as_text(row.iloc[4])
        extractions = extract_report_text(image_text, diagnosis_text, config)

        record = {base_columns[i]: row.iloc[i] for i in range(3)}
        record.update(_merge_extractions(extractions))
        records.append(record)

        if progress_callback:
            progress_callback(offset, total)

    return pd.DataFrame(records, columns=base_columns + OUTPUT_FIELDS)


def extract_text_rows(
    excel_file: str | os.PathLike | BinaryIO,
    text_column: str,
    config: TextExtractionConfig,
    original_column_name: str = "原文",
    prompt: str = PROMPT,
    example_rows: pd.DataFrame | list[dict[str, object]] | None = None,
    start_row: int = 1,
    end_row: int | None = None,
    sheet_name: int | str = 0,
    progress_callback: Callable[[int, int], None] | None = None,
) -> pd.DataFrame:
    if start_row < 1:
        raise ValueError("start_row 必须大于等于 1。")

    _seek_start(excel_file)
    df = pd.read_excel(excel_file, sheet_name=sheet_name)
    if text_column not in df.columns:
        raise ValueError(f"Excel 中未找到文本列：{text_column}")

    end_row = len(df) if end_row is None else end_row
    if end_row < start_row:
        raise ValueError("end_row 必须大于等于 start_row。")

    selected = df.iloc[start_row - 1:end_row].copy()
    records: list[dict] = []
    total = len(selected)

    for offset, (_, row) in enumerate(selected.iterrows(), start=1):
        original_text = _as_text(row[text_column])
        extractions = extract_text_document(
            original_text,
            config=config,
            prompt=prompt,
            example_rows=example_rows,
        )

        record = {original_column_name: original_text}
        record.update(_merge_extractions(extractions))
        records.append(record)

        if progress_callback:
            progress_callback(offset, total)

    return pd.DataFrame(records, columns=[original_column_name] + OUTPUT_FIELDS)
