# OVCF Web Demo

本目录提供本地 Streamlit 演示应用，启动后通过左侧栏选择“数据预测”“数据标注”和“数据审核”三个页面。第一版使用已有人工标注模拟“AI 自动勾画”，后续可在 `services/segmentation.py` 中替换为真实分割模型。

运行：

```bash
streamlit run demo_app/streamlit_app.py
```

核心流程：

- `case_index.py` 扫描已有 MRI 与标注病例。
- `segmentation.py` 返回演示用肌肉 mask。
- `features.py` 输出面积、体积、影像组学和模型输入特征。
- `predictor.py` 加载 `models/ovcf_demo_model.joblib` 并输出 OVCF 概率。
- `text_extraction.py` 调用 LangExtract 从报告 Excel 中抽取影像表现与诊断实体。
- `manual_roi.py` 支持在单张横断面上手动勾画 1-4 号腰部肌肉 ROI，并导出与示例一致的 `Segmentation-*-label.nii.gz` 标签体。
- `scripts/export_demo_model.py` 可重新训练并导出 demo 预测模型。

文本实体抽取需要配置 DashScope 兼容 OpenAI 接口：

```bash
export DASHSCOPE_API_KEY="your-api-key"
export LANGEXTRACT_MODEL="qwen3.6-flash"
export LANGEXTRACT_BASE_URL="https://dashscope.aliyuncs.com/compatible-mode/v1"
```

也可以在“数据标注”页面手动填写 Base URL、Model 和 API Key；该页面内包含“影像标注”和“文本提取”两个子页签。

文本提取页现在支持直接编辑三类输入：

1. 抽取提示词 `prompt`，默认参考 `langextract.ipynb` 中的示范代码。
2. 示范数据表，字段为 `example_text`、`class`、`text`、`attributes`，其中 `attributes` 以 JSON 对象填写。
3. 待提取 Excel，选择原文所在列后开始抽取。

导出的结果 Excel 首列为 `原文`，后续列为抽取字段：

- `椎体排列`
- `曲度`
- `椎体整体-骨质`
- `异常椎体位置`
- `椎体形态`
- `椎体T1WI`
- `椎体T2WI`
- `压脂象`
- `腰椎间隙`
- `腰椎间盘位置`
- `腰椎间盘形态`
- `腰椎间盘T1WI`
- `腰椎间盘T2WI`
- `腰椎间盘压脂象`
- `硬膜囊`
- `黄韧带`
- `椎管`
- `椎间孔`
- `骨折诊断`
- `腰椎间盘诊断`
- `腰椎滑脱诊断`

页面结构：

1. “数据预测”页：导入 MRI 与标签后自动完成分割、特征提取和概率计算，也可切换到示例病例。
2. “数据标注”页：使用子页签分别完成影像 ROI 标注和文本提取。
3. “数据审核”页：演示审核员 `check_demo` 对影像和文本分别进行通过、不通过、再次修改后通过的界面操作。

说明：

- 该审核页目前只做前端演示，不接入真实审核流转或数据库保存。
- 影像审核与文本审核都支持填写理由，方便后续接入真实业务逻辑时复用界面。

手动 ROI 标注：

1. 打开“数据标注”页面中的“影像标注”子页签。
2. 可直接使用当前演示病例 MRI，也可上传新的 NIfTI MRI。
3. 选择切片和肌肉标签后，用 polygon/rect/circle 工具圈定 ROI，点击“加入当前标签”。
4. 完成后点击“生成 NIfTI 标签文件”，下载的标签值为 1=腰大肌、2=腰方肌、3=竖脊肌、4=多裂肌。
