# 架构与技术设计（Architecture）

本文档面向后续接手开发或二次扩展的工程师，说明 `comictrans` 的数据流、模块边界、核心算法、磁盘协议以及扩展点。

---

## 1. 整体流水线

```mermaid
flowchart LR
    IN["输入<br/>CBZ / CBR / ZIP / RAR / PDF / 长图 / 文件夹"] --> EX["1. extract<br/>io/loaders.py"]
    EX --> SRC["work/&lt;book&gt;/src/<br/>book.json"]
    SRC --> DET["2. detect<br/>ocr_rapid / grouping / classify / filter / style"]
    DET --> JSON["work/&lt;book&gt;/pages/0001.json"]
    JSON --> TR["3. translate<br/>openai_compat / google_free + cache.sqlite"]
    TR --> JSON
    JSON --> INP["4. inpaint<br/>mask + fill / LaMa / OpenCV Telea"]
    SRC --> INP
    INP --> CLN["work/&lt;book&gt;/clean/0001.png"]
    CLN --> REN["5. render<br/>flood-fill 气泡安全区 + 均衡换行 + Pillow"]
    JSON --> REN
    REN --> OUT["6. pack<br/>io/writers.py → output/&lt;book&gt;_zh.*"]
```

**核心设计原则：**
1. **分阶段落盘、天然断点续跑**：每个阶段只消费上一阶段的磁盘产物，目标文件已存在即跳过（Colab 断线后重跑自动续传；修改 JSON 后可跳过 OCR/翻译秒级重渲染）。
2. **核心逻辑无重依赖**：`models.py`、`detect/grouping.py`、`detect/filter.py`、`detect/tiling.py`、`render/layout.py`、`translate/base.py` 均为纯 Python（或仅可选依赖 `numpy`），无需 GPU/ML 库即可完成单元测试。
3. **组件懒加载**：`Pipeline` 中 `detector` / `translator` / `inpainter` / `renderer` 均为惰性属性，例如执行 `comictrans render` 时完全不会导入 OCR 或 OpenAI SDK。

---

## 2. 目录与模块职责

```text
comictrans/
├── __init__.py
├── cli.py                 # Typer CLI 入口：run / render / retranslate / fonts / init
├── config.py              # Pydantic 配置模型与相对路径解析（glossary、font_dir）
├── models.py              # TextLine / Style / TextBlock / PageData 及 JSON 原子写入
├── fonts.py               # 默认开源字体下载（思源黑体含备源、站酷快乐体）
├── pipeline.py            # 六阶段流水线编排与断点续跑调度
├── io/
│   ├── imageio.py         # 支持中文/非 ASCII 路径的 OpenCV 图像读写
│   ├── loaders.py         # 书目发现（含单张长图/子文件夹判定）与 CBZ/CBR/PDF/图片解包
│   └── writers.py         # 按原格式打包（.cbr/.rar 输出为通用 .cbz；超限 WebP 自动转 PNG）
├── detect/
│   ├── ocr_rapid.py       # 默认 OCR：RapidOCR（PyTorch GPU 优先 → ONNX 回退，PP-OCRv5/v4）
│   ├── ocr_paddle.py      # 可选 OCR：PaddleOCR 3.x/2.x 封装
│   ├── tiling.py          # Webtoon 超长条图重叠切片与去重
│   ├── grouping.py        # 行聚类成块（含图像黑边/连体窄颈检测）+ 英文连字符断行修复
│   ├── classify.py        # 块类型判定：bubble / caption / sfx / art
│   └── filter.py          # 非气泡孤立单字符、水珠、碎片等 OCR 误检过滤
├── translate/
│   ├── base.py            # Translator 抽象基类、Glossary 全词匹配、SQLite 持久化缓存
│   ├── openai_compat.py   # OpenAI 兼容接口（默认 DeepSeek）：整页 JSON 批翻 + 前 N 页上下文
│   └── google_free.py     # 免费 Google 翻译：全大写转句首大写 + 术语占位符保护
├── inpaint/
│   ├── mask.py            # 自适应阈值提取精细文字笔画掩膜 + 椭圆膨胀
│   └── inpainter.py       # 纯色中位填充 / 局部裁剪 Big-LaMa（TorchScript）/ OpenCV Telea 兜底
└── render/
    ├── style.py           # 原文字号、双簇 KMeans 文字色、外圈描边估计
    ├── layout.py          # 严格避头尾（挤出换行）+ 二分均衡换行 + 矩形字号适配
    └── renderer.py        # 气泡漫水填充安全掩膜、逐行椭圆适配、缺字回退、倾斜拟声词旋转

notebooks/
└── comictrans_colab.ipynb # Google Colab 一键运行笔记本（T4 GPU + Drive 持久化）

tests/                     # 单元与合成图像测试（pytest）
```

---

## 3. 中间产物与数据协议（`work/` 目录）

每次运行在 `work/` 下生成以下结构：

```text
work/
├── cache.sqlite               # 全局翻译缓存（按引擎/模型/Prompt版本/源文本/命中术语哈希）
└── <书名>/
    ├── book.json              # BookMeta：书名、输入类型、原路径、页序与原文件名/PDF 尺寸
    ├── src/                   # 解包后的原图：0001.jpg, 0002.jpg ...
    ├── pages/                 # 每页识别/翻译/样式 JSON：0001.json, 0002.json ...
    ├── clean/                 # 擦除原文后的底图：0001.png, 0002.png ...
    └── rendered/              # 嵌字后的成品页（每次 render 重新生成后打包到 output/）
```

### `pages/0001.json` 字段说明

| 字段 | 类型 | 说明 |
|---|---|---|
| `image` | `str` | 对应 `src/` 下的文件名 |
| `size` | `[int, int]` | 原图 `[width, height]` |
| `blocks[].id` | `int` | 页内唯一编号 |
| `blocks[].bbox` | `[x0, y0, x1, y1]` | 文本块外接框（像素坐标） |
| `blocks[].lines` | `list[TextLine]` | 原始 OCR 行（含 `bbox`、`text`、`conf`、`polygon`） |
| `blocks[].src` | `str` | 拼接并修复连字符后的英文原文 |
| `blocks[].zh` | `str` | 中文译文；为空且 `skip=true` 表示被判定为误检跳过 |
| `blocks[].type` | `str` | `bubble` / `caption` / `sfx` / `art` |
| `blocks[].style` | `Style` | `{color, stroke_color, stroke_width, font_size}` |
| `blocks[].skip` | `bool` | `true` 时不擦除、不翻译、不嵌字（保留原画） |
| `blocks[].render_box` | `[x0, y0, x1, y1] \| null` | 人工覆写排版区域；非空时跳过自动气泡漫水填充 |

---

## 4. 关键技术决策与算法细节

### 4.1 为什么默认用 RapidOCR 而不是 PaddleOCR？
- Colab 预装了 PyTorch + CUDA。安装 `paddlepaddle-gpu`（1GB+）不仅下载极慢，还会覆盖降级 `nvidia-nccl-cu12`，导致预装 PyTorch 报 `undefined symbol: ncclCommResume`。
- `RapidDetector`（[ocr_rapid.py](../comictrans/detect/ocr_rapid.py)）直接跑相同的 **PP-OCRv5 / v4** 模型，优先走 PyTorch GPU，不可用时无缝回退 CPU `onnxruntime`，安装体积 < 40MB 且绝不触碰 Colab 的 PyTorch/NCCL。
- `pyproject.toml` 的 `[ml]` 刻意**不包含 `torch`**（单独放在 `[torch]`），避免 `uv`/`pip` 在 Colab 覆盖系统预装的 CUDA 版 PyTorch。

### 4.2 图像边界感知的行分组（[grouping.py](../comictrans/detect/grouping.py)）
- 纯几何距离合并会把竖向或横向紧挨的连体气泡（8 字形气泡）误合并成同一块，导致中心点落在两泡交界黑边上。
- 当传入 `gray` 图像时，`_separated_by_border()` 会检查两行背景亮度差以及重叠走廊内的暗像素占比：只要间隙存在气泡黑边或连体窄颈，立即阻断合并。

### 4.3 真实气泡安全区与椭圆逐行排版（[renderer.py](../comictrans/render/renderer.py)、[layout.py](../comictrans/render/layout.py)）
- 在擦除干净的 `clean` 图上，对 `bubble` 块执行有界连通域提取（带无边框防泄漏保护），再做椭圆内腐蚀：同时留出与黑边的安全距离并**自动剪断气泡尾巴和连体细颈**。
- `fit_text_in_bubble()` 按每行所在纵向区间对应的真实气泡左右宽度检查是否容纳，并结合 4 组宽度比例与**均衡换行（`wrap_balanced`）**、**标点挤出换行（严格避头尾）**，消除贴边压线和单字孤行。
- 同页对白气泡参考全页中位字号上限，避免个别框偏小导致“蚂蚁字”。

### 4.4 缺字自动回退与擦除兜底
- 站酷快乐体（`ZCOOLKuaiLe-Regular.ttf`）字库有限。`Renderer._has_glyph()` 对比待绘字符与 `\uffff`（`.notdef`）的位图签名，拟声词只要含任意缺字即自动整块回退思源黑体（`SourceHanSansSC-Bold.otf`），杜绝豆腐块 `☒`。
- 擦除阶段对低方差纯色背景直接中位色填充；复杂背景局部裁剪后调用 Big-LaMa TorchScript 模型（`big-lama.pt`，缓存于 `COMICTRANS_CACHE_DIR`）；若 PyTorch 不可用则自动降级为 OpenCV Telea 修复，保证流程不中断。

### 4.5 翻译缓存与 Prompt 版本控制
- `cache.sqlite` 的键由 `[backend, base_url, model, PROMPT_VERSION] + items + 命中的 glossary` 组成。
- 修改 `SYSTEM_PROMPT` 时同步递增 `openai_compat.PROMPT_VERSION` 即可让旧缓存自动失效；未改动的内容仍命中缓存。
- 若大模型对某条返回空串 `""`（判定为 OCR 噪点/水印），`pipeline._translate()` 会自动将该块标记 `skip = True`，避免误擦原画且断点续跑不会重复请求。

---

## 5. 如何二次扩展

| 扩展目标 | 建议改动位置 |
|---|---|
| 替换/新增文字检测器（如 `comic-text-detector` 或多模态 VLM） | 新增 `comictrans/detect/ocr_*.py`，实现 `detect(img, webtoon) -> list[TextLine]`，在 `config.OcrCfg.backend` 和 `pipeline.Pipeline.detector` 注册 |
| 新增翻译后端（如 DeepL / Gemini 原生 SDK） | 继承 `translate.base.Translator` 实现 `_translate()` 与 `cache_identity()`，在 `create_translator()` 注册 |
| 扩展支持日语/韩语漫画 | 1) 替换/配置竖排检测与日/韩 OCR（如 `manga-ocr`）；2) `grouping.py` 增加竖排按列分组；3) `renderer.py` 增加竖排排版支持 |
| 增加本地 Web 校对界面 | 复用 `Pipeline` 与 `work/<book>/pages/*.json` 接口即可（FastAPI + 前端展示 `src/` 与 `rendered/` 对比，编辑 JSON 后调用 `Pipeline.render_book()`） |
