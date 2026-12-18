# 开发、测试与交接指南（Development & Handoff）

本文档记录当前项目状态、本地开发环境搭建、测试方法、已实测案例以及待办路线图，方便新接手成员（或压缩上下文后的新会话）无缝继续迭代。

---

## 1. 当前项目状态（截至 2026-12-18）

- **GitHub 仓库**：`https://github.com/baitongning/comics-translator`（默认分支 `main`）
- **当前运行方式**：Google Colab（T4 GPU）+ Google Drive 持久化目录：
  `/content/drive/MyDrive/Colab/comictrans_colab/comictrans/{input,output,work,fonts,cache}`
- **默认技术栈**：
  - OCR：`RapidOCR`（PP-OCRv5/v4，PyTorch GPU 优先 → ONNX 回退）
  - 翻译：DeepSeek（`https://api.deepseek.com` / `deepseek-chat`，OpenAI 兼容 SDK）；备选免费 Google 翻译
  - 擦除：纯色中位填充 + Big-LaMa（TorchScript）+ OpenCV Telea 兜底
  - 嵌字：Pillow + 思源黑体（对白）+ 站酷快乐体（拟声词，缺字自动回退思源黑体）

### 已完成的实测与迭代记录

1. **端到端首轮实测**：在 Colab 上使用漫威美漫 `Superior Iron Man 006 (2015) (Digital) (Zone-Empire).cbr`（24 页 `.cbr`）跑通全流程：
   - 解压 `.cbr` → 24 页 OCR → 24 页 DeepSeek 翻译（约 30 秒）→ 擦除 → 中文嵌字 → 输出 `_zh.cbz`。
2. **首轮逐页质检发现并已修复的问题（提交 `f288a0f`）**：
   - 修复连体/紧邻气泡误合并导致文字画在黑背景上的问题（图像黑边与窄颈检测）。
   - 修复椭圆气泡压黑边、末尾单字孤行和个别“蚂蚁字”（漫水填充安全掩膜 + 逐行宽度适配 + 均衡换行 + 标点挤出换行 + 全页中位字号参考）。
   - 修复站酷快乐体缺字导致豆腐块 `☒`（缺字自动回退思源黑体）。
   - 修复背景噪点/水珠误检凭空印出 `C` / `A` / `哦` / `小时`（新增 `detect/filter.py` + 强化 Prompt）。
   - 修复 Colab 装依赖慢（5+ 分钟 → ~15 秒）以及 `paddlepaddle-gpu` / `torch` 覆写导致 `ncclCommResume` 崩溃的问题。
3. **待实测验证事项**：
   - 提交 `f288a0f` 后的 5 项质量改进已通过全部本地单元测试，**尚未在干净的 Colab T4 运行时用 `--force` 重跑实测一次**（同时将首次在正常 PyTorch CUDA 下启用 GPU LaMa 修复复杂背景）。建议接手后优先跑一次对比效果。

---

## 2. 本地开发环境搭建（如需在本地运行）

若后续要在本地机器（如配备 NVIDIA GPU 的 Windows / Linux）运行，推荐使用 `uv` 创建 Python 3.12 虚拟环境：

```bash
# 1. 创建独立虚拟环境
uv venv --python 3.12
# Windows PowerShell 激活：.venv\Scripts\Activate.ps1
# Linux/macOS 激活：source .venv/bin/activate

# 2. 先按本机 CUDA 版本安装 PyTorch（若仅用 CPU 可省略 --index-url）
uv pip install torch --index-url https://download.pytorch.org/whl/cu124

# 3. 安装 comictrans 核心与 ML / 测试依赖
uv pip install -e ".[ml,dev]"

# 4. 下载默认字体并初始化配置
comictrans init .
comictrans fonts -c config.yaml
```

> **Windows 处理 `.cbr` 提示**：需要系统安装 WinRAR（提供 `UnRAR.exe`）或 7-Zip 并将其目录加入 `PATH`，或给 `rarfile.UNRAR_TOOL` 指定路径。

---

## 3. 测试与质量校验

### 完整单元测试（需已安装依赖，如 Colab 或本地 venv）
```bash
pytest -q tests/
```

当前测试集覆盖（共 27 个用例）：
- [tests/test_grouping.py](../tests/test_grouping.py)：多行气泡合并、跨黑边/连体窄颈拆分、高度比分离拟声词、连字符修复、Webtoon 分块去重、RapidOCR 返回格式解析、噪点过滤。
- [tests/test_layout.py](../tests/test_layout.py)：中英混排分词、严格避头尾不超宽、均衡换行消除孤字、二分字号搜索与溢出检测。
- [tests/test_cache.py](../tests/test_cache.py)：术语表全词忽略大小写匹配、SQLite 缓存命中与部分失败不缓存、多种 LLM JSON 返回格式解析、示例配置校验。
- [tests/test_io.py](../tests/test_io.py)：自然排序、CBZ / 伪装 CBR / RAR 往返解包与打包、混合目录书目发现、`PageData`/`BookMeta` 序列化、合成气泡擦除+风格估计+漫水填充安全区端到端验证。

### 纯逻辑零依赖自检（不装 OpenCV/PIL/OCR 也可执行）
仅需标准库 + `numpy`/`pyyaml`/`pydantic`，即可直接编译全部 `.py`、校验 `pyproject.toml` 与 Colab 笔记本 JSON，并运行除合成图像外的 26 项单元测试。

---

## 4. 已知局限与后续路线图（Backlog）

按优先级排列，供后续迭代参考：

### P0 — 立即验证
- [ ] 在干净 Colab T4 运行时使用 `--force` 重跑《Superior Iron Man #006》，核对提交 `f288a0f` 的 5 项修复效果及 GPU LaMa 复杂背景擦除质量。

### P1 — 体验与质量进阶
- [ ] **半截艺术字检测与保护**：大型艺术字拟声词（如 `SHHHANK`、`BE SUPERIOR`）若只被 OCR 识出半截，擦除半边嵌中文会显突兀；可在 `inpaint` 前检测 `art`/`sfx` 水平紧邻是否存在同色系大笔画，疑似半截时自动跳过保留原艺术字。
- [ ] **封面/版权页智能跳过选项**：增加配置 `detect.skip_cover_logo` 或让用户可跳过首尾页封面/扫图组水印页。
- [ ] **本地 Web 校对界面**：基于 FastAPI + 轻量前端，浏览原/译对比、点选气泡直接编辑 `zh`/`skip`/`render_box` 并实时调用 `render_book()` 预览。
- [ ] **按阅读顺序批处理**：支持传入阅读清单 YAML/CSV，批量翻译并按阅读顺序自动加前缀编号输出。

### P2 — 多语言与部署扩展
- [ ] **日漫（竖排）与韩漫支持**：增加日/韩 OCR 模型支持与竖排中文嵌字。
- [ ] **本地自动化调用 Colab GPU**：通过 WSL + 官方 `google-colab-cli`（`colab new/upload/exec/download/stop`）实现一条本地命令把文件送 Colab T4 翻译并拉回本地。
- [ ] **可选专业气泡检测模型**：接入 `comic-text-detector` 作为 `ocr.backend` 备选，进一步提升复杂艺术字与异形气泡的检出率。
