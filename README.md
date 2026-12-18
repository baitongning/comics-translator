# comictrans

把英文漫画（CBZ / CBR / ZIP / RAR、PDF、Webtoon 超长条图或图片文件夹）自动翻译并嵌字为简体中文的 Python CLI 工具。

## 功能概览

- **多格式输入 / 输出**：支持 `.cbz` / `.cbr` / `.zip` / `.rar`、`.pdf`、Webtoon 超长条图（自动分块 OCR + 去重）以及章节图片文件夹（`.cbr`/`.rar` 输出为通用 `.cbz`）。
- **检测与分组**：默认使用 RapidOCR（运行 PP-OCRv5 / v4 模型，复用 PyTorch GPU 或 ONNX，无需安装庞大的 PaddlePaddle，也避免 CUDA/NCCL 冲突），自动将同一气泡/旁白框内的多行合并为完整语义块，修复连字符断行。
- **翻译后端**：
  - **OpenAI 兼容接口（默认 DeepSeek）**：整页批量翻译，附带前 N 页上下文与术语表，保证口语化和跨页一致。
  - **免费 Google 翻译**：无需 API Key，支持术语表占位保护，作为免费备选。
- **背景擦除**：气泡等纯色背景走快速中位色填充；画面上的拟声词/招牌等复杂背景局部裁剪后交由 **LaMa** AI 修复（PyTorch 不可用时自动降级 OpenCV 修复）。
- **中文嵌字**：默认思源黑体（对白）+ 站酷快乐体（拟声词，缺字自动回退思源黑体），支持模仿原文颜色/描边/字号、真实气泡椭圆安全区、均衡换行 + 严格避头尾、倾斜拟声词旋转。
- **噪点过滤与边界感知分组**：合并文字行前自动检测气泡黑边与连体窄颈，并过滤背景孤立单字符/水珠等 OCR 误检。
- **可恢复与可校对**：SQLite 翻译缓存 + 分阶段磁盘产物（`work/<书名>/`），中断自动续跑；可手动编辑中间 JSON 的译文/样式后执行 `comictrans render` 秒级重出图。

## 文档导航

| 文档 | 内容 |
|---|---|
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | 流水线架构图、模块目录职责、中间 JSON 协议、关键算法与二次开发扩展点 |
| [`docs/CONFIGURATION.md`](docs/CONFIGURATION.md) | `config.yaml` 全参数说明、环境变量、术语表与人工校对流程、排错清单 |
| [`docs/DEVELOPMENT.md`](docs/DEVELOPMENT.md) | 当前项目状态与实测记录、本地环境搭建、测试方法、已知局限与后续路线图 |

---

## 快速上手（Google Colab，推荐）

无需在本地安装依赖，直接使用 Colab 免费 T4 GPU 运行：

1. 在 Google Colab 中打开本仓库的 [`notebooks/comictrans_colab.ipynb`](notebooks/comictrans_colab.ipynb)（或在 Colab 选择 **GitHub** 标签页输入 `baitongning/comics-translator`）。
2. 菜单栏 **代码执行程序 → 更改运行时类型 → T4 GPU**。
3. 在 Colab 左侧 **Secrets（钥匙图标）** 中添加：
   - `LLM_API_KEY`：你的 DeepSeek（或其它 OpenAI 兼容接口）API Key。
   - `GITHUB_TOKEN`（仅当仓库为**私有**时需要）：具有 `repo` 读取权限的 GitHub Token。
4. 按顺序运行第 1–4 格，会自动在 Google Drive 创建以下目录：
   ```
   Google Drive/Colab/comictrans_colab/comictrans/
   ├── input/          # 把待翻译的 cbz / cbr / zip / rar / pdf / 长图放这里
   ├── output/         # 翻译完成的漫画输出到这里
   ├── work/           # 中间结果（JSON、擦除底图、翻译缓存），断线续跑用
   ├── fonts/          # 中文字体（自动下载并持久化，可放入自己的 .ttf/.otf）
   ├── cache/          # LaMa 与 RapidOCR 模型缓存，跨会话免重下
   ├── config.yaml     # 配置文件
   └── glossary.yaml   # 术语表（人名/地名固定译法）
   ```
5. 把待翻译漫画上传到 `MyDrive/Colab/comictrans_colab/comictrans/input/`，运行第 6 格开始翻译，第 7 格并排预览效果。

---

## 配置说明

执行 `comictrans init` 会生成 `config.yaml` 和 `glossary.yaml`（参考 [`config.example.yaml`](config.example.yaml) 和 [`glossary.example.yaml`](glossary.example.yaml)）。

- **切换免费 Google 翻译**：将 `config.yaml` 中的 `translator.backend` 改为 `google`（无需 API Key）。
- **更换其它 OpenAI 兼容模型**（OpenAI / 通义 / OpenRouter / Ollama 等）：修改 `translator.base_url` 与 `translator.model`。
- **自定义字体**：将 `.ttf` / `.otf` 放进 `fonts/` 目录，并在 `config.yaml` 中修改 `render.font` / `render.sfx_font`。
- **术语表**：在 `glossary.yaml` 中按 `英文原文: 中文译名` 格式填写。

---

## 命令行用法

```bash
# 1. 生成默认配置与术语表
comictrans init .

# 2. 下载默认中文字体
comictrans fonts -c config.yaml

# 3. 批量翻译（支持多个文件或文件夹）
comictrans run input/ -o output/ -w work/ -c config.yaml

# 4. 手动修改 work/<书名>/pages/0001.json 里的 zh / style / render_box 后，仅重新渲染打包
comictrans render work/book_name -o output/ -c config.yaml

# 5. 如果手动把某些块的 skip 改成了 true（保留原文不擦除），加上 --re-inpaint
comictrans render work/book_name -o output/ -c config.yaml --re-inpaint

# 6. 更新术语表或更换模型后，清空旧译文重新翻译并渲染（不重复 OCR 和擦除）
comictrans retranslate work/book_name -o output/ -c config.yaml
```

### 页面 JSON 结构（`work/<书名>/pages/0001.json`）

```json
{
  "image": "0001.png",
  "size": [1988, 3056],
  "blocks": [
    {
      "id": 0,
      "bbox": [412, 220, 760, 398],
      "src": "WHERE DO YOU THINK YOU'RE GOING?",
      "zh": "你以为你要去哪儿？",
      "type": "bubble",
      "style": {
        "color": "#111111",
        "stroke_color": null,
        "stroke_width": 0,
        "font_size": 28
      },
      "skip": false,
      "render_box": null
    }
  ]
}
```

- 改 `zh`：修正译文。
- 设 `skip: true`：保留原文不擦除不嵌字（配合 `comictrans render --re-inpaint` 生效）。
- 设 `render_box: [x0, y0, x1, y1]`：手动指定排版区域。
