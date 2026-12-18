# 配置、校对与排错手册（Configuration & Troubleshooting）

---

## 1. `config.yaml` 参数详解

通过 `comictrans init <目录>` 生成默认配置（模板见 [config.example.yaml](../config.example.yaml)）。配置文件中 `glossary` 和 `render.font_dir` 若为相对路径，均**相对于 `config.yaml` 所在目录**解析。

### `translator`（翻译引擎）

| 字段 | 默认值 | 说明 |
|---|---|---|
| `backend` | `openai` | `openai`（任意 OpenAI 兼容接口）或 `google`（免费 Google 翻译，无需 Key） |
| `base_url` | `https://api.deepseek.com` | OpenAI 兼容接口地址（如 OpenAI、通义、OpenRouter、本地 Ollama `http://localhost:11434/v1`） |
| `model` | `deepseek-chat` | 模型名称 |
| `api_key_env` | `LLM_API_KEY` | 读取 API Key 的环境变量名（**不要把 Key 写进 yaml**） |
| `temperature` | `1.3` | DeepSeek 官方建议翻译场景使用 `1.3`；其他模型可调回 `0.3~0.7` |
| `context_pages` | `2` | 附带前 N 页已译对白作为上下文（最多 40 条），保证称呼与剧情连贯 |
| `max_retries` | `3` | 单页请求失败或返回缺失 ID 时的指数退避重试次数 |
| `timeout` | `120` | 单次 API 请求超时（秒） |

### `ocr`（文字检测与识别）

| 字段 | 默认值 | 说明 |
|---|---|---|
| `backend` | `rapidocr` | `rapidocr`（默认，轻量且不破坏 Colab PyTorch）或 `paddle`（需额外装 `comictrans[paddle]` + `paddlepaddle`） |
| `engine` | `auto` | RapidOCR 推理后端：`auto`（PyTorch GPU 优先，回退 ONNX）/ `torch` / `onnxruntime` |
| `lang` | `en` | 源语言代码（目前主攻英文 `en`） |
| `device` | `null` | `null` 自动检测 GPU；可强制设 `cpu` 或 `gpu` |
| `min_confidence` | `0.5` | 丢弃低于该置信度的 OCR 行 |
| `extra` | `{}` | 透传给底层 OCR 构造函数的额外参数字典 |

### `grouping`（行合并）

| 字段 | 默认值 | 说明 |
|---|---|---|
| `line_gap_ratio` | `0.75` | 上下两行垂直间隙 `< 行高 × 该值` 才考虑合并（隔着黑边时自动禁止合并） |
| `height_ratio` | `1.8` | 两行字高比超过该值不合并（防止对白与大号拟声词粘连） |

### `inpaint`（原文擦除）

| 字段 | 默认值 | 说明 |
|---|---|---|
| `method` | `auto` | `auto`（均匀纯色背景走中位填充，复杂背景走 LaMa）/ `fill`（强制纯色填充）/ `lama`（强制 AI 修复） |
| `uniform_std_threshold` | `12` | 掩膜外环像素标准差低于该值视为纯色背景 |
| `lama_max_side` | `1024` | 送入 LaMa 的局部裁剪最大边长，控制显存占用 |
| `device` | `null` | `null` 自动选择 CUDA 或 CPU |

### `render`（中文嵌字）

| 字段 | 默认值 | 说明 |
|---|---|---|
| `font_dir` | `fonts` | 字体目录（相对 `config.yaml`）；运行 `comictrans fonts` 自动下载默认字体 |
| `font` | `SourceHanSansSC-Bold.otf` | 对白/旁白主字体（思源黑体粗体，字库最全） |
| `sfx_font` | `ZCOOLKuaiLe-Regular.ttf` | 拟声词字体（站酷快乐体；遇缺字自动回退 `font`） |
| `match_style` | `true` | 是否自动模仿原文的颜色、描边与字号 |
| `min_font_size` | `12` | 二分字号下限（像素） |
| `max_font_scale` | `1.0` | 中文最大字号相对参考字号的倍率 |
| `line_spacing` | `1.15` | 行高倍率 |
| `expand_bubble` | `true` | 是否在擦除后的气泡内使用漫水填充安全区排版 |

### `webtoon`、`io` 与 `glossary`

| 字段 | 默认值 | 说明 |
|---|---|---|
| `webtoon.tile_height` / `overlap` | `2000` / `200` | Webtoon 超长条图切片高度与重叠像素 |
| `io.pdf_dpi` | `200` | PDF 渲染为图片的 DPI（清晰度与体积权衡） |
| `io.jpeg_quality` | `92` | JPG/WebP 输出压缩质量 |
| `glossary` | `glossary.yaml` | 术语表路径（相对 `config.yaml`），文件不存在则忽略 |

---

## 2. 环境变量一览

| 变量名 | 用途 |
|---|---|
| `LLM_API_KEY` | 默认翻译 API Key（可由 `translator.api_key_env` 改名）；Colab 中放在 Secrets |
| `COMICTRANS_CACHE_DIR` | 指定 `big-lama.pt` 与 `rapidocr` 模型缓存目录（Colab 笔记本设为 Drive 的 `cache/` 目录以跨会话复用） |
| `GITHUB_TOKEN` | 仅 Colab 笔记本用于克隆**私有** GitHub 仓库（放在 Colab Secrets） |

---

## 3. 术语表与人工校对流程

### 3.1 编写术语表（`glossary.yaml`）
按 `英文原文: 中文译法` 格式书写（全词、不区分大小写匹配），例如：

```yaml
Superior Iron Man: 究极钢铁侠
Tony Stark: 托尼·斯塔克
Pepper Potts: 佩珀·波茨
Resilient: 韧性公司
Extremis 3.0: 绝境 3.0
```

更新术语表后，无需重新 OCR 和擦除，只需重译并重渲染：
```bash
comictrans retranslate work/<书名> -o output/ -c config.yaml
```

### 3.2 人工修改单页 JSON 后秒级重渲染
打开 `work/<书名>/pages/0001.json`：
- **改译文**：直接修改 `blocks[i].zh`。
- **调样式**：修改 `blocks[i].style` 中的 `color` / `stroke_color` / `stroke_width` / `font_size`。
- **手调排版框**：设置 `blocks[i].render_box: [x0, y0, x1, y1]`。
- **保留原文不翻译**（例如封面 Logo 或半截艺术字）：把 `blocks[i].skip` 改为 `true`。

保存后运行：
```bash
# 仅改了 zh / style / render_box（几秒完成，不调用 API/GPU）
comictrans render work/<书名> -o output/ -c config.yaml

# 如果改了某些块的 skip 字段，需加上 --re-inpaint 重新生成擦除底图
comictrans render work/<书名> -o output/ -c config.yaml --re-inpaint
```

---

## 4. 常见问题排查（Troubleshooting）

| 现象 / 报错 | 原因 | 解决方法 |
|---|---|---|
| `ImportError: libtorch_cuda.so: undefined symbol: ncclCommResume` | 环境中安装的第三方包（如 `paddlepaddle-gpu` 或覆盖安装的 `torch`）与系统 `nvidia-nccl` 冲突 | 在 Colab 点 **代码执行程序 → 断开连接并删除运行时** 换干净实例；确保不要安装 `paddlepaddle-gpu` 或在 `[ml]` 中重装 `torch`（最新版已修复） |
| 解压 `.cbr` 提示缺少 `unrar` | `.cbr` 是 RAR 压缩包，需要系统 `unrar` 二进制 | Linux/Colab 执行 `apt-get install -y unrar`（笔记本第 3 格已自动安装）；Windows 需安装 WinRAR / 7-Zip 并加入 `PATH` |
| `No comic files found` | 输入目录为空，或文件名后缀不在支持列表 | 检查 `input/` 路径；支持 `.cbz` / `.cbr` / `.zip` / `.rar` / `.pdf` / `.jpg` / `.png` / `.webp` 及单层章节子文件夹 |
| 拟声词出现方框豆腐块 `☒` | 艺术字体缺少该汉字字形 | 最新版已自动检测并回退 `SourceHanSansSC-Bold.otf`；如自定义字体请确保 `render.font` 为完整中文字库 |
| 翻译结果仍返回旧版译文 | 命中了 `work/cache.sqlite` 或已有 `pages/*.json` 中 `zh` 非空 | 改了代码想全量重跑请对 `comictrans run` 加 `--force`；仅想重译请运行 `comictrans retranslate` |
| Colab 中 `LaMa unavailable; falling back to OpenCV Telea` | 当前实例 PyTorch 异常或未开 GPU | 切换到 T4 GPU 并换干净运行时即可自动恢复 GPU LaMa 擦除 |
