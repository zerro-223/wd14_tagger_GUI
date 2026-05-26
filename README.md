# WD14 Tagger GUI

基于 [SmilingWolf/wd-v1-4](https://huggingface.co/SmilingWolf) 系列 ONNX 模型的图片自动打标工具，专为 LoRA / Stable Diffusion 训练数据准备设计。支持图形界面和命令行双模式，模型自动从 HuggingFace 下载，开箱即用。

---

## 功能特点

- **图形界面 + 命令行双模式**：GUI 适合新手小白点点鼠标，CLI 适合批量脚本集成
- **5 种模型可选**：ViT / SwinV2 / ConvNeXt / ConvNeXtV2 / MOAT，覆盖速度与精度各种需求
- **模型自动下载**：首次运行自动从 HuggingFace 镜像站下载 ONNX 模型，无需手动配置
- **独立虚拟环境**：`.venv` 打包，解压即用，不污染系统 Python 环境
- **兼容 LoRA 训练**：每张图片生成同名 `.txt` 标签文件，逗号分隔，直接用于 SD 训练工具
- **支持自定义标签**：可添加前置/后置触发词（trigger word），下划线自动转空格
- **跨平台**：Windows / Linux / macOS 均可运行

---

## 支持的图片格式

`.jpg` / `.jpeg` / `.png` / `.webp` / `.bmp` / `.gif`

---

## 安装步骤

### 前置要求

- Python 3.10 或更高版本
- 网络连接（首次运行需下载模型，约 600MB）

### 快速安装

```bash
# 1. 进入项目目录
cd wd14-tagger

# 2. 激活虚拟环境（已有 .venv）
# Windows
.\.venv\Scripts\activate

# Linux / macOS
source .venv/bin/activate

# 3. 如果缺少依赖则安装
pip install -r requirements.txt

# 4. 运行 GUI 图形界面
python wd14_tagger_gui.py

# 或运行命令行交互模式
python wd14_tagger.py
```

---

## 使用方法

### 图形界面模式（推荐）

```bash
python wd14_tagger_gui.py
```

界面说明：

| 设置项 | 说明 |
|--------|------|
| **图片目录** | 选择包含待打标图片的文件夹 |
| **模型** | 选择使用的模型架构（默认 ViT） |
| **阈值** | 置信度阈值，越高标签越少但越精准，推荐 0.3~0.5 |
| **覆盖已有** | 是否覆盖之前生成的 `.txt` 文件 |
| **下划线→空格** | 将标签中的 `1girl` 转为 `1girl`（空格） |
| **前置标签** | 添加在所有标签前面（如 trigger word `sks_person`） |
| **后置标签** | 添加在所有标签末尾（如风格描述 `masterpiece`） |
| **模型目录** | 可选，手动指定包含 `model.onnx` 和 `selected_tags.csv` 的目录 |

### 命令行模式

#### 交互模式

```bash
python wd14_tagger.py
```

按向导步骤操作：选择目录 → 选模型 → 设阈值 → 确认执行。

#### 批处理模式

```bash
python wd14_tagger.py <图片目录> [选项]
```

**常用选项：**

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `-t, --threshold` | 置信度阈值（0.0~1.0） | 0.35 |
| `-m, --model` | 模型：vit / swinv2 / convnext / convnextv2 / moat | vit |
| `--overwrite` | 覆盖已有的 `.txt` 文件 | 否 |
| `--prefix` | 前置标签（trigger word） | 无 |
| `--append` | 后置标签 | 无 |
| `--underscore-to-space` | 标签内下划线转空格 | 否 |
| `--no-space` | 标签分隔符不加空格 | 否 |

**示例：**

```bash
# 使用 SwinV2 模型，阈值 0.4，覆盖已有文件
python wd14_tagger.py ./my_images -m swinv2 -t 0.4 --overwrite

# 添加 trigger word
python wd14_tagger.py ./my_images --prefix "sks_my_character"

# 下划线转空格
python wd14_tagger.py ./my_images --underscore-to-space
```

---

## 模型说明

| 模型 | 特点 | 推荐场景 |
|------|------|----------|
| **vit**（默认） | 通用性好，速度快 | 一般 LoRA 训练 |
| **swinv2** | 精度更高，稍慢 | 高质量数据集、需要精细标签 |
| **convnext** | 速度最快 | 大量图片快速初筛 |
| **convnextv2** | 新架构 | 尝试不同模型风格 |
| **moat** | 最高精度，最慢 | 对标签质量要求极高 |

首次选择模型后会自动下载（~600MB），缓存到 `~/.cache/wd14_tagger/` 目录，后续无需重复下载。

---

## 输出格式

每张图片 `xxx.png` 会生成同名 `xxx.txt`：

```
1girl, solo, long hair, blue eyes, school uniform, looking at viewer, blush, smile, white background
```

标签按置信度从高到低排序，可直接用于 Stable Diffusion / LoRA 训练工具（如 Kohya_ss、Stable Diffusion WebUI 等）。

---

## 配置说明

### 模型缓存位置

```
~/.cache/wd14_tagger/
├── vit/
│   ├── model.onnx
│   └── selected_tags.csv
├── swinv2/
│   ├── model.onnx
│   └── selected_tags.csv
└── ...
```

### 自定义模型目录

如需使用本地模型，在 GUI 中填写模型目录路径（需包含 `model.onnx` 和 `selected_tags.csv`），或将模型文件放入项目目录下的 `{repo_name}/` 文件夹中。

### 标签排除（进阶）

在命令行模式下可通过修改源码的 `exclude_tags` 参数排除不需要的标签（如 `no humans`, `simple background` 等常见干扰标签）。

---

## 项目结构

```
wd14-tagger/
├── wd14_tagger.py          # 核心引擎 + CLI 入口
├── wd14_tagger_gui.py      # GUI 图形界面
├── requirements.txt        # 依赖列表
├── README.md              # 本文档
├── LICENSE               # MIT 开源协议
├── 启动GUI.bat           # Windows 一键启动脚本
├── .venv/                # Python 虚拟环境（可选）
└── venv/                 # Python 虚拟环境
```

---

## 常见问题

### Q: 提示 "目录不存在" 或 "未找到图片"？

确保图片目录路径正确，且目录中包含支持格式的图片文件（`.jpg` / `.png` 等）。

### Q: 每次运行都要下载模型？

不是。模型下载一次后会缓存到 `~/.cache/wd14_tagger/` 目录，后续自动使用缓存。

### Q: 模型下载失败？

脚本会自动尝试多个 HuggingFace 镜像站。如果仍然失败，可手动从以下地址下载模型文件：

- https://hf-mirror.com/SmilingWolf/wd-v1-4-vit-tagger-v2

下载后将 `model.onnx` 和 `selected_tags.csv` 放入 `~/.cache/wd14_tagger/vit/` 目录即可。

### Q: 如何只保留高置信度的标签？

调高阈值参数，例如 `-t 0.6` 或在 GUI 中将滑块右移。阈值越高标签越少但越准确。

---

## 贡献指南

欢迎提交 Issue 和 Pull Request！

- 发现 Bug？请提交详细的重现步骤
- 有新功能想法？欢迎讨论和实现
- 代码规范：遵循 PEP 8，提交前请运行 `python -m py_compile` 检查语法

---

## 联系方式

- **GitHub Issues**: https://github.com/zerro-223/wd14_tagger_GUI/issues
- **GitHub 仓库**: https://github.com/zerro-223/wd14_tagger_GUI

---

## 致谢

- 模型来自 [SmilingWolf/wd-v1-4](https://huggingface.co/SmilingWolf)（HuggingFace）
- 基于 [ONNX Runtime](https://onnxruntime.ai/) 进行推理加速
- GUI 参考了 [ComfyUI-WD14-Tagger](https://github.com/pythongosssss/ComfyUI-WD14-Tagger) 的预处理逻辑

---

## 开源协议

本项目基于 [MIT License](LICENSE) 开源，可自由使用、修改和分发。