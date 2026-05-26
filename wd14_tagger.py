#!/usr/bin/env python3
"""
WD14 轻量打标器 — LoRA 训练专用
===================================
基于 SmilingWolf/wd-v1-4 系列模型，对图片目录进行批量自动打标。
每张图片生成同名 .txt 文件，内含逗号分隔的 Danbooru 标签。
支持交互模式和命令行模式，模型自动从 HuggingFace 下载缓存。

用法:
  交互模式:    python wd14_tagger.py
  命令行模式:  python wd14_tagger.py /path/to/images --threshold 0.35
  命令行模式:  python wd14_tagger.py /path/to/images -t 0.4 -m swinv2 --overwrite

作者: Hermes Agent
许可: MIT
"""

import argparse
import csv
import os
import shutil
import sys
import time
import warnings
from pathlib import Path
from typing import Optional
from urllib.request import urlretrieve

# 静音无关警告
warnings.filterwarnings("ignore", message=".*unauthenticated.*")
warnings.filterwarnings("ignore", message=".*local_dir_use_symlinks.*")

import numpy as np
import onnxruntime as ort
from PIL import Image
from rich.console import Console
from rich.panel import Panel
from rich.progress import (
    BarColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeRemainingColumn,
)
from rich.prompt import Confirm, FloatPrompt, Prompt
from rich.table import Table
from rich.text import Text
from tqdm import tqdm

# ──────────────────────────────────────────────────────────────────────
# 模型配置
# ──────────────────────────────────────────────────────────────────────
MODELS = {
    "vit": {
        "name": "ViT (推荐 · 通用性好)",
        "repo": "SmilingWolf/wd-v1-4-vit-tagger-v2",
        "model_file": "model.onnx",
        "tags_file": "selected_tags.csv",
        "input_size": 448,
    },
    "swinv2": {
        "name": "SwinV2 (精度更高 · 稍慢)",
        "repo": "SmilingWolf/wd-v1-4-swinv2-tagger-v2",
        "model_file": "model.onnx",
        "tags_file": "selected_tags.csv",
        "input_size": 448,
    },
    "convnext": {
        "name": "ConvNeXt (速度快)",
        "repo": "SmilingWolf/wd-v1-4-convnext-tagger-v2",
        "model_file": "model.onnx",
        "tags_file": "selected_tags.csv",
        "input_size": 448,
    },
    "convnextv2": {
        "name": "ConvNeXtV2 (新架构)",
        "repo": "SmilingWolf/wd-v1-4-convnextv2-tagger-v2",
        "model_file": "model.onnx",
        "tags_file": "selected_tags.csv",
        "input_size": 448,
    },
    "moat": {
        "name": "MOAT (高精度 · 慢)",
        "repo": "SmilingWolf/wd-v1-4-moat-tagger-v2",
        "model_file": "model.onnx",
        "tags_file": "selected_tags.csv",
        "input_size": 448,
    },
}

CACHE_DIR = Path.home() / ".cache" / "wd14_tagger"
SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif"}

# 下载镜像列表（按优先级）
_MIRRORS = [
    "https://hf-mirror.com",
    "https://hf.xixi17914.com",
]

console = Console()


# ──────────────────────────────────────────────────────────────────────
# 核心引擎
# ──────────────────────────────────────────────────────────────────────
class WD14Tagger:
    """WD14 打标引擎：模型下载、加载、推理、标签映射。"""

    def __init__(self, model_key: str = "vit", threshold: float = 0.35,
                 model_dir: str | None = None):
        self.model_key = model_key
        self.threshold = threshold
        self.cfg = MODELS[model_key]
        self.model_dir = Path(model_dir) if model_dir else None
        self.session: Optional[ort.InferenceSession] = None
        self.tags: list[str] = []
        self.tag_categories: list[str] = []


    def ensure_model(self):
        """下载或定位 ONNX 模型（用户指定目录 > 项目目录 > 缓存 > 下载）"""
        # 用户指定了目录 → 直接用
        if self.model_dir:
            model_path = self.model_dir / "model.onnx"
            tags_path = self.model_dir / "selected_tags.csv"
            if not model_path.exists() or not tags_path.exists():
                raise FileNotFoundError(
                    f"模型目录缺少文件，请确保包含 model.onnx 和 selected_tags.csv:\n"
                    f"  {self.model_dir}"
                )
            console.print(f"[cyan]📂 使用指定模型: {self.model_dir}[/cyan]\n")

        else:
            model_path = CACHE_DIR / self.model_key / "model.onnx"
            tags_path = CACHE_DIR / self.model_key / "selected_tags.csv"

            # 尝试从项目目录找
            if not model_path.exists() or not tags_path.exists():
                repo_name = self.cfg["repo"].split("/")[-1]
                local_repo = Path(__file__).resolve().parent / repo_name

                if local_repo.exists():
                    local_model = local_repo / "model.onnx"
                    local_tags = local_repo / "selected_tags.csv"
                    if local_model.exists() and local_tags.exists():
                        console.print(f"[cyan]📂 找到本地模型: {local_repo}[/cyan]")
                        model_path.parent.mkdir(parents=True, exist_ok=True)
                        if not model_path.exists():
                            shutil.copy2(local_model, model_path)
                        if not tags_path.exists():
                            shutil.copy2(local_tags, tags_path)
                        console.print("[green]✅ 已复制到缓存目录[/green]\n")

            # 缓存没有则下载
            if not model_path.exists() or not tags_path.exists():
                self._download_model(model_path, tags_path)

        # 加载 ONNX 模型
        if self.session is None:
            providers = ["CPUExecutionProvider"]
            self.session = ort.InferenceSession(str(model_path), providers=providers)

        # 加载标签映射
        if not self.tags:
            self.tags, self.tag_categories = self._load_tags(str(tags_path))

    def _load_tags(self, csv_path: str) -> tuple[list[str], list[str]]:
        """解析 selected_tags.csv，返回 (标签列表, 类别列表)。"""
        tags = []
        categories = []
        with open(csv_path, "r", encoding="utf-8") as f:
            reader = csv.reader(f)
            header = next(reader, None)  # skip header
            for row in reader:
                if len(row) >= 2:
                    tags.append(row[1])  # tag name
                    categories.append(row[2] if len(row) > 2 else "0")
        return tags, categories

    def _download_model(self, model_path: Path, tags_path: Path):
        """从镜像站下载模型文件（带重试）。"""
        repo = self.cfg["repo"]
        files = {
            self.cfg["model_file"]: model_path,
            self.cfg["tags_file"]: tags_path,
        }

        console.print(f"\n[cyan]📥 正在下载 {self.cfg['name']} 模型...[/cyan]")
        model_path.parent.mkdir(parents=True, exist_ok=True)

        for fname, dest in files.items():
            if dest.exists():
                continue
            url = f"{repo}/resolve/main/{fname}"
            downloaded = False
            for mirror in _MIRRORS:
                full_url = f"{mirror}/{url}"
                try:
                    console.print(f"   [dim]尝试: {mirror}[/dim]")
                    urlretrieve(full_url, str(dest))
                    console.print(f"   [green]✅ {fname} 下载成功[/green]")
                    downloaded = True
                    break
                except Exception as e:
                    console.print(f"   [yellow]⚠️ {mirror} 失败: {e}[/yellow]")
            if not downloaded:
                raise RuntimeError(
                    f"无法下载 {fname}，请手动下载后放置到:\n"
                    f"  {dest}\n"
                    f"下载地址: https://hf-mirror.com/{url}"
                )

        console.print("[green]✅ 模型下载完成[/green]\n")

    def _preprocess(self, image: Image.Image) -> np.ndarray:
        """图像预处理：白色填充正方形 → BGR → 保持 [0, 255] 范围。"""
        target = self.cfg["input_size"]

        if image.mode != "RGB":
            image = image.convert("RGB")

        w, h = image.size
        ratio = target / max(w, h)
        new_w, new_h = int(w * ratio), int(h * ratio)
        image = image.resize((new_w, new_h), Image.LANCZOS)

        square = Image.new("RGB", (target, target), (255, 255, 255))
        square.paste(image, ((target - new_w) // 2, (target - new_h) // 2))

        arr = np.array(square, dtype=np.float32)
        arr = arr[:, :, ::-1]  # RGB → BGR
        return arr  # [H, W, C]

    def predict(self, image: Image.Image) -> dict[str, float]:
        """对单张图片推理，返回 {tag: confidence}。"""
        self.ensure_model()
        arr = self._preprocess(image)  # [H, W, C] BGR, [0, 255]

        input_name = self.session.get_inputs()[0].name
        tensor = np.expand_dims(arr, axis=0)  # [1, H, W, C]
        output = self.session.run(None, {input_name: tensor})[0][0]

        probs = np.clip(output, 0.0, 1.0)

        results = {}
        for i, prob in enumerate(probs):
            if prob >= self.threshold:
                results[self.tags[i]] = float(prob)
        return results

    def tag_to_str(self, tags: dict[str, float], separator: str = ", ",
                   underscore_to_space: bool = False) -> str:
        """将标签字典转换为逗号分隔字符串，按置信度降序排列。"""
        sorted_tags = sorted(tags.items(), key=lambda x: -x[1])
        result = separator.join(tag for tag, _ in sorted_tags)
        if underscore_to_space:
            result = result.replace("_", " ")
        return result


# ──────────────────────────────────────────────────────────────────────
# 交互模式 — Rich 格式化界面
# ──────────────────────────────────────────────────────────────────────
def interactive_mode():
    """交互式向导模式，用 rich 提供格式化界面。"""
    # ── 欢迎面板 ──
    console.print()
    console.print(
        Panel.fit(
            Text.from_markup(
                "[bold cyan]🎨 WD14 轻量打标器[/bold cyan]\n"
                "[dim]基于 SmilingWolf/wd-v1-4 系列模型 · LoRA 训练数据准备专用[/dim]"
            ),
            border_style="cyan",
        )
    )

    # ── 步骤1：选择图片目录 ──
    console.print("\n[bold]📂 步骤 1/5 — 选择图片目录[/bold]")
    default_dir = str(Path.cwd())
    dir_input = Prompt.ask(
        "   请输入图片目录路径",
        default=default_dir,
    )
    image_dir = Path(dir_input).expanduser().resolve()
    if not image_dir.exists():
        console.print(f"[red]❌ 目录不存在: {image_dir}[/red]")
        return
    if not image_dir.is_dir():
        console.print(f"[red]❌ 不是目录: {image_dir}[/red]")
        return

    # 扫描图片
    images = sorted(
        [
            f
            for f in image_dir.iterdir()
            if f.is_file() and f.suffix.lower() in SUPPORTED_EXTS
        ]
    )
    if not images:
        console.print(
            f"[yellow]⚠️  在 {image_dir} 中未找到图片文件[/yellow]"
        )
        console.print(
            f"   支持的格式: {', '.join(sorted(SUPPORTED_EXTS))}"
        )
        return
    console.print(f"   [green]✅ 找到 {len(images)} 张图片[/green]")

    # ── 步骤2：选择模型 ──
    console.print("\n[bold]🤖 步骤 2/5 — 选择模型[/bold]")
    model_keys = list(MODELS.keys())
    for i, key in enumerate(model_keys, 1):
        marker = "👉" if key == "vit" else "  "
        console.print(f"   {marker} [{i}] {MODELS[key]['name']}")
    console.print(f"      [6] 手动输入模型名")

    choice = Prompt.ask("   请选择", default="1", choices=["1", "2", "3", "4", "5", "6"])
    idx = int(choice) - 1
    if idx < 5:
        model_key = model_keys[idx]
    else:
        model_key = Prompt.ask(
            "   输入模型名", default="vit", choices=list(MODELS.keys())
        )
    console.print(f"   [green]✅ 已选择: {MODELS[model_key]['name']}[/green]")

    # ── 步骤3：设置阈值 ──
    console.print("\n[bold]🎚️  步骤 3/5 — 设置置信度阈值[/bold]")
    console.print("   [dim]阈值越高标签越少但越准确，推荐 0.3~0.5[/dim]")
    threshold = FloatPrompt.ask("   置信度阈值", default=0.35)
    console.print(f"   [green]✅ 阈值: {threshold}[/green]")

    # ── 步骤4：输出选项 ──
    console.print("\n[bold]📝 步骤 4/6 — 输出选项[/bold]")
    overwrite = Confirm.ask(
        "   覆盖已有的 .txt 文件？", default=False
    )
    if overwrite:
        console.print("   [yellow]⚠️  将覆盖已有标签文件[/yellow]")
    else:
        console.print("   [dim]已存在的 .txt 文件将被跳过[/dim]")

    separator_choice = Prompt.ask(
        "   标签分隔符",
        default="1",
        choices=["1", "2"],
    )
    separator = ", " if separator_choice == "1" else ","
    console.print(f"   [green]✅ 分隔符: {'逗号+空格' if separator_choice == '1' else '仅逗号'}[/green]")

    uscore = Confirm.ask("   将下划线 _ 替换为空格？", default=False)
    if uscore:
        console.print("   [green]✅ 标签中 _ → 空格[/green]")

    # ── 步骤6：自定义提示词 ──
    console.print("\n[bold]✏️  步骤 6/6 — 自定义提示词（可选）[/bold]")
    console.print("   [dim]可添加 trigger word 或额外标签，前后各一个[/dim]")
    prefix = Prompt.ask(
        "   前置标签（加在所有标签前面，如 trigger word）",
        default="",
    ).strip()
    append = Prompt.ask(
        "   后置标签（加在所有标签末尾）",
        default="",
    ).strip()
    if prefix:
        console.print(f"   [green]✅ 前置: {prefix}[/green]")
    if append:
        console.print(f"   [green]✅ 后置: {append}[/green]")
    if not prefix and not append:
        console.print("   [dim]未设置自定义标签[/dim]")

    # ── 确认并执行 ──
    console.print()
    summary = Table(title="📋 执行摘要", border_style="blue")
    summary.add_column("项目", style="cyan")
    summary.add_column("值", style="green")
    summary.add_row("图片目录", str(image_dir))
    summary.add_row("图片数量", str(len(images)))
    summary.add_row("模型", MODELS[model_key]["name"].split(" (")[0])
    summary.add_row("阈值", str(threshold))
    summary.add_row("覆盖已有", "是" if overwrite else "否")
    summary.add_row("分隔符", "逗号+空格" if separator_choice == "1" else "逗号")
    summary.add_row("前置标签", prefix if prefix else "(无)")
    summary.add_row("后置标签", append if append else "(无)")
    summary.add_row("_→空格", "是" if uscore else "否")
    console.print(summary)

    if not Confirm.ask("\n🚀 开始打标？", default=True):
        console.print("[dim]已取消[/dim]")
        return

    # ── 执行打标 ──
    run_tagging(image_dir, images, model_key, threshold, overwrite, separator,
                prefix=prefix, append=append, underscore_to_space=uscore)


# ──────────────────────────────────────────────────────────────────────
# 命令行模式
# ──────────────────────────────────────────────────────────────────────
def cli_mode(args):
    """命令行批处理模式。"""
    image_dir = Path(args.directory).expanduser().resolve()
    if not image_dir.exists() or not image_dir.is_dir():
        console.print(f"[red]❌ 目录无效: {args.directory}[/red]")
        sys.exit(1)

    images = sorted(
        [
            f
            for f in image_dir.iterdir()
            if f.is_file() and f.suffix.lower() in SUPPORTED_EXTS
        ]
    )
    if not images:
        console.print(f"[yellow]⚠️  未找到图片[/yellow]")
        sys.exit(0)

    model_key = args.model
    if model_key not in MODELS:
        console.print(f"[red]❌ 未知模型: {model_key}[/red]")
        console.print(f"   可用: {', '.join(MODELS.keys())}")
        sys.exit(1)

    separator = ", " if args.space_separator else ","
    run_tagging(image_dir, images, model_key, args.threshold, args.overwrite, separator,
                prefix=args.prefix or "", append=args.append or "",
                underscore_to_space=args.underscore_to_space)


# ──────────────────────────────────────────────────────────────────────
# 打标执行
# ──────────────────────────────────────────────────────────────────────
def run_tagging(
    image_dir: Path,
    images: list[Path],
    model_key: str,
    threshold: float,
    overwrite: bool,
    separator: str,
    prefix: str = "",
    append: str = "",
    underscore_to_space: bool = False,
):
    """执行批量打标，带进度条和结果统计。"""
    console.print(f"\n[bold cyan]🔧 初始化模型...[/bold cyan]")
    tagger = WD14Tagger(model_key=model_key, threshold=threshold)

    # 预热：加载模型
    try:
        tagger.ensure_model()
        console.print(
            f"[green]✅ 模型就绪 — {MODELS[model_key]['name'].split(' (')[0]} · {len(tagger.tags)} 个标签[/green]\n"
        )
    except Exception as e:
        console.print(f"[red]❌ 模型加载失败: {e}[/red]")
        return

    # 批量打标
    tagged = 0
    skipped = 0
    failed = 0
    empty = 0
    errors: list[tuple[str, str]] = []

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
        TimeRemainingColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("[cyan]打标中...", total=len(images))

        for img_path in images:
            txt_path = img_path.with_suffix(".txt")
            progress.update(task, description=f"[cyan]{img_path.name}")

            # 跳过已存在的（除非覆盖模式）
            if txt_path.exists() and not overwrite:
                skipped += 1
                progress.advance(task)
                continue

            try:
                img = Image.open(img_path)
                tags = tagger.predict(img)
                img.close()

                if tags:
                    tag_str = tagger.tag_to_str(tags, separator, underscore_to_space)
                    if prefix:
                        tag_str = prefix + separator + tag_str
                    if append:
                        tag_str = tag_str + separator + append
                    txt_path.write_text(tag_str, encoding="utf-8")
                    tagged += 1
                else:
                    # 无标签：只写自定义提示词
                    custom = separator.join(filter(None, [prefix, append]))
                    txt_path.write_text(custom, encoding="utf-8")
                    empty += 1

            except Exception as e:
                failed += 1
                errors.append((img_path.name, str(e)))

            progress.advance(task)

    # ── 结果汇总 ──
    console.print()
    result_table = Table(title="📊 打标结果", border_style="green")
    result_table.add_column("状态", style="cyan")
    result_table.add_column("数量", style="bold", justify="right")
    result_table.add_column("说明", style="dim")

    total = len(images)
    result_table.add_row("[green]✅ 已打标[/green]", str(tagged), "成功生成标签")
    if empty > 0:
        result_table.add_row("[yellow]⚪ 无标签[/yellow]", str(empty), "未超过阈值，已写入空文件")
    if skipped > 0:
        result_table.add_row("[dim]⏭️  已跳过[/dim]", str(skipped), "已有 .txt 且未启用覆盖")
    if failed > 0:
        result_table.add_row("[red]❌ 失败[/red]", str(failed), "处理出错")
    result_table.add_row("[bold]📷 总计[/bold]", str(total), "")

    console.print(result_table)

    if errors:
        console.print("\n[red]错误详情:[/red]")
        for fname, err in errors[:10]:
            console.print(f"  [dim]• {fname}:[/dim] [red]{err}[/red]")
        if len(errors) > 10:
            console.print(f"  [dim]... 还有 {len(errors) - 10} 个错误[/dim]")

    # 显示一些标签示例
    if tagged > 0:
        console.print("\n[bold]🏷️  标签示例 (前5张):[/bold]")
        for img_path in images[:5]:
            txt_path = img_path.with_suffix(".txt")
            if txt_path.exists():
                content = txt_path.read_text(encoding="utf-8").strip()
                if content:
                    preview = content[:120] + ("..." if len(content) > 120 else "")
                    console.print(f"  [dim]{img_path.name}[/dim] → [green]{preview}[/green]")

    console.print(f"\n[bold green]✨ 完成！标签文件已保存到: {image_dir}[/bold green]")


# ──────────────────────────────────────────────────────────────────────
# 入口
# ──────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="WD14 轻量打标器 — LoRA 训练图片自动打标",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python wd14_tagger.py                              # 交互模式
  python wd14_tagger.py ./images --threshold 0.4      # 命令行模式
  python wd14_tagger.py ./images -t 0.3 -m swinv2 --overwrite
  python wd14_tagger.py ./images --prefix "sks_my_char" --append "from side"

可用模型: vit, swinv2, convnext, convnextv2, moat
        """,
    )
    parser.add_argument(
        "directory",
        nargs="?",
        help="图片目录路径（不指定则进入交互模式）",
    )
    parser.add_argument(
        "-t", "--threshold",
        type=float,
        default=0.35,
        help="置信度阈值 (0.0~1.0)，默认 0.35",
    )
    parser.add_argument(
        "-m", "--model",
        default="vit",
        choices=list(MODELS.keys()),
        help="模型选择，默认 vit",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="覆盖已有的 .txt 标签文件",
    )
    parser.add_argument(
        "--prefix",
        default="",
        help="前置标签（加在所有标签前面，如 trigger word: sks_my_character）",
    )
    parser.add_argument(
        "--append",
        default="",
        help="后置标签（加在所有标签末尾）",
    )
    parser.add_argument(
        "--no-space",
        dest="space_separator",
        action="store_false",
        help="标签分隔符不加空格（默认逗号+空格）",
    )
    parser.add_argument(
        "--underscore-to-space",
        dest="underscore_to_space",
        action="store_true",
        help="将标签中的下划线 _ 替换为空格",
    )

    args = parser.parse_args()

    if args.directory is None:
        interactive_mode()
    else:
        cli_mode(args)


if __name__ == "__main__":
    main()
