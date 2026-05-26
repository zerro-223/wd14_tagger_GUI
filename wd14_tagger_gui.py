#!/usr/bin/env python3
"""
WD14 打标器 GUI — 简洁交互界面
双击运行，选择图片目录，点击开始即可。
支持前置/后置自定义标签（trigger word 等）。
"""

import os
import sys
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from pathlib import Path

# 确保能导入同目录下的核心模块
sys.path.insert(0, str(Path(__file__).resolve().parent))
from wd14_tagger import WD14Tagger, MODELS, SUPPORTED_EXTS


# ──────────────────────────────────────────────────────────────────────
# 主窗口
# ──────────────────────────────────────────────────────────────────────
class App:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("WD14 轻量打标器")
        self.root.geometry("620x580")
        self.root.resizable(True, True)
        self.root.minsize(520, 500)

        # 状态
        self.image_dir: Path | None = None
        self.images: list[Path] = []
        self.running = False

        self._build_ui()

    # ── UI 构建 ──────────────────────────────────────────────────────

    def _build_ui(self):
        # 标题
        header = ttk.Frame(self.root)
        header.pack(fill="x", padx=12, pady=(12, 6))
        ttk.Label(
            header, text="🎨 WD14 轻量打标器", font=("Microsoft YaHei", 14, "bold")
        ).pack(side="left")
        ttk.Label(
            header, text="LoRA 训练数据准备", font=("Microsoft YaHei", 9), foreground="gray"
        ).pack(side="left", padx=8)

        # ── 图片目录 ──
        dir_frame = ttk.LabelFrame(self.root, text="图片目录", padding=8)
        dir_frame.pack(fill="x", padx=12, pady=(4, 4))

        row1 = ttk.Frame(dir_frame)
        row1.pack(fill="x")
        self.dir_var = tk.StringVar()
        ttk.Entry(row1, textvariable=self.dir_var).pack(side="left", fill="x", expand=True)
        ttk.Button(row1, text="浏览...", command=self._browse_dir, width=8).pack(side="left", padx=(6, 0))

        self.count_label = ttk.Label(dir_frame, text="已找到: 0 张图片", foreground="gray")
        self.count_label.pack(anchor="w", pady=(4, 0))

        # ── 模型 ──
        model_frame = ttk.LabelFrame(self.root, text="模型设置", padding=8)
        model_frame.pack(fill="x", padx=12, pady=(4, 4))

        model_row = ttk.Frame(model_frame)
        model_row.pack(fill="x")
        ttk.Label(model_row, text="模型:").pack(side="left")
        self.model_var = tk.StringVar(value="vit")
        model_combo = ttk.Combobox(
            model_row,
            textvariable=self.model_var,
            values=list(MODELS.keys()),
            state="readonly",
            width=12,
        )
        model_combo.pack(side="left", padx=(6, 20))

        ttk.Label(model_row, text="阈值:").pack(side="left")
        self.threshold_var = tk.DoubleVar(value=0.35)
        threshold_scale = ttk.Scale(
            model_row,
            from_=0.05,
            to=0.95,
            variable=self.threshold_var,
            orient="horizontal",
            length=160,
        )
        threshold_scale.pack(side="left", padx=(6, 6))
        self.threshold_label = ttk.Label(model_row, text="0.35", width=4)
        self.threshold_label.pack(side="left")
        threshold_scale.configure(command=self._on_threshold_change)

        # 模型目录（可选，覆盖默认缓存）
        model_dir_row = ttk.Frame(model_frame)
        model_dir_row.pack(fill="x", pady=(6, 0))
        ttk.Label(model_dir_row, text="模型目录:").pack(side="left")
        self.model_dir_var = tk.StringVar()
        ttk.Entry(model_dir_row, textvariable=self.model_dir_var).pack(side="left", fill="x", expand=True)
        ttk.Button(model_dir_row, text="浏览...", command=self._browse_model_dir, width=8).pack(side="left", padx=(6, 0))
        ttk.Label(model_frame, text="留空则使用默认缓存，填入则直接读取该目录下的 model.onnx + selected_tags.csv",
                  foreground="gray", font=("", 8)).pack(anchor="w", pady=(2, 0))

        # ── 自定义标签 ──
        tag_frame = ttk.LabelFrame(self.root, text="自定义标签（可选）", padding=8)
        tag_frame.pack(fill="x", padx=12, pady=(4, 4))

        ttk.Label(tag_frame, text="前置 (trigger word):").pack(anchor="w")
        self.prefix_var = tk.StringVar()
        ttk.Entry(tag_frame, textvariable=self.prefix_var).pack(fill="x", pady=(2, 6))

        ttk.Label(tag_frame, text="后置:").pack(anchor="w")
        self.append_var = tk.StringVar()
        ttk.Entry(tag_frame, textvariable=self.append_var).pack(fill="x")

        # ── 选项 ──
        opt_frame = ttk.Frame(self.root)
        opt_frame.pack(fill="x", padx=12, pady=(4, 4))
        self.overwrite_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(opt_frame, text="覆盖已有 .txt 文件", variable=self.overwrite_var).pack(side="left")
        self.uscore_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(opt_frame, text="下划线 _ → 空格", variable=self.uscore_var).pack(side="left", padx=(16, 0))

        # ── 按钮 ──
        btn_frame = ttk.Frame(self.root)
        btn_frame.pack(fill="x", padx=12, pady=(8, 4))
        self.start_btn = ttk.Button(btn_frame, text="🚀 开始打标", command=self._start_tagging)
        self.start_btn.pack(fill="x", ipady=4)

        # ── 进度 ──
        self.progress = ttk.Progressbar(
            self.root, mode="determinate", length=400
        )
        self.progress.pack(fill="x", padx=12, pady=(4, 2))

        self.status_var = tk.StringVar(value="就绪，请选择图片目录")
        ttk.Label(self.root, textvariable=self.status_var, foreground="gray").pack(anchor="w", padx=14)

        # ── 日志 ──
        log_frame = ttk.LabelFrame(self.root, text="日志", padding=4)
        log_frame.pack(fill="both", expand=True, padx=12, pady=(4, 12))

        self.log_text = tk.Text(
            log_frame,
            height=8,
            wrap="word",
            font=("Consolas", 9),
            state="disabled",
            bg="#f8f8f8",
        )
        scrollbar = ttk.Scrollbar(log_frame, command=self.log_text.yview)
        self.log_text.configure(yscrollcommand=scrollbar.set)
        self.log_text.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        # 按回车键自动加载目录
        self.dir_var.trace_add("write", lambda *_: self._auto_scan())

    # ── 事件处理 ──────────────────────────────────────────────────────

    def _on_threshold_change(self, value):
        self.threshold_label.configure(text=f"{float(value):.2f}")

    def _browse_dir(self):
        path = filedialog.askdirectory(title="选择图片目录")
        if path:
            self.dir_var.set(path)
            self._scan_dir(Path(path))

    def _browse_model_dir(self):
        path = filedialog.askdirectory(title="选择模型目录 (含 model.onnx + selected_tags.csv)")
        if path:
            self.model_dir_var.set(path)

    def _auto_scan(self):
        path = self.dir_var.get().strip()
        if path:
            p = Path(path)
            if p.exists() and p.is_dir():
                self._scan_dir(p)

    def _scan_dir(self, directory: Path):
        self.image_dir = directory
        self.images = sorted(
            [
                f
                for f in directory.iterdir()
                if f.is_file() and f.suffix.lower() in SUPPORTED_EXTS
            ]
        )
        self.count_label.configure(
            text=f"已找到: {len(self.images)} 张图片",
            foreground="green" if self.images else "red",
        )
        if not self.images:
            self._log("⚠️ 此目录中未找到支持的图片文件")
            self._log(f"   支持格式: {', '.join(sorted(SUPPORTED_EXTS))}")

    def _log(self, text: str):
        def _do():
            self.log_text.configure(state="normal")
            self.log_text.insert("end", text + "\n")
            self.log_text.see("end")
            self.log_text.configure(state="disabled")
        self.root.after(0, _do)

    def _set_running(self, running: bool):
        self.running = running
        def _do():
            state = "disabled" if running else "normal"
            self.start_btn.configure(state=state)
            self.start_btn.configure(text="⏳ 处理中..." if running else "🚀 开始打标")
        self.root.after(0, _do)

    # ── 打标逻辑（后台线程）───────────────────────────────────────────

    def _start_tagging(self):
        if self.running:
            return

        if not self.images:
            messagebox.showwarning("提示", "请先选择包含图片的目录")
            return

        self._set_running(True)
        self.progress["value"] = 0
        self.log_text.configure(state="normal")
        self.log_text.delete("1.0", "end")
        self.log_text.configure(state="disabled")

        threshold = self.threshold_var.get()
        model_key = self.model_var.get()
        overwrite = self.overwrite_var.get()
        prefix = self.prefix_var.get().strip()
        append = self.append_var.get().strip()
        model_dir = self.model_dir_var.get().strip() or None
        underscore_to_space = self.uscore_var.get()

        thread = threading.Thread(
            target=self._run_tagging,
            args=(model_key, threshold, overwrite, prefix, append, model_dir, underscore_to_space),
            daemon=True,
        )
        thread.start()

    def _run_tagging(
        self, model_key: str, threshold: float, overwrite: bool,
        prefix: str, append: str, model_dir: str | None,
        underscore_to_space: bool,
    ):
        try:
            self._update_status("🔧 加载模型中...")
            self._log(f"模型: {model_key}  阈值: {threshold}")
            if prefix:
                self._log(f"前置标签: {prefix}")
            if append:
                self._log(f"后置标签: {append}")
            if underscore_to_space:
                self._log("下划线→空格: 是")
            self._log(f"图片总数: {len(self.images)}\n")

            tagger = WD14Tagger(model_key=model_key, threshold=threshold, model_dir=model_dir)
            tagger.ensure_model()
            self._log(f"✅ 模型就绪 — {len(tagger.tags)} 个标签\n")

            tagged = 0
            skipped = 0
            failed = 0
            empty = 0
            total = len(self.images)
            separator = ", "

            for i, img_path in enumerate(self.images):
                if not self.running:
                    break

                txt_path = img_path.with_suffix(".txt")

                if txt_path.exists() and not overwrite:
                    skipped += 1
                    self._update_progress(i + 1, total, f"⏭️ 跳过: {img_path.name}")
                    continue

                try:
                    from PIL import Image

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
                        custom = separator.join(filter(None, [prefix, append]))
                        txt_path.write_text(custom, encoding="utf-8")
                        empty += 1

                except Exception as e:
                    failed += 1
                    self._log(f"❌ {img_path.name}: {e}")

                self._update_progress(i + 1, total, f"处理中: {img_path.name}")

            # 结果汇总
            self._log("\n" + "─" * 40)
            self._log(f"✅ 已打标: {tagged}")
            if empty:
                self._log(f"⚪ 无标签: {empty}")
            if skipped:
                self._log(f"⏭️ 已跳过: {skipped}")
            if failed:
                self._log(f"❌ 失败: {failed}")
            self._log(f"📷 总计: {total}")
            self._log("─" * 40)

            # 展示标签示例
            if tagged > 0:
                self._log("\n🏷️ 标签示例 (前3张):")
                for img_path in self.images[:3]:
                    txt_path = img_path.with_suffix(".txt")
                    if txt_path.exists():
                        content = txt_path.read_text(encoding="utf-8").strip()
                        if content:
                            preview = content[:100] + ("..." if len(content) > 100 else "")
                            self._log(f"  {img_path.name} → {preview}")

            self._update_status(f"✨ 完成！{tagged} 张已打标，标签保存在: {self.image_dir}")

        except Exception as e:
            self._log(f"\n❌ 错误: {e}")
            self._update_status(f"❌ 失败: {e}")
        finally:
            self._set_running(False)
            self.root.after(0, lambda: self.progress.configure(value=100))

    def _update_progress(self, current: int, total: int, text: str):
        self.root.after(0, lambda: self.progress.configure(value=current / total * 100))
        self.root.after(0, lambda: self.status_var.set(text))

    def _update_status(self, text: str):
        self.root.after(0, lambda: self.status_var.set(text))
        self.root.after(0, lambda: self._log(text))


# ──────────────────────────────────────────────────────────────────────
# 入口
# ──────────────────────────────────────────────────────────────────────
def main():
    root = tk.Tk()

    # 尝试设置窗口图标（可选）
    try:
        root.iconbitmap(default="")
    except Exception:
        pass

    app = App(root)

    # 居中显示
    root.update_idletasks()
    w = root.winfo_width()
    h = root.winfo_height()
    sw = root.winfo_screenwidth()
    sh = root.winfo_screenheight()
    x = (sw - w) // 2
    y = (sh - h) // 2
    root.geometry(f"+{x}+{y}")

    root.mainloop()


if __name__ == "__main__":
    main()
