"""
main.py
-------
Runs train_tapping.py then train_cracks.py sequentially on the same GPU,
then generates results/REPORT.md — a complete analysis report.

Usage:
    python main.py                # full run: train + report
    python main.py --report-only  # regenerate report from already-saved JSON files
"""

import argparse
import json
import platform
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np

# ── Hardware info (best-effort) ───────────────────────────────────────────────
try:
    import torch
    if torch.cuda.is_available():
        p      = torch.cuda.get_device_properties(0)
        VRAM   = p.total_memory // (1024**3)
        GPU    = f"{p.name} ({VRAM} GB VRAM)"
    else:
        GPU    = "CPU only"
    CUDA_VER  = torch.version.cuda or "N/A"
    TORCH_VER = torch.__version__
except Exception:
    GPU, CUDA_VER, TORCH_VER = "N/A", "N/A", "N/A"

HERE = Path(__file__).parent

# ── Task descriptors ─────────────────────────────────────────────────────────
TASKS = [
    {
        "name":         "Tapping",
        "script":       HERE / "train_tapping.py",
        "metrics_file": HERE / "results/taping/taping_metrics.json",
        "mask_source":  "SAM-generated masks from bounding-box annotations",
        "emoji":        "🧱",
    },
    {
        "name":         "Cracks",
        "script":       HERE / "train_cracks.py",
        "metrics_file": HERE / "results/cracks/cracks_metrics.json",
        "mask_source":  "Polygon annotations (ground truth segmentation)",
        "emoji":        "🔍",
    },
]

REPORTS_ROOT = HERE / "results" / "main_reports"
PLOTS_DIR    = REPORTS_ROOT / "plots"
REPORT_OUT   = REPORTS_ROOT / "REPORT.md"


# ═══════════════════════════════════════════════════════════════════
#  Subprocess runner
# ═══════════════════════════════════════════════════════════════════
def run_script(script: Path, extra_args: list = None) -> tuple:
    """Run a Python script in-process (live stdout) and return (exit_code, elapsed_s)."""
    t0 = time.time()
    cmd = [sys.executable, str(script)]
    if extra_args:
        cmd.extend(extra_args)
    result = subprocess.run(cmd, cwd=HERE)
    return result.returncode, time.time() - t0


# ═══════════════════════════════════════════════════════════════════
#  Matplotlib helpers
# ═══════════════════════════════════════════════════════════════════
def _dark_style():
    plt.rcParams.update({
        "figure.facecolor": "#0d1117",
        "axes.facecolor":   "#161b22",
        "axes.edgecolor":   "#30363d",
        "axes.labelcolor":  "#c9d1d9",
        "xtick.color":      "#8b949e",
        "ytick.color":      "#8b949e",
        "legend.facecolor": "#0d1117",
        "legend.edgecolor": "#30363d",
        "legend.labelcolor":"#c9d1d9",
        "text.color":       "#c9d1d9",
        "grid.color":       "#21262d",
        "grid.alpha":       1.0,
        "font.family":      "DejaVu Sans",
    })


def plot_loss(history: list, task_name: str, out_dir: Path) -> Path:
    _dark_style()
    epochs = [h["epoch"]      for h in history]
    train  = [h["train_loss"] for h in history]
    val    = [h["val_loss"]   for h in history]

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(epochs, train, color="#58a6ff", lw=2.2, marker="o", ms=5, label="Train Loss")
    ax.plot(epochs, val,   color="#f78166", lw=2.2, marker="s", ms=5, label="Val Loss")
    ax.fill_between(epochs, train, val, alpha=0.07, color="#8b949e")
    ax.set_title(f"{task_name}  —  Loss Curves", fontsize=14, pad=10)
    ax.set_xlabel("Epoch"), ax.set_ylabel("Loss")
    ax.legend(framealpha=0.8), ax.grid(True)
    ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))
    plt.tight_layout()
    out = out_dir / f"{task_name.lower()}_loss.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_metrics(history: list, task_name: str, out_dir: Path) -> Path:
    _dark_style()
    epochs = [h["epoch"]    for h in history]
    miou   = [h["val_mIoU"] for h in history]
    dice   = [h["val_Dice"] for h in history]

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(epochs, miou, color="#3fb950", lw=2.2, marker="o", ms=5, label="Val mIoU")
    ax.plot(epochs, dice, color="#d2a8ff", lw=2.2, marker="s", ms=5, label="Val Dice")
    ax.set_ylim(0, min(1.05, max(max(miou), max(dice)) * 1.25 + 0.05))
    ax.set_title(f"{task_name}  —  Validation Metrics", fontsize=14, pad=10)
    ax.set_xlabel("Epoch"), ax.set_ylabel("Score")
    ax.legend(framealpha=0.8), ax.grid(True)
    ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))
    plt.tight_layout()
    out = out_dir / f"{task_name.lower()}_metrics.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_combined(all_metrics: dict, out_dir: Path) -> Path:
    """4-panel overview: loss + metrics for each task."""
    _dark_style()
    task_names = [t for t, m in all_metrics.items() if m.get("history")]
    n = len(task_names)
    if n == 0:
        # dummy
        fig, ax = plt.subplots()
        ax.text(0.5, 0.5, "No data", ha="center", va="center")
        out = out_dir / "combined.png"
        fig.savefig(out, dpi=100); plt.close(fig)
        return out

    fig, axes = plt.subplots(n, 2, figsize=(16, 4 * n))
    if n == 1:
        axes = [axes]  # keep 2-D indexing

    for row, tname in enumerate(task_names):
        hist   = all_metrics[tname]["history"]
        epochs = [h["epoch"]      for h in hist]
        train  = [h["train_loss"] for h in hist]
        val_l  = [h["val_loss"]   for h in hist]
        miou   = [h["val_mIoU"]   for h in hist]
        dice   = [h["val_Dice"]   for h in hist]

        ax0 = axes[row][0]
        ax0.plot(epochs, train, color="#58a6ff", lw=2, marker="o", ms=4, label="Train Loss")
        ax0.plot(epochs, val_l, color="#f78166", lw=2, marker="s", ms=4, label="Val Loss")
        ax0.fill_between(epochs, train, val_l, alpha=0.07, color="#8b949e")
        ax0.set_title(f"{tname}  —  Loss", fontsize=12)
        ax0.set_xlabel("Epoch"), ax0.set_ylabel("Loss")
        ax0.legend(fontsize=9), ax0.grid(True)
        ax0.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))

        ax1 = axes[row][1]
        ax1.plot(epochs, miou, color="#3fb950", lw=2, marker="o", ms=4, label="Val mIoU")
        ax1.plot(epochs, dice, color="#d2a8ff", lw=2, marker="s", ms=4, label="Val Dice")
        ax1.set_ylim(0, 1)
        ax1.set_title(f"{tname}  —  Val mIoU & Dice", fontsize=12)
        ax1.set_xlabel("Epoch"), ax1.set_ylabel("Score")
        ax1.legend(fontsize=9), ax1.grid(True)
        ax1.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))

    plt.suptitle("Drywall Segmentation — Training Overview", fontsize=15, y=1.01)
    plt.tight_layout()
    out = out_dir / "combined_overview.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_bar_comparison(all_metrics: dict, out_dir: Path) -> Path:
    _dark_style()
    tasks  = [t for t, m in all_metrics.items() if m]
    colors = ["#58a6ff", "#3fb950", "#f78166", "#d2a8ff"]
    miou   = [all_metrics[t].get("test_mIoU", 0) for t in tasks]
    dice   = [all_metrics[t].get("test_Dice",  0) for t in tasks]

    x = np.arange(len(tasks))
    w = 0.35
    fig, ax = plt.subplots(figsize=(8, 4))
    b1 = ax.bar(x - w/2, miou, w, label="Test mIoU", color="#58a6ff", alpha=0.90, zorder=3)
    b2 = ax.bar(x + w/2, dice, w, label="Test Dice", color="#3fb950", alpha=0.90, zorder=3)
    ax.bar_label(b1, fmt="%.4f", color="#c9d1d9", fontsize=9, padding=3)
    ax.bar_label(b2, fmt="%.4f", color="#c9d1d9", fontsize=9, padding=3)
    ax.set_xticks(x), ax.set_xticklabels(tasks, fontsize=12)
    ax.set_ylim(0, 1.15), ax.set_ylabel("Score")
    ax.set_title("Final Test Results — Comparison", fontsize=13)
    ax.legend(), ax.grid(axis="y", zorder=0)
    plt.tight_layout()
    out = out_dir / "bar_comparison.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


# ═══════════════════════════════════════════════════════════════════
#  README generator
# ═══════════════════════════════════════════════════════════════════
def _rel(img_path: Path, from_dir: Path) -> str:
    """Return forward-slash relative path for Markdown image embedding."""
    return img_path.relative_to(from_dir).as_posix()


def _epoch_table(history: list) -> str:
    rows = [
        "| Epoch | Train Loss | Val Loss | Val mIoU | Val Dice |",
        "|------:|----------:|----------:|----------:|----------:|",
    ]
    for h in history:
        rows.append(
            f"| {h['epoch']:>5} "
            f"| {h['train_loss']:.6f} "
            f"| {h['val_loss']:.6f} "
            f"| {h['val_mIoU']:.6f} "
            f"| {h['val_Dice']:.6f} |"
        )
    return "\n".join(rows)


def _convergence(history: list) -> dict:
    if len(history) < 2:
        return {}
    ious = [h["val_mIoU"] for h in history]
    dices = [h["val_Dice"] for h in history]
    gains = [ious[i] - ious[i-1] for i in range(1, len(ious))]
    best  = max(history, key=lambda h: h["val_mIoU"])
    plateau = next(
        (history[i]["epoch"] for i in range(2, len(history))
         if abs(history[i]["val_mIoU"] - history[i-1]["val_mIoU"]) < 0.0005),
        "still improving"
    )
    return {
        "best_epoch":        best["epoch"],
        "best_miou":         best["val_mIoU"],
        "best_dice":         best["val_Dice"],
        "best_val_loss":     best["val_loss"],
        "best_train_loss":   best["train_loss"],
        "max_gain":          max(gains),
        "max_gain_epoch":    gains.index(max(gains)) + 2,
        "avg_gain":          float(np.mean(gains)),
        "plateau_epoch":     plateau,
        "final_miou":        ious[-1],
        "final_dice":        dices[-1],
        "miou_total_gain":   ious[-1] - ious[0],
        "train_loss_min":    min(h["train_loss"] for h in history),
        "train_loss_max":    max(h["train_loss"] for h in history),
        "val_loss_min":      min(h["val_loss"]   for h in history),
        "val_loss_max":      max(h["val_loss"]   for h in history),
    }


def generate_readme(
    all_metrics: dict,
    run_results: list,
    plots: dict,
    report_path: Path,
):
    now      = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    rep_dir  = report_path.parent
    lines    = []
    P = lines.append

    # ─── Title ────────────────────────────────────────────────────
    P("# 🏗️ Drywall Segmentation — Complete Training Report\n")
    P(f"> **Generated**: `{now}`  ")
    P(f"> **GPU**: {GPU}  ")
    P(f"> **OS**: {platform.platform()}  ")
    P(f"> **Python**: {sys.version.split()[0]}  |  "
      f"**PyTorch**: {TORCH_VER}  |  **CUDA**: {CUDA_VER}")

    total_wall = sum(r.get("elapsed", 0) for r in run_results)
    P(f"\n> **Total wall-clock time**: {total_wall/60:.1f} min")

    # ─── Executive Summary ────────────────────────────────────────
    P("\n---\n## 📊 Executive Summary\n")
    P("| Task | Model | Loss fn | Mask Source | Epochs | Test mIoU | Test Dice | Train Time | Infer ms |")
    P("|------|-------|---------|-------------|:------:|:---------:|:---------:|:----------:|:--------:|")
    for task in TASKS:
        tname = task["name"]
        m     = all_metrics.get(tname, {})
        rr    = next((r for r in run_results if r["name"] == tname), {})
        status = "✅" if rr.get("code", 0) == 0 else "❌"
        P(f"| {status} **{tname}** "
          f"| `{m.get('model_id', m.get('model', 'N/A'))}` "
          f"| Dice + wBCE "
          f"| {task['mask_source'][:35]}… "
          f"| {m.get('epochs', 'N/A')} "
          f"| **{m.get('test_mIoU', 0):.4f}** "
          f"| **{m.get('test_Dice', 0):.4f}** "
          f"| {m.get('train_time_min', 0):.1f} min "
          f"| {m.get('avg_infer_ms', 0):.1f} |")

    # ─── Comparison charts ────────────────────────────────────────
    P("\n---\n## 📈 Visual Comparison\n")
    if "bar" in plots:
        P(f"![Bar Comparison]({_rel(plots['bar'], rep_dir)})\n")
    if "combined" in plots:
        P(f"![Combined Overview]({_rel(plots['combined'], rep_dir)})\n")

    # ─── Per-task deep dive ───────────────────────────────────────
    for task in TASKS:
        tname = task["name"]
        emoji = task["emoji"]
        m     = all_metrics.get(tname, {})
        hist  = m.get("history", [])
        rr    = next((r for r in run_results if r["name"] == tname), {})
        conv  = _convergence(hist) if hist else {}
        status = ("✅ Success" if rr.get("code", 0) == 0
                  else f"❌ Exit code {rr.get('code')}")

        P(f"\n---\n## {emoji} Task: {tname}\n")

        # ── Config ──
        P("### ⚙️ Configuration\n")
        P("| Parameter | Value |")
        P("|-----------|-------|")
        P(f"| Run status | `{status}` |")
        P(f"| Wall-clock time | `{rr.get('elapsed', 0)/60:.1f} min` |")
        P(f"| Model | `{m.get('model_id', m.get('model', 'N/A'))}` |")
        P(f"| Text prompt | `{m.get('prompt', 'N/A')}` |")
        P(f"| Epochs | `{m.get('epochs', 'N/A')}` |")
        P(f"| Batch size | `{m.get('batch_size', 'N/A')}` |")
        P(f"| Learning rate | `{m.get('lr', 'N/A')}` |")
        P(f"| Loss function | `Dice + weighted BCE (pos_weight={'10' if tname == 'Tapping' else '5'})` |")
        P(f"| Mixed precision | `FP16 (AMP)` |")
        P(f"| Backbone | `CLIP encoder (frozen)` |")
        P(f"| Device | `{m.get('device', 'N/A')}` |")
        P(f"| Seed | `{m.get('seed', 'N/A')}` |")
        P(f"| Mask source | {task['mask_source']} |")

        # ── Final test results ──
        P("\n### 🎯 Final Test Results\n")
        P("| Metric | Value | Interpretation |")
        P("|--------|-------|----------------|")
        miou = m.get('test_mIoU', 0)
        dice = m.get('test_Dice', 0)
        miou_interp = "Poor (<0.3)" if miou < 0.3 else "Fair (0.3–0.5)" if miou < 0.5 else "Good (0.5–0.7)" if miou < 0.7 else "Excellent (>0.7)"
        dice_interp = "Poor (<0.45)" if dice < 0.45 else "Fair (0.45–0.65)" if dice < 0.65 else "Good (0.65–0.8)" if dice < 0.8 else "Excellent (>0.8)"
        P(f"| **Test mIoU** | **`{miou:.4f}`** | {miou_interp} |")
        P(f"| **Test Dice** | **`{dice:.4f}`** | {dice_interp} |")
        P(f"| Train time (net) | `{m.get('train_time_min', 0):.2f} min` | GPU training only |")
        P(f"| Avg inference | `{m.get('avg_infer_ms', 0):.2f} ms/image` | CLIPSeg single forward pass |")
        P(f"| Throughput | `{1000/max(m.get('avg_infer_ms', 1), 1):.1f} img/s` | at inference |")

        # ── Best epoch ──
        if conv:
            P("\n### 🏆 Best Epoch Summary\n")
            P("| Metric | Best Epoch Value |")
            P("|--------|-----------------|")
            P(f"| Best epoch | `{conv['best_epoch']}` |")
            P(f"| Best val mIoU | `{conv['best_miou']:.6f}` |")
            P(f"| Best val Dice | `{conv['best_dice']:.6f}` |")
            P(f"| Val loss at best | `{conv['best_val_loss']:.6f}` |")
            P(f"| Train loss at best | `{conv['best_train_loss']:.6f}` |")

        # ── Convergence analysis ──
        if conv:
            P("\n### 📉 Convergence Analysis\n")
            P("| Metric | Value |")
            P("|--------|-------|")
            P(f"| Epoch with largest mIoU gain | Epoch `{conv['max_gain_epoch']}` (+`{conv['max_gain']:.4f}`) |")
            P(f"| Average per-epoch mIoU gain | `{conv['avg_gain']:+.4f}` |")
            P(f"| Total mIoU improvement | `{conv['miou_total_gain']:+.4f}` (epoch 1→last) |")
            P(f"| Plateau onset (Δ < 0.0005) | `{conv['plateau_epoch']}` |")
            P(f"| Final val mIoU | `{conv['final_miou']:.6f}` |")
            P(f"| Final val Dice | `{conv['final_dice']:.6f}` |")
            P(f"| Train loss range | `{conv['train_loss_min']:.6f}` → `{conv['train_loss_max']:.6f}` |")
            P(f"| Val loss range | `{conv['val_loss_min']:.6f}` → `{conv['val_loss_max']:.6f}` |")

        # ── Charts ──
        loss_key    = f"{tname}_loss"
        metrics_key = f"{tname}_metrics"
        if loss_key in plots:
            P("\n### 📉 Loss Curves\n")
            P(f"![{tname} Loss Curves]({_rel(plots[loss_key], rep_dir)})\n")
        if metrics_key in plots:
            P("\n### 📈 Validation Metrics Over Epochs\n")
            P(f"![{tname} Metrics]({_rel(plots[metrics_key], rep_dir)})\n")

        # ── Full epoch history ──
        if hist:
            P("\n### 📋 Per-Epoch Training History\n")
            P(_epoch_table(hist))
            P("")

    # ─── Raw JSON dumps ───────────────────────────────────────────
    P("\n---\n## 📄 Raw Metrics JSON\n")
    for task in TASKS:
        tname = task["name"]
        m     = all_metrics.get(tname, {})
        P(f"<details>\n<summary><b>{tname} raw JSON</b></summary>\n")
        P(f"\n```json\n{json.dumps(m, indent=2)}\n```\n")
        P("</details>\n")

    # ─── Footer ───────────────────────────────────────────────────
    P("\n---\n")
    P(f"*Report auto-generated by `main.py` on {now}.*")

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n✅  Report saved → {report_path}")


# ═══════════════════════════════════════════════════════════════════
#  Entry point
# ═══════════════════════════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser(
        description="Sequential training orchestrator + report generator"
    )
    parser.add_argument(
        "--report-only", action="store_true",
        help="Skip training; regenerate REPORT.md from existing JSON files"
    )
    parser.add_argument(
        "--regen_masks", action="store_true",
        help="Force SAM mask regeneration (will be passed to training scripts)"
    )
    args = parser.parse_args()

    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    # ── 1. Training runs ──────────────────────────────────────────
    run_results = []

    if not args.report_only:
        for task in TASKS:
            banner = f"  {task['emoji']}  STARTING: {task['name']}  ({task['script'].name})  "
            print(f"\n{'═'*65}")
            print(banner)
            print(f"{'═'*65}\n")

            extra = []
            if args.regen_masks:
                extra.append("--regen_masks")

            code, elapsed = run_script(task["script"], extra_args=extra)
            run_results.append({
                "name":    task["name"],
                "code":    code,
                "elapsed": elapsed,
            })
            status = "✅  Completed" if code == 0 else f"❌  Failed (exit {code})"
            print(f"\n  {status}  |  wall-clock: {elapsed/60:.1f} min\n")
    else:
        print("[report-only mode] Skipping training …")
        run_results = [{"name": t["name"], "code": 0, "elapsed": 0} for t in TASKS]

    # ── 2. Load metrics ───────────────────────────────────────────
    print("\nLoading metrics files …")
    all_metrics: dict = {}
    for task in TASKS:
        mf = task["metrics_file"]
        if mf.exists():
            with open(mf) as f:
                all_metrics[task["name"]] = json.load(f)
            print(f"  ✓ {task['name']}  ({mf.name})")
        else:
            print(f"  ✗ {task['name']}  NOT FOUND: {mf}")
            all_metrics[task["name"]] = {}

    # ── 3. Generate plots ─────────────────────────────────────────
    print("\nGenerating plots …")
    plots = {}

    for task in TASKS:
        tname = task["name"]
        hist  = all_metrics.get(tname, {}).get("history", [])
        if hist:
            plots[f"{tname}_loss"]    = plot_loss(hist, tname, PLOTS_DIR)
            plots[f"{tname}_metrics"] = plot_metrics(hist, tname, PLOTS_DIR)
            print(f"  ✓ {tname} loss + metrics charts")

    if any(all_metrics.values()):
        plots["combined"] = plot_combined(all_metrics, PLOTS_DIR)
        plots["bar"]      = plot_bar_comparison(all_metrics, PLOTS_DIR)
        print("  ✓ Combined overview  +  bar comparison")

    # ── 4. README ─────────────────────────────────────────────────
    print("\nWriting REPORT.md …")
    generate_readme(all_metrics, run_results, plots, REPORT_OUT)

    # ── Summary ───────────────────────────────────────────────────
    total = sum(r.get("elapsed", 0) for r in run_results)
    print(f"\n{'═'*65}")
    print(f"  ALL DONE  |  total wall-clock: {total/60:.1f} min")
    for rr in run_results:
        m    = all_metrics.get(rr["name"], {})
        miou = m.get("test_mIoU", float("nan"))
        dice = m.get("test_Dice",  float("nan"))
        stat = "✅" if rr["code"] == 0 else "❌"
        print(f"  {stat}  {rr['name']:10s}  mIoU={miou:.4f}  Dice={dice:.4f}")
    print(f"{'═'*65}\n")


if __name__ == "__main__":
    main()
