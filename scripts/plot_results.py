"""
生成实验结果可视化图表。
用法: KMP_DUPLICATE_LIB_OK=TRUE python3 scripts/plot_results.py
"""

import json
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.family"] = "Arial Unicode MS"
plt.rcParams["axes.unicode_minus"] = False

BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE_DIR / "outputs"
FIG_DIR = BASE_DIR / "figures"
FIG_DIR.mkdir(exist_ok=True)

EXPERIMENTS = [
    ("market1501_resnet18", "Market-1501 + ResNet-18"),
    ("market1501_resnet50", "Market-1501 + ResNet-50"),
    ("peta_resnet18", "PETA + ResNet-18"),
    ("peta_resnet50", "PETA + ResNet-50"),
]

COLORS = ["#2196F3", "#FF5722", "#4CAF50", "#9C27B0"]


def load_results(name: str) -> dict:
    with open(OUTPUT_DIR / f"{name}_results.json") as f:
        return json.load(f)


def load_history(name: str) -> dict:
    history = {"epoch": [], "train_loss": [], "train_acc": [], "test_loss": [], "test_acc": []}
    with open(OUTPUT_DIR / f"{name}_history.csv") as f:
        reader = csv.DictReader(f)
        for row in reader:
            for k in history:
                history[k].append(float(row[k]))
    return history


def plot_training_curves():
    """训练曲线对比图（损失+准确率）"""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    for i, (name, label) in enumerate(EXPERIMENTS):
        h = load_history(name)
        epochs = h["epoch"]
        color = COLORS[i]

        axes[0][0].plot(epochs, h["train_loss"], color=color, label=label, linewidth=1.5)
        axes[0][1].plot(epochs, h["test_loss"], color=color, label=label, linewidth=1.5)
        axes[1][0].plot(epochs, h["train_acc"], color=color, label=label, linewidth=1.5)
        axes[1][1].plot(epochs, h["test_acc"], color=color, label=label, linewidth=1.5)

    titles = ["训练损失", "测试损失", "训练准确率", "测试准确率"]
    ylabels = ["Loss", "Loss", "Accuracy", "Accuracy"]
    for idx, ax in enumerate(axes.flat):
        ax.set_title(titles[idx], fontsize=13, fontweight="bold")
        ax.set_xlabel("Epoch", fontsize=11)
        ax.set_ylabel(ylabels[idx], fontsize=11)
        ax.legend(fontsize=8, loc="best")
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "training_curves.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("已保存: training_curves.png")


def plot_accuracy_comparison():
    """准确率对比柱状图"""
    fig, ax = plt.subplots(figsize=(10, 6))

    labels = [label for _, label in EXPERIMENTS]
    accuracies = []
    for name, _ in EXPERIMENTS:
        r = load_results(name)
        accuracies.append(r["best_accuracy"] * 100)

    x = np.arange(len(labels))
    bars = ax.bar(x, accuracies, color=COLORS, width=0.5, edgecolor="white", linewidth=1.5)

    for bar, acc in zip(bars, accuracies):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                f"{acc:.2f}%", ha="center", va="bottom", fontsize=12, fontweight="bold")

    ax.set_ylabel("测试准确率 (%)", fontsize=12)
    ax.set_title("四组实验测试准确率对比", fontsize=14, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylim(85, 95)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "accuracy_comparison.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("已保存: accuracy_comparison.png")


def plot_confusion_matrices():
    """混淆矩阵热力图"""
    fig, axes = plt.subplots(1, 4, figsize=(20, 4.5))

    for i, (name, label) in enumerate(EXPERIMENTS):
        r = load_results(name)
        cm = np.array(r["final_metrics"]["confusion_matrix"])

        ax = axes[i]
        im = ax.imshow(cm, cmap="Blues", aspect="auto")

        for row in range(2):
            for col in range(2):
                color = "white" if cm[row][col] > cm.max() * 0.6 else "black"
                ax.text(col, row, str(cm[row][col]), ha="center", va="center",
                        fontsize=14, fontweight="bold", color=color)

        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Female", "Male"], fontsize=10)
        ax.set_yticklabels(["Female", "Male"], fontsize=10)
        ax.set_xlabel("预测标签", fontsize=10)
        if i == 0:
            ax.set_ylabel("真实标签", fontsize=10)
        ax.set_title(label, fontsize=11, fontweight="bold")

    plt.tight_layout()
    plt.savefig(FIG_DIR / "confusion_matrices.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("已保存: confusion_matrices.png")


def plot_metrics_radar():
    """各项指标雷达图"""
    metrics_names = ["Accuracy", "Precision", "Recall", "F1"]

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(projection="polar"))

    angles = np.linspace(0, 2 * np.pi, len(metrics_names), endpoint=False).tolist()
    angles += angles[:1]

    for i, (name, label) in enumerate(EXPERIMENTS):
        r = load_results(name)
        m = r["final_metrics"]
        values = [m["accuracy"], m["precision"], m["recall"], m["f1"]]
        values += values[:1]

        ax.plot(angles, values, "o-", color=COLORS[i], label=label, linewidth=2, markersize=6)
        ax.fill(angles, values, color=COLORS[i], alpha=0.1)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(metrics_names, fontsize=12)
    ax.set_ylim(0.82, 0.96)
    ax.set_title("四组实验性能指标雷达图", fontsize=14, fontweight="bold", pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1), fontsize=9)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "metrics_radar.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("已保存: metrics_radar.png")


def plot_resnet_comparison():
    """ResNet-18 vs ResNet-50 对比"""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for idx, dataset in enumerate(["market1501", "peta"]):
        ds_name = "Market-1501" if dataset == "market1501" else "PETA"
        ax = axes[idx]

        r18 = load_results(f"{dataset}_resnet18")["final_metrics"]
        r50 = load_results(f"{dataset}_resnet50")["final_metrics"]

        metrics = ["accuracy", "precision", "recall", "f1"]
        labels = ["Accuracy", "Precision", "Recall", "F1"]
        x = np.arange(len(metrics))
        w = 0.3

        v18 = [r18[m] * 100 for m in metrics]
        v50 = [r50[m] * 100 for m in metrics]

        bars1 = ax.bar(x - w / 2, v18, w, label="ResNet-18", color="#2196F3", edgecolor="white")
        bars2 = ax.bar(x + w / 2, v50, w, label="ResNet-50", color="#FF5722", edgecolor="white")

        for bars in [bars1, bars2]:
            for bar in bars:
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.2,
                        f"{bar.get_height():.1f}", ha="center", va="bottom", fontsize=9)

        ax.set_title(f"{ds_name} 数据集", fontsize=13, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=10)
        ax.set_ylabel("百分比 (%)", fontsize=11)
        ax.set_ylim(85, 96)
        ax.legend(fontsize=10)
        ax.grid(axis="y", alpha=0.3)

    plt.suptitle("ResNet-18 vs ResNet-50 性能对比", fontsize=15, fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "resnet_comparison.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("已保存: resnet_comparison.png")


def print_summary():
    """打印实验结果汇总"""
    print("\n" + "=" * 70)
    print("实验结果汇总")
    print("=" * 70)
    print(f"{'实验':<28} {'Acc':>8} {'Prec':>8} {'Recall':>8} {'F1':>8}")
    print("-" * 70)

    for name, label in EXPERIMENTS:
        r = load_results(name)
        m = r["final_metrics"]
        print(f"{label:<28} {m['accuracy']:>7.4f} {m['precision']:>7.4f} "
              f"{m['recall']:>7.4f} {m['f1']:>7.4f}")

    print("=" * 70)


if __name__ == "__main__":
    plot_training_curves()
    plot_accuracy_comparison()
    plot_confusion_matrices()
    plot_metrics_radar()
    plot_resnet_comparison()
    print_summary()
