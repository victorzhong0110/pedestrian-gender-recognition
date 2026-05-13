"""
用已保存的模型权重重新评估，补充 mA、AUC-ROC、per-class accuracy 等指标。
参考蔡磊等人论文中的评估协议。

用法:
    KMP_DUPLICATE_LIB_OK=TRUE python3 scripts/evaluate_models.py
"""

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    roc_curve,
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from dataset import GenderDataset, get_eval_transforms
from model import GenderClassifier

plt.rcParams["font.family"] = "Arial Unicode MS"
plt.rcParams["axes.unicode_minus"] = False

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"
FIG_DIR = BASE_DIR / "figures"

EXPERIMENTS = [
    {
        "name": "market1501_resnet18",
        "label": "Market-1501 + ResNet-18",
        "arch": "resnet18",
        "csv": "market1501_gender_labels.csv",
        "split_filter": "query",
    },
    {
        "name": "market1501_resnet50",
        "label": "Market-1501 + ResNet-50",
        "arch": "resnet50",
        "csv": "market1501_gender_labels.csv",
        "split_filter": "query",
    },
    {
        "name": "peta_resnet18",
        "label": "PETA + ResNet-18",
        "arch": "resnet18",
        "csv": "peta_gender_labels.csv",
        "split_filter": None,
    },
    {
        "name": "peta_resnet50",
        "label": "PETA + ResNet-50",
        "arch": "resnet50",
        "csv": "peta_gender_labels.csv",
        "split_filter": None,
    },
]

COLORS = ["#2196F3", "#FF5722", "#4CAF50", "#9C27B0"]


def get_peta_test_indices(n_total: int, seed: int = 42) -> list[int]:
    """复现 PETA 80/20 划分，返回测试集索引。"""
    generator = torch.Generator().manual_seed(seed)
    n_train = int(0.8 * n_total)
    n_test = n_total - n_train
    from torch.utils.data import random_split
    _, test_indices = random_split(range(n_total), [n_train, n_test], generator=generator)
    return list(test_indices)


@torch.no_grad()
def evaluate_full(model, loader, device):
    """完整评估：收集预测概率和硬预测。"""
    model.eval()
    all_probs = []
    all_preds = []
    all_labels = []

    for images, labels in loader:
        images = images.to(device)
        outputs = model(images)
        probs = F.softmax(outputs, dim=1)

        all_probs.extend(probs.cpu().numpy())
        _, predicted = outputs.max(1)
        all_preds.extend(predicted.cpu().tolist())
        all_labels.extend(labels.tolist())

    all_probs = np.array(all_probs)
    return all_labels, all_preds, all_probs


def compute_metrics(labels, preds, probs):
    """计算全部评估指标，包括 mA 和 AUC-ROC。"""
    cm = confusion_matrix(labels, preds)
    tn, fp, fn, tp = cm.ravel()

    female_acc = tn / (tn + fp) if (tn + fp) > 0 else 0
    male_acc = tp / (tp + fn) if (tp + fn) > 0 else 0
    mA = (female_acc + male_acc) / 2

    overall_acc = accuracy_score(labels, preds)
    prec = precision_score(labels, preds, average="binary", zero_division=0)
    rec = recall_score(labels, preds, average="binary", zero_division=0)
    f1 = f1_score(labels, preds, average="binary", zero_division=0)

    male_probs = probs[:, 1]
    auc = roc_auc_score(labels, male_probs)

    fpr, tpr, thresholds = roc_curve(labels, male_probs)

    return {
        "accuracy": overall_acc,
        "mA": mA,
        "female_accuracy": female_acc,
        "male_accuracy": male_acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "auc_roc": auc,
        "confusion_matrix": cm.tolist(),
        "roc_curve": {"fpr": fpr.tolist(), "tpr": tpr.tolist()},
    }


def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"设备: {device}")
    eval_tf = get_eval_transforms(224)

    all_results = {}

    for exp in EXPERIMENTS:
        name = exp["name"]
        model_path = OUTPUT_DIR / f"{name}_best.pth"

        if not model_path.exists():
            print(f"跳过 {name}: 模型文件不存在")
            continue

        print(f"\n{'='*60}")
        print(f"评估: {exp['label']}")
        print(f"{'='*60}")

        model = GenderClassifier(arch=exp["arch"], pretrained=False).to(device)
        model.load_state_dict(torch.load(model_path, weights_only=True, map_location=device))

        csv_path = str(DATA_DIR / exp["csv"])

        if exp["split_filter"]:
            test_ds = GenderDataset(csv_path, transform=eval_tf, split_filter=exp["split_filter"])
        else:
            from PIL import Image
            full_ds = GenderDataset(csv_path, transform=None)
            test_indices = get_peta_test_indices(len(full_ds))

            class _TestSubset(torch.utils.data.Dataset):
                def __init__(self, dataset, indices, transform):
                    self.dataset = dataset
                    self.indices = indices
                    self.transform = transform

                def __len__(self):
                    return len(self.indices)

                def __getitem__(self, idx):
                    real_idx = self.indices[idx]
                    rel_path, label = self.dataset.samples[real_idx]
                    img = Image.open(self.dataset.data_dir / rel_path).convert("RGB")
                    if self.transform:
                        img = self.transform(img)
                    return img, label

            test_ds = _TestSubset(full_ds, test_indices, eval_tf)

        loader = DataLoader(test_ds, batch_size=64, shuffle=False, num_workers=0)
        print(f"测试集: {len(test_ds)} 张图像")

        labels, preds, probs = evaluate_full(model, loader, device)
        metrics = compute_metrics(labels, preds, probs)
        all_results[name] = {"label": exp["label"], "metrics": metrics}

        print(f"\n  Accuracy:        {metrics['accuracy']:.4f}")
        print(f"  mA:              {metrics['mA']:.4f}")
        print(f"  Female Accuracy: {metrics['female_accuracy']:.4f}")
        print(f"  Male Accuracy:   {metrics['male_accuracy']:.4f}")
        print(f"  Precision:       {metrics['precision']:.4f}")
        print(f"  Recall:          {metrics['recall']:.4f}")
        print(f"  F1:              {metrics['f1']:.4f}")
        print(f"  AUC-ROC:         {metrics['auc_roc']:.4f}")
        print(f"\n  分类报告:")
        print(classification_report(labels, preds, target_names=["Female", "Male"]))

    result_path = OUTPUT_DIR / "full_evaluation_results.json"
    serializable = {}
    for k, v in all_results.items():
        m = v["metrics"].copy()
        m.pop("roc_curve", None)
        serializable[k] = {"label": v["label"], "metrics": m}
    with open(result_path, "w") as f:
        json.dump(serializable, f, indent=2, ensure_ascii=False)
    print(f"\n完整评估结果已保存: {result_path}")

    plot_roc_curves(all_results)
    plot_mA_comparison(all_results)
    print_summary_table(all_results)


def plot_roc_curves(results):
    """绘制 ROC 曲线对比图。"""
    fig, ax = plt.subplots(figsize=(8, 7))

    for i, (name, data) in enumerate(results.items()):
        roc = data["metrics"]["roc_curve"]
        auc = data["metrics"]["auc_roc"]
        label = f"{data['label']} (AUC={auc:.4f})"
        ax.plot(roc["fpr"], roc["tpr"], color=COLORS[i], label=label, linewidth=2)

    ax.plot([0, 1], [0, 1], "k--", alpha=0.3, label="随机猜测")
    ax.set_xlabel("假阳性率 (FPR)", fontsize=12)
    ax.set_ylabel("真阳性率 (TPR)", fontsize=12)
    ax.set_title("ROC 曲线对比", fontsize=14, fontweight="bold")
    ax.legend(fontsize=9, loc="lower right")
    ax.grid(True, alpha=0.3)
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([-0.02, 1.02])

    plt.tight_layout()
    plt.savefig(FIG_DIR / "roc_curves.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("已保存: roc_curves.png")


def plot_mA_comparison(results):
    """mA 与 Accuracy 对比柱状图。"""
    fig, ax = plt.subplots(figsize=(12, 6))

    labels_list = [data["label"] for data in results.values()]
    acc_vals = [data["metrics"]["accuracy"] * 100 for data in results.values()]
    mA_vals = [data["metrics"]["mA"] * 100 for data in results.values()]
    female_vals = [data["metrics"]["female_accuracy"] * 100 for data in results.values()]
    male_vals = [data["metrics"]["male_accuracy"] * 100 for data in results.values()]

    x = np.arange(len(labels_list))
    w = 0.2

    bars1 = ax.bar(x - 1.5 * w, acc_vals, w, label="Accuracy", color="#2196F3")
    bars2 = ax.bar(x - 0.5 * w, mA_vals, w, label="mA", color="#FF5722")
    bars3 = ax.bar(x + 0.5 * w, female_vals, w, label="Female Acc", color="#E91E63")
    bars4 = ax.bar(x + 1.5 * w, male_vals, w, label="Male Acc", color="#3F51B5")

    for bars in [bars1, bars2, bars3, bars4]:
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.2,
                    f"{bar.get_height():.1f}", ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(labels_list, fontsize=9)
    ax.set_ylabel("百分比 (%)", fontsize=11)
    ax.set_title("Accuracy vs mA vs Per-class Accuracy", fontsize=14, fontweight="bold")
    ax.set_ylim(85, 97)
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "mA_comparison.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("已保存: mA_comparison.png")


def print_summary_table(results):
    """打印完整指标汇总表。"""
    print(f"\n{'='*90}")
    print("完整评估指标汇总（对标参考文献评估协议）")
    print(f"{'='*90}")
    print(f"{'实验':<28} {'Acc':>7} {'mA':>7} {'F-Acc':>7} {'M-Acc':>7} "
          f"{'Prec':>7} {'Rec':>7} {'F1':>7} {'AUC':>7}")
    print("-" * 90)

    for name, data in results.items():
        m = data["metrics"]
        print(f"{data['label']:<28} "
              f"{m['accuracy']:>6.4f} {m['mA']:>6.4f} "
              f"{m['female_accuracy']:>6.4f} {m['male_accuracy']:>6.4f} "
              f"{m['precision']:>6.4f} {m['recall']:>6.4f} "
              f"{m['f1']:>6.4f} {m['auc_roc']:>6.4f}")

    print(f"{'='*90}")
    print("\n指标说明:")
    print("  Acc    = Overall Accuracy (总体准确率)")
    print("  mA     = mean Accuracy (各类别准确率平均值，PAR 标准指标 [2])")
    print("  F-Acc  = Female Accuracy (女性类别准确率)")
    print("  M-Acc  = Male Accuracy (男性类别准确率)")
    print("  Prec   = Precision (精确率，以男性为正类)")
    print("  Rec    = Recall (召回率，以男性为正类)")
    print("  F1     = F1-Score")
    print("  AUC    = AUC-ROC (ROC 曲线下面积)")


if __name__ == "__main__":
    main()
