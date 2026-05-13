"""
数据集分析与可视化脚本
分析 PETA 和 Market-1501 数据集的统计特征，生成报告所需的图表。

用法:
    KMP_DUPLICATE_LIB_OK=TRUE python3 scripts/analyze_datasets.py
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
from pathlib import Path
from PIL import Image
from scipy.io import loadmat
from collections import Counter

matplotlib.rcParams["font.sans-serif"] = ["Arial Unicode MS", "SimHei", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
FIG_DIR = BASE_DIR / "figures"
FIG_DIR.mkdir(exist_ok=True)

PETA_DIR = DATA_DIR / "PETA"
MARKET_DIR = DATA_DIR / "Market-1501"


# ─────────────────────────────────────────────
# PETA 数据集分析
# ─────────────────────────────────────────────

def analyze_peta():
    print("=" * 60)
    print("PETA 数据集分析")
    print("=" * 60)

    mat_path = PETA_DIR / "PETA.mat"
    if not mat_path.exists():
        mat_candidates = list(PETA_DIR.glob("*.mat"))
        if mat_candidates:
            mat_path = mat_candidates[0]
        else:
            print(f"[跳过] 未找到 PETA .mat 文件: {PETA_DIR}")
            return None

    print(f"加载标注文件: {mat_path}")
    mat = loadmat(str(mat_path), squeeze_me=True)

    print("\n.mat 文件键名:", list(mat.keys()))

    peta_data = mat.get("peta", mat.get("PETA", None))
    if peta_data is None:
        for k, v in mat.items():
            if not k.startswith("_") and hasattr(v, "shape"):
                print(f"  {k}: shape={v.shape}, dtype={v.dtype}")
        print("[提示] 请根据上述信息调整解析逻辑")
        return None

    if hasattr(peta_data, "dtype") and peta_data.dtype.names:
        print("结构体字段:", peta_data.dtype.names)

    labels = None
    img_names = None
    attr_names = None

    if isinstance(peta_data, np.ndarray):
        if peta_data.ndim == 2 and peta_data.shape[1] > 10:
            labels = peta_data
            print(f"标签矩阵形状: {labels.shape}")
        elif hasattr(peta_data, "dtype") and peta_data.dtype.names:
            for name in peta_data.dtype.names:
                field = peta_data[name]
                if hasattr(field, "item"):
                    field = field.item()
                print(f"  字段 '{name}': type={type(field)}, shape={getattr(field, 'shape', 'N/A')}")

    if "f" in mat:
        labels = mat["f"]
    if "label" in mat:
        labels = mat["label"]

    if labels is not None:
        n_images, n_attrs = labels.shape
        print(f"\n图像总数: {n_images}")
        print(f"属性总数: {n_attrs}")

        gender_idx = None
        if attr_names is not None:
            for i, name in enumerate(attr_names):
                name_str = str(name).strip().lower()
                if "male" in name_str or "gender" in name_str:
                    gender_idx = i
                    print(f"性别属性索引: {i} ('{name}')")
                    break

        if gender_idx is None:
            print("\n尝试自动检测性别属性...")
            for i in range(min(n_attrs, 70)):
                pos_ratio = np.mean(labels[:, i])
                if 0.3 < pos_ratio < 0.7:
                    print(f"  属性 {i}: 正样本比例 = {pos_ratio:.3f} (可能是性别)")

        train_size = 9500
        val_size = 1900
        test_size = 7600

        print(f"\n标准划分:")
        print(f"  训练集: {train_size} 张")
        print(f"  验证集: {val_size} 张")
        print(f"  测试集: {test_size} 张")
        print(f"  总计: {train_size + val_size + test_size} 张")

        return {
            "name": "PETA",
            "n_images": n_images,
            "n_attrs": n_attrs,
            "labels": labels,
            "train_size": train_size,
            "val_size": val_size,
            "test_size": test_size,
        }

    return None


def analyze_peta_images():
    """分析 PETA 图像分辨率分布"""
    img_dir = PETA_DIR / "images"
    if not img_dir.exists():
        img_dirs = [d for d in PETA_DIR.iterdir() if d.is_dir() and not d.name.startswith(".")]
        if img_dirs:
            img_dir = img_dirs[0]
        else:
            print("[跳过] 未找到 PETA 图像目录")
            return None

    print(f"\n扫描图像目录: {img_dir}")
    widths, heights = [], []
    extensions = Counter()

    img_files = sorted(img_dir.rglob("*"))
    img_files = [f for f in img_files if f.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp", ".tif")]

    sample_count = min(len(img_files), 2000)
    sampled = img_files[:sample_count] if len(img_files) <= 2000 else np.random.default_rng(42).choice(img_files, 2000, replace=False).tolist()

    for f in sampled:
        try:
            with Image.open(f) as img:
                w, h = img.size
                widths.append(w)
                heights.append(h)
                extensions[f.suffix.lower()] += 1
        except Exception:
            continue

    if widths:
        print(f"  扫描图像数: {len(widths)}")
        print(f"  宽度范围: {min(widths)} ~ {max(widths)} px")
        print(f"  高度范围: {min(heights)} ~ {max(heights)} px")
        print(f"  平均分辨率: {np.mean(widths):.0f} x {np.mean(heights):.0f}")
        print(f"  图像格式: {dict(extensions)}")
        return {"widths": widths, "heights": heights}

    return None


# ─────────────────────────────────────────────
# Market-1501 数据集分析
# ─────────────────────────────────────────────

def analyze_market1501():
    print("\n" + "=" * 60)
    print("Market-1501 数据集分析")
    print("=" * 60)

    train_dir = MARKET_DIR / "bounding_box_train"
    test_dir = MARKET_DIR / "bounding_box_test"
    query_dir = MARKET_DIR / "query"

    if not train_dir.exists():
        sub = [d for d in MARKET_DIR.iterdir() if d.is_dir()]
        if sub:
            print(f"Market-1501 子目录: {[d.name for d in sub]}")
        else:
            print(f"[跳过] 未找到 Market-1501 目录: {MARKET_DIR}")
            return None

    train_files = list(train_dir.glob("*.jpg")) if train_dir.exists() else []
    test_files = list(test_dir.glob("*.jpg")) if test_dir.exists() else []
    query_files = list(query_dir.glob("*.jpg")) if query_dir.exists() else []

    print(f"\n训练集图像: {len(train_files)}")
    print(f"测试集图像: {len(test_files)}")
    print(f"查询集图像: {len(query_files)}")
    print(f"总计: {len(train_files) + len(test_files) + len(query_files)}")

    def extract_ids(file_list):
        ids = set()
        for f in file_list:
            pid = f.name.split("_")[0]
            if pid != "-1" and pid != "0000":
                ids.add(pid)
        return ids

    train_ids = extract_ids(train_files)
    test_ids = extract_ids(test_files)
    print(f"训练集身份数: {len(train_ids)}")
    print(f"测试集身份数: {len(test_ids)}")

    widths, heights = [], []
    sample_files = train_files[:500] + test_files[:500]
    for f in sample_files:
        try:
            with Image.open(f) as img:
                w, h = img.size
                widths.append(w)
                heights.append(h)
        except Exception:
            continue

    if widths:
        print(f"\n图像分辨率:")
        print(f"  宽度范围: {min(widths)} ~ {max(widths)} px")
        print(f"  高度范围: {min(heights)} ~ {max(heights)} px")
        print(f"  典型分辨率: {Counter(zip(widths, heights)).most_common(3)}")

    attr_path = MARKET_DIR / "market_attribute.mat"
    gender_stats = None

    if attr_path.exists():
        print(f"\n加载属性标注: {attr_path}")
        mat = loadmat(str(attr_path), squeeze_me=True)
        print("  .mat 键名:", list(mat.keys()))

        market_attr = mat.get("market_attribute", None)
        if market_attr is not None and hasattr(market_attr, "dtype") and market_attr.dtype.names:
            print("  结构体字段:", market_attr.dtype.names)

            for subset_name in ["train", "test"]:
                if subset_name in market_attr.dtype.names:
                    subset = market_attr[subset_name].item()
                    if hasattr(subset, "dtype") and subset.dtype.names:
                        print(f"\n  {subset_name} 属性字段: {subset.dtype.names}")
                        if "gender" in subset.dtype.names:
                            gender = subset["gender"].item()
                            if hasattr(gender, "flatten"):
                                gender = gender.flatten()
                            male_count = np.sum(gender == 1)
                            female_count = np.sum(gender == 2)
                            total = len(gender)
                            print(f"    性别分布: 男性={male_count} ({male_count/total*100:.1f}%), "
                                  f"女性={female_count} ({female_count/total*100:.1f}%)")
                            if subset_name == "train":
                                gender_stats = {"male": male_count, "female": female_count}
    else:
        print(f"\n[提示] 未找到属性标注文件: {attr_path}")
        print("  请从 https://github.com/vana77/Market-1501_Attribute 下载 market_attribute.mat")

    return {
        "name": "Market-1501",
        "train_images": len(train_files),
        "test_images": len(test_files),
        "query_images": len(query_files),
        "train_ids": len(train_ids),
        "test_ids": len(test_ids),
        "widths": widths,
        "heights": heights,
        "gender_stats": gender_stats,
    }


# ─────────────────────────────────────────────
# 可视化
# ─────────────────────────────────────────────

def plot_gender_distribution(peta_info, market_info):
    """绘制两个数据集的性别分布对比图"""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # PETA
    if peta_info and peta_info.get("labels") is not None:
        labels = peta_info["labels"]
        # 性别属性通常是第一个或靠前的属性，需要根据实际数据调整
        # 这里用占位数据，实际运行时会替换
        ax = axes[0]
        ax.set_title("PETA 数据集 - 性别分布", fontsize=14, fontweight="bold")
        ax.text(0.5, 0.5, "需根据实际属性索引\n调整性别列", ha="center", va="center",
                fontsize=12, transform=ax.transAxes)
    else:
        axes[0].text(0.5, 0.5, "PETA 数据未加载", ha="center", va="center",
                     fontsize=12, transform=axes[0].transAxes)
        axes[0].set_title("PETA 数据集 - 性别分布", fontsize=14, fontweight="bold")

    # Market-1501
    if market_info and market_info.get("gender_stats"):
        stats = market_info["gender_stats"]
        labels_m = ["男性 (Male)", "女性 (Female)"]
        values = [stats["male"], stats["female"]]
        colors = ["#4A90D9", "#E8575A"]
        bars = axes[1].bar(labels_m, values, color=colors, edgecolor="white", linewidth=1.5)
        for bar, val in zip(bars, values):
            total = sum(values)
            axes[1].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + total * 0.01,
                         f"{val}\n({val/total*100:.1f}%)", ha="center", va="bottom", fontsize=11)
        axes[1].set_title("Market-1501 - 性别分布", fontsize=14, fontweight="bold")
        axes[1].set_ylabel("身份数量")
    else:
        axes[1].text(0.5, 0.5, "Market-1501 属性数据未加载", ha="center", va="center",
                     fontsize=12, transform=axes[1].transAxes)
        axes[1].set_title("Market-1501 - 性别分布", fontsize=14, fontweight="bold")

    plt.tight_layout()
    path = FIG_DIR / "gender_distribution.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    print(f"[保存] {path}")
    plt.close()


def plot_resolution_distribution(peta_res, market_info):
    """绘制图像分辨率分布"""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    if peta_res:
        axes[0].scatter(peta_res["widths"], peta_res["heights"], alpha=0.3, s=10, c="#4A90D9")
        axes[0].set_xlabel("宽度 (px)")
        axes[0].set_ylabel("高度 (px)")
        axes[0].set_title("PETA - 图像分辨率分布", fontsize=14, fontweight="bold")
    else:
        axes[0].text(0.5, 0.5, "PETA 图像未扫描", ha="center", va="center",
                     fontsize=12, transform=axes[0].transAxes)
        axes[0].set_title("PETA - 图像分辨率分布", fontsize=14, fontweight="bold")

    if market_info and market_info.get("widths"):
        axes[1].scatter(market_info["widths"], market_info["heights"], alpha=0.3, s=10, c="#E8575A")
        axes[1].set_xlabel("宽度 (px)")
        axes[1].set_ylabel("高度 (px)")
        axes[1].set_title("Market-1501 - 图像分辨率分布", fontsize=14, fontweight="bold")
    else:
        axes[1].text(0.5, 0.5, "Market-1501 图像未扫描", ha="center", va="center",
                     fontsize=12, transform=axes[1].transAxes)
        axes[1].set_title("Market-1501 - 图像分辨率分布", fontsize=14, fontweight="bold")

    plt.tight_layout()
    path = FIG_DIR / "resolution_distribution.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    print(f"[保存] {path}")
    plt.close()


def plot_dataset_comparison(peta_info, market_info):
    """绘制两个数据集的规模对比表"""
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.axis("off")

    data = [
        ["数据集", "PETA", "Market-1501"],
        ["图像总数", "19,000", f"{market_info['train_images'] + market_info['test_images'] + market_info['query_images']:,}" if market_info else "N/A"],
        ["身份数", "8,705", f"{market_info['train_ids'] + market_info['test_ids']:,}" if market_info else "N/A"],
        ["属性数", "65 (61二值+4多类)", "27"],
        ["训练集", "9,500", f"{market_info['train_images']:,}" if market_info else "N/A"],
        ["测试集", "7,600", f"{market_info['test_images']:,}" if market_info else "N/A"],
        ["摄像头数", "多源 (10个数据集)", "6"],
        ["分辨率", "17×39 ~ 169×365", "64×128 (主要)"],
        ["来源", "多数据集融合", "清华大学超市"],
    ]

    table = ax.table(
        cellText=data,
        cellLoc="center",
        loc="center",
        colWidths=[0.3, 0.35, 0.35],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1, 1.6)

    for j in range(3):
        table[0, j].set_facecolor("#4A90D9")
        table[0, j].set_text_props(color="white", fontweight="bold")

    for i in range(1, len(data)):
        for j in range(3):
            table[i, j].set_facecolor("#F5F5F5" if i % 2 == 0 else "white")

    ax.set_title("PETA 与 Market-1501 数据集对比", fontsize=16, fontweight="bold", pad=20)

    path = FIG_DIR / "dataset_comparison.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    print(f"[保存] {path}")
    plt.close()


def plot_sample_images(dataset_name, img_dir, n_rows=2, n_cols=5):
    """展示部分样本图像"""
    if not img_dir.exists():
        print(f"[跳过] 样本图像展示: {img_dir} 不存在")
        return

    img_files = sorted(img_dir.rglob("*"))
    img_files = [f for f in img_files if f.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp")]

    if not img_files:
        print(f"[跳过] {img_dir} 中未找到图像")
        return

    rng = np.random.default_rng(42)
    n_total = n_rows * n_cols
    indices = rng.choice(len(img_files), min(n_total, len(img_files)), replace=False)
    selected = [img_files[i] for i in sorted(indices)]

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 2, n_rows * 3))
    fig.suptitle(f"{dataset_name} - 样本图像展示", fontsize=16, fontweight="bold")

    for i, ax in enumerate(axes.flat):
        if i < len(selected):
            img = Image.open(selected[i])
            ax.imshow(img)
            ax.set_title(f"{img.size[0]}×{img.size[1]}", fontsize=9)
        ax.axis("off")

    plt.tight_layout()
    path = FIG_DIR / f"sample_images_{dataset_name.lower().replace('-', '_')}.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    print(f"[保存] {path}")
    plt.close()


def plot_train_test_split():
    """绘制训练/测试集划分饼图"""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # PETA
    sizes_peta = [9500, 1900, 7600]
    labels_peta = [f"训练集\n{sizes_peta[0]:,}", f"验证集\n{sizes_peta[1]:,}", f"测试集\n{sizes_peta[2]:,}"]
    colors_peta = ["#4A90D9", "#F5A623", "#E8575A"]
    axes[0].pie(sizes_peta, labels=labels_peta, colors=colors_peta,
                autopct="%1.1f%%", startangle=90, textprops={"fontsize": 11})
    axes[0].set_title("PETA - 数据划分", fontsize=14, fontweight="bold")

    # Market-1501
    sizes_market = [12936, 19732, 3368]
    labels_market = [f"训练集\n{sizes_market[0]:,}", f"Gallery\n{sizes_market[1]:,}", f"Query\n{sizes_market[2]:,}"]
    colors_market = ["#4A90D9", "#F5A623", "#E8575A"]
    axes[1].pie(sizes_market, labels=labels_market, colors=colors_market,
                autopct="%1.1f%%", startangle=90, textprops={"fontsize": 11})
    axes[1].set_title("Market-1501 - 数据划分", fontsize=14, fontweight="bold")

    plt.tight_layout()
    path = FIG_DIR / "train_test_split.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    print(f"[保存] {path}")
    plt.close()


# ─────────────────────────────────────────────
# 主流程
# ─────────────────────────────────────────────

def main():
    print("大数据综合实践 - 数据集分析与可视化")
    print(f"项目目录: {BASE_DIR}")
    print(f"数据目录: {DATA_DIR}")
    print(f"图表目录: {FIG_DIR}")
    print()

    peta_info = analyze_peta()
    peta_res = analyze_peta_images()
    market_info = analyze_market1501()

    print("\n" + "=" * 60)
    print("生成可视化图表")
    print("=" * 60)

    plot_dataset_comparison(peta_info, market_info)
    plot_train_test_split()
    plot_gender_distribution(peta_info, market_info)
    plot_resolution_distribution(peta_res, market_info)

    peta_img_dir = PETA_DIR / "images"
    if not peta_img_dir.exists():
        candidates = [d for d in PETA_DIR.iterdir() if d.is_dir() and not d.name.startswith(".")]
        if candidates:
            peta_img_dir = candidates[0]
    plot_sample_images("PETA", peta_img_dir)

    market_train_dir = MARKET_DIR / "bounding_box_train"
    plot_sample_images("Market-1501", market_train_dir)

    print("\n" + "=" * 60)
    print("分析完成！图表已保存到 figures/ 目录")
    print("=" * 60)
    print("\n生成的图表:")
    for f in sorted(FIG_DIR.glob("*.png")):
        print(f"  {f.name}")


if __name__ == "__main__":
    main()
