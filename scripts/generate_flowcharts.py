"""
生成全部 11 张科研级流程图，风格参考 Nature 期刊。
每个步骤带有可视化体现，不仅仅是方框。

用法: python3 scripts/generate_flowcharts.py
"""

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
from matplotlib.offsetbox import OffsetImage, AnnotationBbox, TextArea
import matplotlib.patheffects as pe
import numpy as np
from pathlib import Path
from PIL import Image

# ── 全局设置 ──────────────────────────────────────────

BASE_DIR = Path(__file__).resolve().parent.parent
FIG_DIR = BASE_DIR / "figures"
FIG_DIR.mkdir(exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial Unicode MS", "PingFang HK", "Heiti TC",
                         "STHeiti", "Arial", "Helvetica", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "figure.dpi": 200,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.15,
})

# ── 配色 ──────────────────────────────────────────────

C = {
    "blue_light":  "#DBEAFE",
    "blue_mid":    "#93C5FD",
    "blue_dark":   "#2563EB",
    "blue_border": "#3B82F6",
    "orange_light":"#FFF3E0",
    "orange_mid":  "#FFB74D",
    "orange_dark": "#E65100",
    "green_light": "#E8F5E9",
    "green_mid":   "#81C784",
    "green_dark":  "#2E7D32",
    "red_light":   "#FFEBEE",
    "red_mid":     "#EF9A9A",
    "red_dark":    "#C62828",
    "purple_light":"#F3E5F5",
    "purple_mid":  "#CE93D8",
    "purple_dark": "#7B1FA2",
    "gray_light":  "#F5F5F5",
    "gray_mid":    "#BDBDBD",
    "gray_dark":   "#424242",
    "yellow_light":"#FFFDE7",
    "yellow_mid":  "#FFF176",
    "white":       "#FFFFFF",
    "black":       "#212121",
}


# ── 辅助函数 ──────────────────────────────────────────

def add_box(ax, x, y, w, h, text, fc="#DBEAFE", ec="#3B82F6",
            fontsize=8, fontweight="normal", text_color="#212121",
            alpha=1.0, lw=1.2, rounded=True, zorder=2):
    """绘制带圆角的方框和居中文字"""
    if rounded:
        box = FancyBboxPatch(
            (x - w/2, y - h/2), w, h,
            boxstyle="round,pad=0.02",
            facecolor=fc, edgecolor=ec, linewidth=lw,
            alpha=alpha, zorder=zorder,
        )
    else:
        box = Rectangle(
            (x - w/2, y - h/2), w, h,
            facecolor=fc, edgecolor=ec, linewidth=lw,
            alpha=alpha, zorder=zorder,
        )
    ax.add_patch(box)
    ax.text(x, y, text, ha="center", va="center",
            fontsize=fontsize, fontweight=fontweight,
            color=text_color, zorder=zorder + 1,
            linespacing=1.4)
    return box


def add_arrow(ax, x1, y1, x2, y2, color="#424242", lw=1.2,
              style="-|>", zorder=1):
    """绘制箭头"""
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(arrowstyle=style, color=color, lw=lw),
        zorder=zorder,
    )


def add_dashed_rect(ax, x, y, w, h, label="", ec="#3B82F6",
                    fontsize=7, label_pos="top"):
    """绘制虚线区域框"""
    rect = Rectangle(
        (x, y), w, h,
        fill=False, edgecolor=ec, linewidth=1.2,
        linestyle="--", zorder=0,
    )
    ax.add_patch(rect)
    if label:
        ly = y + h + 0.02 if label_pos == "top" else y - 0.02
        va = "bottom" if label_pos == "top" else "top"
        ax.text(x + w/2, ly, label, ha="center", va=va,
                fontsize=fontsize, color=ec, fontweight="bold")


def add_image_box(ax, img_path, x, y, zoom=0.08):
    """在指定位置嵌入图片"""
    try:
        img = Image.open(img_path)
        img.thumbnail((300, 300))
        arr = np.array(img)
        im = OffsetImage(arr, zoom=zoom)
        ab = AnnotationBbox(im, (x, y), frameon=True,
                           bboxprops=dict(edgecolor="#BDBDBD",
                                         linewidth=0.8,
                                         facecolor="white"))
        ax.add_artist(ab)
    except Exception:
        add_box(ax, x, y, 0.12, 0.08, "[img]", fc=C["gray_light"],
                ec=C["gray_mid"])


def add_title(ax, title, fontsize=11):
    """在图顶部添加标题"""
    ax.set_title(title, fontsize=fontsize, fontweight="bold",
                 color=C["black"], pad=12)


def make_axes(figsize=(10, 5)):
    """创建干净的画布"""
    fig, ax = plt.subplots(figsize=figsize)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig.patch.set_facecolor("white")
    return fig, ax


def save_fig(fig, name):
    """保存图片"""
    path = FIG_DIR / name
    fig.savefig(path, facecolor="white", edgecolor="none")
    plt.close(fig)
    print(f"  ✓ {name}")


# ── 图 2-7: 数据预处理流程 ────────────────────────────

def gen_preprocessing_pipeline():
    fig, ax = make_axes((12, 5.5))
    add_title(ax, "图 2-7  数据预处理流程")

    # ── 左侧：原始数据 ──
    add_box(ax, 0.07, 0.72, 0.11, 0.06, "原始数据集",
            fc=C["gray_light"], ec=C["gray_dark"], fontsize=8, fontweight="bold")
    # 示意图片
    add_image_box(ax, FIG_DIR / "peta_sample_images.png", 0.07, 0.55, zoom=0.06)
    ax.text(0.07, 0.43, "行人图像\n(多尺寸)", ha="center", va="top",
            fontsize=6.5, color=C["gray_dark"])

    # ── 步骤1：Resize ──
    add_arrow(ax, 0.135, 0.72, 0.17, 0.72)
    add_box(ax, 0.22, 0.72, 0.09, 0.06, "Resize\n256×256",
            fc=C["blue_light"], ec=C["blue_border"], fontsize=7.5)
    # resize示意
    rects_data = [(0.19, 0.57, 0.025, 0.04), (0.205, 0.56, 0.03, 0.05),
                  (0.225, 0.555, 0.035, 0.055)]
    for rx, ry, rw, rh in rects_data:
        ax.add_patch(Rectangle((rx, ry), rw, rh, fill=False,
                               edgecolor=C["blue_mid"], linewidth=0.8))
    ax.text(0.22, 0.50, "统一尺寸", ha="center", va="top",
            fontsize=6.5, color=C["blue_dark"])

    # ── 步骤2：数据增强 ──
    add_arrow(ax, 0.27, 0.72, 0.32, 0.72)

    # 数据增强虚线框
    add_dashed_rect(ax, 0.31, 0.35, 0.35, 0.48,
                    label="数据增强（训练阶段）", ec=C["orange_dark"])

    aug_items = [
        ("1. RandomCrop 224×224", 0.85),
        ("2. RandomHorizontalFlip (p=0.5)", 0.76),
        ("3. ColorJitter (亮度±0.2,\n    对比度±0.2, 饱和度±0.2)", 0.65),
        ("4. RandomErasing (p=0.2,\n    随机擦除 7%~20%)", 0.53),
    ]
    for txt, yy in aug_items:
        add_box(ax, 0.485, yy, 0.29, 0.065, txt,
                fc=C["orange_light"], ec=C["orange_mid"],
                fontsize=7, fontweight="normal")

    # 增强示意图标
    symbols = ["✂", "↔", "◐", "▨"]
    for sym, (_, yy) in zip(symbols, aug_items):
        ax.text(0.325, yy, sym, ha="center", va="center",
                fontsize=12, color=C["orange_dark"])

    # ── 步骤3：归一化 ──
    add_arrow(ax, 0.66, 0.65, 0.71, 0.65)

    add_box(ax, 0.78, 0.72, 0.12, 0.06, "归一化",
            fc=C["green_light"], ec=C["green_mid"],
            fontsize=8, fontweight="bold")
    norm_text = ("ImageNet 统计量\nμ=[0.485, 0.456, 0.406]\n"
                 "σ=[0.229, 0.224, 0.225]")
    add_box(ax, 0.78, 0.57, 0.14, 0.08, norm_text,
            fc=C["white"], ec=C["green_mid"],
            fontsize=6.5)

    # 正态分布曲线示意
    xs = np.linspace(0.72, 0.84, 50)
    ys = 0.44 + 0.06 * np.exp(-((xs - 0.78)**2) / (2 * 0.015**2))
    ax.plot(xs, ys, color=C["green_dark"], lw=1.5, zorder=3)
    ax.text(0.78, 0.40, "标准正态分布", ha="center", fontsize=6,
            color=C["green_dark"])

    # ── 输出 ──
    add_arrow(ax, 0.84, 0.72, 0.89, 0.72)
    add_box(ax, 0.94, 0.72, 0.09, 0.06, "输出张量\n[3, 224, 224]",
            fc=C["purple_light"], ec=C["purple_mid"],
            fontsize=7.5, fontweight="bold")
    # 3D张量示意
    for i in range(3):
        offset = i * 0.012
        ax.add_patch(Rectangle((0.91 + offset, 0.53 - offset),
                               0.04, 0.04,
                               facecolor=["#EF9A9A", "#81C784", "#64B5F6"][i],
                               edgecolor=C["gray_dark"], linewidth=0.5,
                               alpha=0.6, zorder=3-i))
    ax.text(0.94, 0.46, "R / G / B 通道", ha="center", fontsize=6,
            color=C["purple_dark"])

    # 底部注释
    ax.text(0.5, 0.27, "测试阶段：仅 Resize 224×224 + 归一化，不做随机增强",
            ha="center", fontsize=7.5, color=C["gray_dark"],
            style="italic",
            bbox=dict(boxstyle="round,pad=0.3", fc=C["yellow_light"],
                      ec=C["yellow_mid"], lw=0.8))

    save_fig(fig, "preprocessing_pipeline.png")


# ── 图 3-1: 系统总体架构 ────────────────────────────────

def gen_system_architecture():
    fig, ax = make_axes((12, 4.5))
    add_title(ax, "图 3-1  系统总体架构")

    y_main = 0.50
    stages = [
        ("输入图像", 0.06, C["gray_light"], C["gray_dark"],
         "行人图像\n任意尺寸"),
        ("预处理模块", 0.22, C["blue_light"], C["blue_border"],
         "Resize + 增强\n+ 归一化"),
        ("ResNet骨干网络", 0.42, C["orange_light"], C["orange_mid"],
         "Conv1→Layer1→\nLayer2→Layer3→\nLayer4"),
        ("分类头", 0.62, C["green_light"], C["green_mid"],
         "AdaptiveAvgPool\n→ FC(d, 2)\n→ Softmax"),
        ("输出", 0.82, C["purple_light"], C["purple_mid"],
         "性别：男/女\n置信度：0~1"),
    ]

    for label, x, fc, ec, detail in stages:
        add_box(ax, x, y_main + 0.15, 0.13, 0.06, label,
                fc=fc, ec=ec, fontsize=8, fontweight="bold")
        add_box(ax, x, y_main - 0.02, 0.13, 0.10, detail,
                fc=C["white"], ec=ec, fontsize=7)

    # 图标示意 (文字替代emoji避免字体缺失)
    ax.text(0.06, y_main - 0.19, "[IMG]", fontsize=7, ha="center", va="center",
            color=C["gray_mid"], style="italic",
            bbox=dict(boxstyle="round,pad=0.2", fc=C["gray_light"],
                      ec=C["gray_mid"], lw=0.5))
    ax.text(0.22, y_main - 0.19, "[PRE]", fontsize=7, ha="center", va="center",
            color=C["blue_dark"], style="italic",
            bbox=dict(boxstyle="round,pad=0.2", fc=C["blue_light"],
                      ec=C["blue_border"], lw=0.5))

    # ResNet：层叠网络
    for i in range(4):
        ax.add_patch(Rectangle((0.38 + i*0.02, y_main - 0.28 + i*0.01),
                               0.03, 0.06,
                               facecolor=C["orange_light"],
                               edgecolor=C["orange_mid"],
                               linewidth=0.6, alpha=0.7))

    # 分类头：漏斗
    ax.plot([0.58, 0.62, 0.66], [y_main - 0.17, y_main - 0.24, y_main - 0.17],
            color=C["green_dark"], lw=1.5)

    # 输出：男女图标
    ax.text(0.80, y_main - 0.20, "♂", fontsize=16, ha="center",
            va="center", color=C["blue_dark"])
    ax.text(0.84, y_main - 0.20, "♀", fontsize=16, ha="center",
            va="center", color=C["red_dark"])

    # 箭头
    for i in range(len(stages) - 1):
        x1 = stages[i][1] + 0.07
        x2 = stages[i+1][1] - 0.07
        add_arrow(ax, x1, y_main + 0.15, x2, y_main + 0.15,
                  color=C["gray_dark"], lw=1.5)

    # 反向传播标注
    ax.annotate(
        "", xy=(0.22, y_main + 0.30), xytext=(0.62, y_main + 0.30),
        arrowprops=dict(arrowstyle="<-", color=C["red_dark"],
                        lw=1.2, linestyle="--"),
    )
    ax.text(0.42, y_main + 0.34, "反向传播（训练阶段）",
            ha="center", fontsize=7, color=C["red_dark"])

    # 损失函数
    loss_text = "加权交叉熵损失 L\nw_female=1.164\nw_male=0.876"
    add_box(ax, 0.42, y_main + 0.38, 0.16, 0.09, loss_text,
            fc=C["red_light"], ec=C["red_mid"], fontsize=7,
            fontweight="bold", text_color=C["red_dark"])

    save_fig(fig, "system_architecture.png")


# ── 图 3-2: ResNet 残差块结构对比 ──────────────────────

def gen_resnet_block():
    fig, ax = make_axes((9, 6))
    add_title(ax, "图 3-2  ResNet 残差块结构对比")

    # ── BasicBlock (左) ──
    bx = 0.25
    add_dashed_rect(ax, 0.05, 0.05, 0.38, 0.85,
                    label="BasicBlock（2层卷积，参数量较少）",
                    ec=C["blue_dark"])

    layers_basic = [
        ("输入 x", 0.85, C["gray_light"], C["gray_dark"]),
        ("3×3 Conv, 64→64", 0.73, C["blue_light"], C["blue_border"]),
        ("BatchNorm", 0.63, C["blue_light"], C["blue_border"]),
        ("ReLU", 0.53, C["orange_light"], C["orange_mid"]),
        ("3×3 Conv, 64→64", 0.43, C["blue_light"], C["blue_border"]),
        ("BatchNorm", 0.33, C["green_light"], C["green_mid"]),
    ]
    for label, yy, fc, ec in layers_basic:
        add_box(ax, bx, yy, 0.18, 0.055, label, fc=fc, ec=ec, fontsize=7)

    for i in range(len(layers_basic) - 1):
        add_arrow(ax, bx, layers_basic[i][1] - 0.03,
                  bx, layers_basic[i+1][1] + 0.03)

    # 恒等映射
    ax.annotate(
        "", xy=(bx + 0.12, 0.26), xytext=(bx + 0.12, 0.85),
        arrowprops=dict(arrowstyle="-|>", color=C["gray_dark"],
                        lw=1.0, linestyle="--"),
    )
    ax.text(bx + 0.15, 0.58, "恒等映射\n(跳跃连接)",
            fontsize=6, color=C["gray_dark"], ha="left", va="center")

    # ⊕ 和 ReLU
    ax.text(bx, 0.23, "⊕", fontsize=14, ha="center", va="center",
            fontweight="bold", color=C["green_dark"],
            bbox=dict(boxstyle="circle,pad=0.15", fc=C["green_light"],
                      ec=C["green_mid"], lw=1))
    add_arrow(ax, bx, 0.30, bx, 0.265)
    add_box(ax, bx, 0.14, 0.12, 0.045, "ReLU",
            fc=C["orange_light"], ec=C["orange_mid"], fontsize=7)
    add_arrow(ax, bx, 0.20, bx, 0.165)

    ax.text(bx, 0.07, "输出", ha="center", fontsize=7,
            color=C["gray_dark"], fontweight="bold")
    add_arrow(ax, bx, 0.115, bx, 0.085)

    # ── Bottleneck (右) ──
    nx = 0.73
    add_dashed_rect(ax, 0.53, 0.05, 0.42, 0.85,
                    label="Bottleneck（3层卷积，1×1降维/升维）",
                    ec=C["orange_dark"])

    layers_neck = [
        ("输入 x", 0.85, C["gray_light"], C["gray_dark"]),
        ("1×1 Conv, 256→64（降维）", 0.74, C["purple_light"], C["purple_mid"]),
        ("BatchNorm + ReLU", 0.65, C["blue_light"], C["blue_border"]),
        ("3×3 Conv, 64→64（特征提取）", 0.56, C["blue_light"], C["blue_border"]),
        ("BatchNorm + ReLU", 0.47, C["blue_light"], C["blue_border"]),
        ("1×1 Conv, 64→256（升维）", 0.38, C["purple_light"], C["purple_mid"]),
        ("BatchNorm", 0.29, C["green_light"], C["green_mid"]),
    ]
    for label, yy, fc, ec in layers_neck:
        add_box(ax, nx, yy, 0.22, 0.055, label, fc=fc, ec=ec, fontsize=7)

    for i in range(len(layers_neck) - 1):
        add_arrow(ax, nx, layers_neck[i][1] - 0.03,
                  nx, layers_neck[i+1][1] + 0.03)

    # 恒等映射
    ax.annotate(
        "", xy=(nx + 0.14, 0.22), xytext=(nx + 0.14, 0.85),
        arrowprops=dict(arrowstyle="-|>", color=C["gray_dark"],
                        lw=1.0, linestyle="--"),
    )
    ax.text(nx + 0.16, 0.55, "恒等映射",
            fontsize=6, color=C["gray_dark"], ha="left")

    # ⊕ 和 ReLU
    ax.text(nx, 0.20, "⊕", fontsize=14, ha="center", va="center",
            fontweight="bold", color=C["green_dark"],
            bbox=dict(boxstyle="circle,pad=0.15", fc=C["green_light"],
                      ec=C["green_mid"], lw=1))
    add_arrow(ax, nx, 0.265, nx, 0.24)

    add_box(ax, nx, 0.12, 0.12, 0.045, "ReLU",
            fc=C["orange_light"], ec=C["orange_mid"], fontsize=7)
    add_arrow(ax, nx, 0.175, nx, 0.145)

    ax.text(nx, 0.07, "输出", ha="center", fontsize=7,
            color=C["gray_dark"], fontweight="bold")
    add_arrow(ax, nx, 0.095, nx, 0.08)

    save_fig(fig, "resnet_block.png")


# ── 图 3-3: 迁移学习流程 ──────────────────────────────

def gen_transfer_learning():
    fig, ax = make_axes((12, 5.5))
    add_title(ax, "图 3-3  迁移学习流程")

    # ── 阶段一：预训练 ──
    add_dashed_rect(ax, 0.02, 0.18, 0.40, 0.70,
                    label="阶段一：预训练", ec=C["blue_dark"])

    add_box(ax, 0.10, 0.68, 0.12, 0.06, "ImageNet-1K",
            fc=C["blue_light"], ec=C["blue_border"], fontsize=8, fontweight="bold")
    ax.text(0.10, 0.60, "128万张图像\n1000个类别", ha="center",
            fontsize=6.5, color=C["blue_dark"])

    add_arrow(ax, 0.16, 0.68, 0.20, 0.68)

    add_box(ax, 0.27, 0.68, 0.12, 0.06, "ResNet",
            fc=C["orange_light"], ec=C["orange_mid"], fontsize=8, fontweight="bold")
    ax.text(0.27, 0.60, "完整网络\n从零训练", ha="center",
            fontsize=6.5, color=C["orange_dark"])

    # 层叠方块表示网络
    for i in range(5):
        ax.add_patch(Rectangle((0.24 + i*0.012, 0.45 - i*0.008),
                               0.02, 0.08,
                               facecolor=C["orange_light"],
                               edgecolor=C["orange_mid"],
                               linewidth=0.5, alpha=0.8))

    add_arrow(ax, 0.33, 0.68, 0.37, 0.68)
    add_box(ax, 0.40, 0.68, 0.06, 0.06, "FC(d,\n1000)",
            fc=C["gray_light"], ec=C["gray_dark"], fontsize=7)
    ax.text(0.40, 0.58, "1000类分类\nSoftmax", ha="center",
            fontsize=6.5, color=C["gray_dark"])

    # ── 迁移箭头 ──
    ax.annotate(
        "迁移权重", xy=(0.55, 0.55), xytext=(0.43, 0.45),
        fontsize=8, fontweight="bold", color=C["green_dark"],
        arrowprops=dict(arrowstyle="-|>", color=C["green_dark"],
                        lw=2, connectionstyle="arc3,rad=-0.2"),
        ha="center",
    )

    # ── 阶段二：微调 ──
    add_dashed_rect(ax, 0.48, 0.18, 0.48, 0.70,
                    label="阶段二：微调", ec=C["red_dark"])

    add_box(ax, 0.58, 0.68, 0.14, 0.06, "保留骨干网络",
            fc=C["blue_light"], ec=C["blue_border"], fontsize=8, fontweight="bold")
    ax.text(0.58, 0.58, "加载预训练权重",
            ha="center", fontsize=6.5, color=C["blue_dark"])

    # 锁定图标
    ax.text(0.52, 0.68, "[锁]", fontsize=7, ha="center", va="center",
            color=C["blue_dark"])

    add_arrow(ax, 0.65, 0.68, 0.69, 0.68)

    add_box(ax, 0.78, 0.68, 0.14, 0.06, "替换分类头",
            fc=C["red_light"], ec=C["red_mid"], fontsize=8, fontweight="bold")
    ax.text(0.78, 0.58, "FC(d, 2)\n二分类", ha="center",
            fontsize=6.5, color=C["red_dark"])

    # 下方：全模型微调
    add_arrow(ax, 0.68, 0.52, 0.68, 0.42)
    add_box(ax, 0.68, 0.36, 0.14, 0.06, "全模型微调",
            fc=C["green_light"], ec=C["green_mid"], fontsize=8, fontweight="bold")

    add_arrow(ax, 0.68, 0.30, 0.68, 0.24)
    add_box(ax, 0.68, 0.22, 0.20, 0.05,
            "PETA / Market-1501",
            fc=C["purple_light"], ec=C["purple_mid"], fontsize=7.5)

    # 超参数标注
    hp_text = ("ResNet-18: FC(512,2)\n"
               "ResNet-50: FC(2048,2)")
    ax.text(0.90, 0.50, hp_text, fontsize=6.5, color=C["gray_dark"],
            va="center",
            bbox=dict(boxstyle="round,pad=0.3", fc=C["yellow_light"],
                      ec=C["yellow_mid"], lw=0.6))

    save_fig(fig, "transfer_learning.png")


# ── 图 3-4: 模型训练流程 ──────────────────────────────

def gen_training_pipeline():
    fig, ax = make_axes((11, 7))
    add_title(ax, "图 3-4  模型训练流程")

    cx = 0.38  # 主流程居中

    # 主流程
    steps = [
        ("加载一个 batch 训练数据\n(batch_size=32)",
         0.90, C["blue_light"], C["blue_border"]),
        ("数据增强: RandomCrop + Flip\n+ ColorJitter + RandomErasing",
         0.80, C["orange_light"], C["orange_mid"]),
        ("前向传播: model(images) → logits",
         0.70, C["green_light"], C["green_mid"]),
        ("计算加权交叉熵损失:\nL = -Σw_k · log(softmax)",
         0.59, C["red_light"], C["red_mid"]),
        ("反向传播: loss.backward()",
         0.49, C["purple_light"], C["purple_mid"]),
        ("参数更新: optimizer.step()",
         0.39, C["blue_light"], C["blue_border"]),
    ]

    for label, yy, fc, ec in steps:
        add_box(ax, cx, yy, 0.32, 0.065, label, fc=fc, ec=ec, fontsize=7.5)

    for i in range(len(steps) - 1):
        add_arrow(ax, cx, steps[i][1] - 0.035,
                  cx, steps[i+1][1] + 0.035)

    # 判断: batch完成?
    dy = 0.28
    ax.add_patch(plt.Polygon(
        [[cx, dy + 0.04], [cx + 0.09, dy],
         [cx, dy - 0.04], [cx - 0.09, dy]],
        facecolor=C["yellow_light"], edgecolor=C["orange_dark"],
        linewidth=1.2, zorder=3,
    ))
    ax.text(cx, dy, "当前 epoch\n所有 batch 完成?",
            ha="center", va="center", fontsize=6.5, zorder=4)
    add_arrow(ax, cx, steps[-1][1] - 0.035, cx, dy + 0.04)

    # 否 → 返回顶部
    ax.text(cx - 0.12, dy, "否", fontsize=7, color=C["red_dark"],
            fontweight="bold")
    ax.annotate(
        "", xy=(cx - 0.20, 0.90), xytext=(cx - 0.20, dy),
        arrowprops=dict(arrowstyle="-|>", color=C["gray_dark"], lw=1),
    )
    ax.plot([cx - 0.20, cx - 0.09], [dy, dy], color=C["gray_dark"], lw=1)
    ax.plot([cx - 0.20, cx - 0.17], [0.90, 0.90], color=C["gray_dark"], lw=1)

    # 是 → epoch判断
    ax.text(cx + 0.10, dy - 0.01, "是", fontsize=7, color=C["green_dark"],
            fontweight="bold")
    add_arrow(ax, cx + 0.09, dy, cx + 0.22, dy)

    # epoch < 30?
    ey = dy
    ex = 0.72
    ax.add_patch(plt.Polygon(
        [[ex, ey + 0.04], [ex + 0.08, ey],
         [ex, ey - 0.04], [ex - 0.08, ey]],
        facecolor=C["yellow_light"], edgecolor=C["orange_dark"],
        linewidth=1.2, zorder=3,
    ))
    ax.text(ex, ey, "epoch < 30?",
            ha="center", va="center", fontsize=7, zorder=4)

    # 是 → 返回
    ax.text(ex + 0.02, ey + 0.05, "是", fontsize=7, color=C["green_dark"],
            fontweight="bold")
    ax.annotate(
        "", xy=(ex, 0.90), xytext=(ex, ey + 0.04),
        arrowprops=dict(arrowstyle="-|>", color=C["gray_dark"], lw=1),
    )
    ax.plot([ex, cx + 0.16], [0.90, 0.90], color=C["gray_dark"], lw=1)

    # 否 → 结束
    ax.text(ex + 0.09, ey - 0.01, "否", fontsize=7, color=C["red_dark"],
            fontweight="bold")
    add_arrow(ax, ex + 0.08, ey, ex + 0.18, ey)
    add_box(ax, ex + 0.24, ey, 0.10, 0.05,
            "训练结束\n输出最优模型",
            fc=C["green_light"], ec=C["green_dark"], fontsize=7,
            fontweight="bold")

    # ── 右侧标注 ──
    right_notes = [
        ("更新学习率:\nscheduler.step()", 0.80, C["blue_light"], C["blue_border"]),
        ("验证评估:\n计算 Accuracy, mA, F1", 0.68, C["green_light"], C["green_mid"]),
        ("当前 mA > 历史最优?\n保存 best_model.pth", 0.55, C["purple_light"], C["purple_mid"]),
    ]
    for label, yy, fc, ec in right_notes:
        add_box(ax, 0.75, yy, 0.18, 0.065, label, fc=fc, ec=ec, fontsize=6.5)
        add_arrow(ax, cx + 0.16, yy, 0.75 - 0.09, yy,
                  color=C["gray_mid"], lw=0.8, style="->")

    # 左侧超参数
    hp = ("超参数配置:\n"
          "• lr=0.001, wd=1e-4\n"
          "• Adam 优化器\n"
          "• CosineAnnealing\n"
          "  (T_max=30)")
    ax.text(0.03, 0.55, hp, fontsize=6.5, color=C["gray_dark"],
            va="center",
            bbox=dict(boxstyle="round,pad=0.4", fc=C["gray_light"],
                      ec=C["gray_mid"], lw=0.6))

    save_fig(fig, "training_pipeline.png")


# ── 图 6-1: 轻量化优化效果对比 ──────────────────────────

def gen_optimization_comparison():
    fig, ax = plt.subplots(figsize=(9, 5))
    add_title(ax, "图 6-1  轻量化优化效果对比")

    categories = ["原始 FP32", "FP16 半精度", "L1 剪枝 30%"]
    sizes = [42.7, 21.4, 42.7]
    accs = [91.76, 91.74, 91.53]

    x = np.arange(len(categories))
    width = 0.32

    bars1 = ax.bar(x - width/2, sizes, width, label="模型大小 (MB)",
                   color=C["blue_mid"], edgecolor=C["blue_dark"],
                   linewidth=0.8, zorder=3)
    ax2 = ax.twinx()
    bars2 = ax2.bar(x + width/2, accs, width, label="准确率 (%)",
                    color=C["red_mid"], edgecolor=C["red_dark"],
                    linewidth=0.8, zorder=3)

    # 数值标注
    for bar, val in zip(bars1, sizes):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.8,
                f"{val}", ha="center", fontsize=8, fontweight="bold",
                color=C["blue_dark"])

    delta_labels = ["", "(−0.02%)", "(−0.24%)"]
    for bar, val, dl in zip(bars2, accs, delta_labels):
        label_text = f"{val}%"
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.15,
                 label_text, ha="center", fontsize=8, fontweight="bold",
                 color=C["red_dark"])
        if dl:
            ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() - 0.6,
                     dl, ha="center", fontsize=6.5, color=C["red_dark"])

    ax.set_ylabel("模型大小 (MB)", fontsize=9, color=C["blue_dark"])
    ax2.set_ylabel("准确率 (%)", fontsize=9, color=C["red_dark"])
    ax.set_xticks(x)
    ax.set_xticklabels(categories, fontsize=9)
    ax.set_ylim(0, 65)
    ax2.set_ylim(90, 93)

    ax.spines["top"].set_visible(False)
    ax2.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # 注释
    ax.text(2, 55, "精简化，文件大小不变\n有效参数70%",
            ha="center", fontsize=7, color=C["gray_dark"],
            bbox=dict(boxstyle="round,pad=0.3", fc=C["yellow_light"],
                      ec=C["yellow_mid"], lw=0.6))

    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2,
              loc="upper left", fontsize=8, frameon=False)

    ax.grid(axis="y", alpha=0.3, zorder=0)
    fig.tight_layout()
    save_fig(fig, "optimization_comparison.png")


# ── 图 6-2: 模型部署流程 ──────────────────────────────

def gen_deployment_pipeline():
    fig, ax = make_axes((11, 4.5))
    add_title(ax, "图 6-2  模型部署流程")

    y = 0.55
    steps_deploy = [
        ("PyTorch 训练模型", 0.08, C["orange_light"], C["orange_mid"],
         ".pth\nbest_model_peta_\nresnet18.pth\n(42.7 MB)"),
        ("torch.onnx.export()", 0.28, C["blue_light"], C["blue_border"],
         "opset_version=13\ndynamo=False"),
        ("ONNX 模型文件", 0.48, C["green_light"], C["green_mid"],
         ".onnx\nGenderClassifier.onnx\n(42.7 MB, IR version 7)"),
        ("放入 Android 项目", 0.68, C["purple_light"], C["purple_mid"],
         "app/src/main/assets/\nGenderClassifier.onnx"),
        ("Gradle 构建 APK", 0.88, C["red_light"], C["red_mid"],
         "行人性别识别.apk\n(167 MB)"),
    ]

    for label, x, fc, ec, detail in steps_deploy:
        add_box(ax, x, y + 0.15, 0.15, 0.06, label,
                fc=fc, ec=ec, fontsize=7.5, fontweight="bold")
        add_box(ax, x, y - 0.08, 0.16, 0.12, detail,
                fc=C["white"], ec=ec, fontsize=6.5)

    # 步骤编号
    for i, (_, x, _, _, _) in enumerate(steps_deploy, 1):
        ax.text(x, y + 0.30, f"Step {i}", fontsize=7, ha="center", va="center",
                color=C["gray_dark"], fontweight="bold",
                bbox=dict(boxstyle="circle,pad=0.2", fc=C["gray_light"],
                          ec=C["gray_mid"], lw=0.6))

    # 箭头
    for i in range(len(steps_deploy) - 1):
        x1 = steps_deploy[i][1] + 0.08
        x2 = steps_deploy[i+1][1] - 0.08
        add_arrow(ax, x1, y + 0.15, x2, y + 0.15,
                  color=C["gray_dark"], lw=1.5)

    # 底部注释
    ax.text(0.50, 0.08,
            "相册选择图片 → ONNX Runtime 预处理 → 推理 → 显示结果",
            ha="center", fontsize=8, color=C["gray_dark"],
            bbox=dict(boxstyle="round,pad=0.3", fc=C["blue_light"],
                      ec=C["blue_border"], lw=0.8))

    save_fig(fig, "deployment_pipeline.png")


# ── 图 6-5: Android 手机端推理流程 ────────────────────

def gen_android_inference_flow():
    fig, ax = make_axes((12, 5.5))
    add_title(ax, "图 6-5  Android 手机端推理流程")

    # ── 推理主流程 ──
    add_dashed_rect(ax, 0.03, 0.28, 0.92, 0.38,
                    label="推理主流程（每次识别）", ec=C["blue_dark"])

    infer_steps = [
        ("用户选择图片", 0.10, C["gray_light"], C["gray_dark"]),
        ("Bitmap 加载\n224×224", 0.25, C["blue_light"], C["blue_border"]),
        ("RGB 像素提取\nNCHW排列", 0.40, C["orange_light"], C["orange_mid"]),
        ("ONNX Runtime\n推理", 0.55, C["green_light"], C["green_mid"]),
        ("Softmax\n后处理", 0.70, C["purple_light"], C["purple_mid"]),
        ("显示结果:\n性别 + 置信度", 0.85, C["red_light"], C["red_mid"]),
    ]

    y_infer = 0.47
    for label, x, fc, ec in infer_steps:
        add_box(ax, x, y_infer, 0.12, 0.08, label, fc=fc, ec=ec, fontsize=7)

    for i in range(len(infer_steps) - 1):
        add_arrow(ax, infer_steps[i][1] + 0.06, y_infer,
                  infer_steps[i+1][1] - 0.06, y_infer,
                  color=C["gray_dark"])

    # 数据类型标注
    dtypes = [
        "用户相册", "Bitmap →\nfloat[1,3,224,224]",
        "float[…]", "float[1,2]",
        '"男性"/"女性"\n+ 置信度'
    ]
    for dt, (_, x, _, _) in zip(dtypes, infer_steps[1:]):
        ax.text(x - 0.02, 0.33, dt, fontsize=5.5, color=C["gray_dark"],
                ha="center", va="top")

    # ── 模型加载流程 ──
    add_dashed_rect(ax, 0.03, 0.72, 0.92, 0.20,
                    label="模型加载流程（仅 App 首次启动）", ec=C["green_dark"])

    load_steps = [
        ("assets/\nGenderClassifier.onnx", 0.15, C["gray_light"], C["gray_dark"]),
        ("复制到 filesDir/", 0.35, C["blue_light"], C["blue_border"]),
        ("OrtEnvironment\n创建推理环境", 0.55, C["green_light"], C["green_mid"]),
        ("createSession(filePath)\n创建推理会话", 0.77, C["green_light"], C["green_mid"]),
    ]

    y_load = 0.82
    for label, x, fc, ec in load_steps:
        add_box(ax, x, y_load, 0.16, 0.07, label, fc=fc, ec=ec, fontsize=6.5)

    for i in range(len(load_steps) - 1):
        add_arrow(ax, load_steps[i][1] + 0.08, y_load,
                  load_steps[i+1][1] - 0.08, y_load,
                  color=C["gray_dark"])

    # 注释
    ax.text(0.35, 0.73, "APK内置模型 42.7 MB\n避免运行时下载", fontsize=6,
            ha="center", color=C["gray_dark"])

    ax.text(0.77, 0.73, "文件路径加载方式\n兼容 ONNX Runtime Android SDK",
            fontsize=5.5, ha="center", color=C["gray_dark"])

    # 底部设备信息
    ax.text(0.5, 0.18,
            "Xiaomi 23117RK66C · Android 16 · arm64-v8a · ONNX Runtime CPU",
            ha="center", fontsize=7.5, color=C["gray_dark"],
            bbox=dict(boxstyle="round,pad=0.3", fc=C["gray_light"],
                      ec=C["gray_mid"], lw=0.6))

    save_fig(fig, "android_inference_flow.png")


# ── 图 6-6: 手机端实测结果 ──────────────────────────────

def gen_realworld_test_results():
    fig, ax = plt.subplots(figsize=(8, 5))
    add_title(ax, "图 6-6  手机端实测结果")

    ax.text(0.5, 1.02,
            "Xiaomi 23117RK66C, Android 16, arm64-v8a, ONNX Runtime CPU",
            ha="center", va="bottom", fontsize=7.5, color=C["gray_dark"],
            transform=ax.transAxes)

    labels = ["测试图 1\n(室外行走)", "测试图 2\n(侧面站立)", "测试图 3\n(复杂背景)"]
    confs = [66.9, 65.7, 77.4]
    latencies = [58, 64, 57]

    x = np.arange(len(labels))
    width = 0.32

    bars1 = ax.bar(x - width/2, confs, width, label="置信度 (%)",
                   color=C["blue_mid"], edgecolor=C["blue_dark"],
                   linewidth=0.8, zorder=3)
    ax2 = ax.twinx()
    bars2 = ax2.bar(x + width/2, latencies, width, label="推理耗时 (ms)",
                    color=C["red_mid"], edgecolor=C["red_dark"],
                    linewidth=0.8, zorder=3)

    for bar, val in zip(bars1, confs):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                f"{val}%", ha="center", fontsize=9, fontweight="bold",
                color=C["blue_dark"])

    for bar, val in zip(bars2, latencies):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                 f"{val} ms", ha="center", fontsize=9, fontweight="bold",
                 color=C["red_dark"])

    ax.set_ylabel("置信度 (%)", fontsize=9, color=C["blue_dark"])
    ax2.set_ylabel("推理耗时 (ms)", fontsize=9, color=C["red_dark"])
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylim(0, 100)
    ax2.set_ylim(0, 100)

    ax.spines["top"].set_visible(False)
    ax2.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2,
              loc="upper right", fontsize=8, frameon=False)

    ax.grid(axis="y", alpha=0.3, zorder=0)

    ax.text(0.5, -0.12, "三张测试图全部识别正确（全部为男性），平均延迟 ≈ 60 ms",
            ha="center", fontsize=8, color=C["green_dark"],
            fontweight="bold", transform=ax.transAxes)

    fig.tight_layout()
    save_fig(fig, "realworld_test_results.png")


# ── 图 6-3: 各平台推理延迟对比 ──────────────────────────

def gen_android_deployment_latency():
    fig, ax = plt.subplots(figsize=(9, 4))
    add_title(ax, "图 6-3  各平台推理延迟对比")

    platforms = [
        "macOS (M芯片)\nPyTorch CPU",
        "macOS (M芯片)\nONNX Runtime",
        "Xiaomi Android (CPU)\nONNX RT",
    ]
    latencies = [14.1, 11.5, 60]
    fps_labels = ["FPS: 71", "FPS: 87", "FPS: ~17"]
    colors = [C["blue_mid"], C["green_mid"], C["orange_mid"]]
    edge_colors = [C["blue_dark"], C["green_dark"], C["orange_dark"]]

    y = np.arange(len(platforms))
    bars = ax.barh(y, latencies, height=0.5, color=colors,
                   edgecolor=edge_colors, linewidth=0.8, zorder=3)

    for bar, lat, fps in zip(bars, latencies, fps_labels):
        ax.text(bar.get_width() + 1.5, bar.get_y() + bar.get_height()/2,
                f"{lat} ms\n({fps})", va="center", fontsize=8,
                fontweight="bold", color=C["gray_dark"])

    ax.set_yticks(y)
    ax.set_yticklabels(platforms, fontsize=8)
    ax.set_xlabel("推理延迟 (ms)", fontsize=9)
    ax.set_xlim(0, 85)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # 实时阈值线
    ax.axvline(x=40, color=C["red_dark"], linestyle="--", lw=1, alpha=0.7)
    ax.text(41, 2.3, "实时阈值\n(25 FPS = 40ms)",
            fontsize=7, color=C["red_dark"])

    ax.grid(axis="x", alpha=0.3, zorder=0)
    fig.tight_layout()
    save_fig(fig, "android_deployment_latency.png")


# ── 图 6-4: ONNX 导出流程 ──────────────────────────────

def gen_onnx_export_flow():
    fig, ax = make_axes((13, 4))
    add_title(ax, "图 6-4  ONNX 导出流程")

    y = 0.45
    steps = [
        ("PyTorch 模型", 0.08, C["orange_light"], C["orange_mid"],
         ".pth 格式\nFP32, 42.7MB\nResNet-18"),
        ("TorchScript\n导出配置", 0.25, C["blue_light"], C["blue_border"],
         "opset_version=13\ninput: [1,3,224,224]\noutput: [1,2]"),
        ("torch.onnx.\nexport()", 0.42, C["green_light"], C["green_mid"],
         "dynamo=False\n追踪模式导出"),
        ("ONNX 模型", 0.58, C["purple_light"], C["purple_mid"],
         ".onnx 格式\n42.7 MB\nIR version 7"),
        ("ONNX Runtime\n验证", 0.75, C["blue_light"], C["blue_border"],
         "逐样本比对\n精度差异 < 1e-5\n20张验证通过"),
        ("部署就绪", 0.90, C["green_light"], C["green_dark"],
         "文件路径加载\n兼容 Android SDK\nONNX RT 1.15"),
    ]

    for label, x, fc, ec, detail in steps:
        add_box(ax, x, y + 0.18, 0.12, 0.06, label,
                fc=fc, ec=ec, fontsize=7, fontweight="bold")
        add_box(ax, x, y - 0.08, 0.13, 0.11, detail,
                fc=C["white"], ec=ec, fontsize=6.5)

    # 步骤编号
    for i, (_, x, _, _, _) in enumerate(steps, 1):
        ax.text(x, y + 0.32, str(i), fontsize=9, ha="center", va="center",
                color=C["white"], fontweight="bold",
                bbox=dict(boxstyle="circle,pad=0.25", fc=C["blue_dark"],
                          ec=C["blue_dark"], lw=0.8))

    for i in range(len(steps) - 1):
        x1 = steps[i][1] + 0.065
        x2 = steps[i+1][1] - 0.065
        add_arrow(ax, x1, y + 0.18, x2, y + 0.18,
                  color=C["gray_dark"], lw=1.5)

    save_fig(fig, "onnx_export_flow.png")


# ── 主入口 ────────────────────────────────────────────

def main():
    print("生成科研流程图...")
    print("=" * 40)

    gen_preprocessing_pipeline()
    gen_system_architecture()
    gen_resnet_block()
    gen_transfer_learning()
    gen_training_pipeline()
    gen_optimization_comparison()
    gen_deployment_pipeline()
    gen_android_inference_flow()
    gen_realworld_test_results()
    gen_android_deployment_latency()
    gen_onnx_export_flow()

    print("=" * 40)
    print(f"全部完成！图片保存至: {FIG_DIR}")


if __name__ == "__main__":
    main()
