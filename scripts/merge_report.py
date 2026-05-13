"""
合并所有章节为完整课程报告，并调用 pandoc 转换为 Word。
用法: python3 scripts/merge_report.py
"""

import subprocess
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

COVER = """\
---
title: "基于深度学习的行人性别识别研究"
subtitle: "大数据综合实践课程报告"
author: ""
date: "2026 年 5 月"
---

\\newpage

# 摘要

本文以行人性别识别为研究任务，基于 PETA 和 Market-1501 两个经典行人属性数据集，采用 ImageNet 预训练的 ResNet-18 和 ResNet-50 进行迁移学习，系统地完成了从数据分析、模型设计、实验评估到模型优化与手机端部署的完整研究流程。参照蔡磊等人在 HDFL、CSVFL 和 DFLN 方法中采用的评估协议，建立了涵盖 Accuracy、mA、各类别准确率、Precision、Recall、F1 和 AUC-ROC 共 7 项指标的评估体系。四组对比实验表明：最优配置（PETA + ResNet-18）达到 91.76% Accuracy、91.59% mA、92.56% F1 和 97.09% AUC-ROC，超越了 HDFL 和 DeepMAR 等早期方法。实验还发现 ResNet-18 在两个数据集上的所有指标均优于 ResNet-50，揭示了在数据量有限的行人性别识别任务中模型容量与数据规模匹配的重要性。针对实际部署需求，通过 FP16 半精度将模型压缩 50%（精度损失仅 0.02%），并将模型导出为 ONNX 格式部署至 Android 手机。在 Xiaomi 手机（Android 16）上的实测表明，推理延迟约 60 ms，三张不同场景的测试图片全部识别正确，验证了模型从训练到移动端部署的完整可行性。

**关键词：** 行人性别识别；行人属性识别；迁移学习；ResNet；深度学习；移动端部署

\\newpage

"""

CHAPTERS = [
    "第一章_背景与研究意义.md",
    "第二章_数据集介绍与数据分析.md",
    "第三章_模型设计与实现.md",
    "第四章_实验结果与分析.md",
    "第六章_模型优化与部署.md",
    "第五章_总结与展望.md",  # 实际为第7章（总结）
]


def main():
    merged_path = BASE_DIR / "课程报告_完整版.md"

    parts = [COVER]
    for ch_file in CHAPTERS:
        ch_path = BASE_DIR / ch_file
        if not ch_path.exists():
            print(f"警告: {ch_file} 不存在，跳过")
            continue
        content = ch_path.read_text(encoding="utf-8")
        parts.append(content)
        parts.append("\n\\newpage\n\n")

    merged = "\n".join(parts)

    # 替换图片引用为实际图片路径
    import re
    merged = re.sub(
        r'见 figures/(\S+\.png)',
        r'见下图）\n\n![](figures/\1)',
        merged,
    )

    merged_path.write_text(merged, encoding="utf-8")
    print(f"合并完成: {merged_path}")
    print(f"总字数: {len(merged)} 字符")

    # 转换为 Word
    docx_path = BASE_DIR / "课程报告_基于深度学习的行人性别识别研究.docx"
    cmd = [
        "pandoc",
        str(merged_path),
        "-o", str(docx_path),
        "--from", "markdown",
        "--to", "docx",
        "--toc",
        "--toc-depth=3",
        "--resource-path", str(BASE_DIR),
    ]

    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode == 0:
        size_mb = docx_path.stat().st_size / (1024 * 1024)
        print(f"Word 文档已生成: {docx_path}")
        print(f"文件大小: {size_mb:.1f} MB")
    else:
        print(f"pandoc 转换失败:")
        print(result.stderr)


if __name__ == "__main__":
    main()
