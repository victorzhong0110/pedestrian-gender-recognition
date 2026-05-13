#!/bin/bash
# 数据集下载脚本
# 用法: bash scripts/download_datasets.sh

set -e
BASE_DIR="$(cd "$(dirname "$0")/.." && pwd)"
DATA_DIR="$BASE_DIR/data"

echo "=== 下载 PETA 数据集 ==="
PETA_DIR="$DATA_DIR/PETA"
if [ ! -f "$PETA_DIR/PETA.zip" ] && [ ! -d "$PETA_DIR/images" ]; then
    echo "从 MMLAB 下载 PETA 数据集..."
    echo "官方地址: http://mmlab.ie.cuhk.edu.hk/projects/PETA.html"
    echo ""
    echo "备选方案 (OpenPAR 百度网盘, 包含多个数据集 10.3GB):"
    echo "  链接: https://pan.baidu.com/s/1LnPQ_gUyrC3MHF6Shd9LtQ"
    echo "  提取码: ahue"
    echo ""
    echo "备选方案 (OpenDataLab):"
    echo "  https://opendatalab.com/OpenDataLab/PETA"
    echo ""
    echo "请手动下载 PETA 数据集并解压到: $PETA_DIR/"
    echo "确保目录结构为:"
    echo "  $PETA_DIR/images/  (包含所有图片)"
    echo "  $PETA_DIR/PETA.mat (属性标注文件)"
else
    echo "PETA 数据集已存在"
fi

echo ""
echo "=== 下载 Market-1501 数据集 ==="
MARKET_DIR="$DATA_DIR/Market-1501"
if [ ! -d "$MARKET_DIR/bounding_box_train" ]; then
    echo "Market-1501 官方下载地址:"
    echo "  https://zheng-lab-anu.github.io/Project/project_reid.html"
    echo ""
    echo "备选 (Kaggle):"
    echo "  https://www.kaggle.com/datasets/pengcw1/market-1501"
    echo ""
    echo "属性标注 (必须额外下载):"
    echo "  https://github.com/vana77/Market-1501_Attribute"
    echo "  下载 market_attribute.mat 放入: $MARKET_DIR/"
    echo ""
    echo "请手动下载并解压到: $MARKET_DIR/"
    echo "确保目录结构为:"
    echo "  $MARKET_DIR/bounding_box_train/  (训练集图片)"
    echo "  $MARKET_DIR/bounding_box_test/   (测试集图片)"
    echo "  $MARKET_DIR/query/               (查询集图片)"
    echo "  $MARKET_DIR/market_attribute.mat  (属性标注)"
else
    echo "Market-1501 数据集已存在"
fi

echo ""
echo "=== 下载完成后运行分析脚本 ==="
echo "python3 scripts/analyze_datasets.py"
