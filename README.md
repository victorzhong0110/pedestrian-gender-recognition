# 基于深度学习的行人性别识别研究

华侨大学大数据综合实践课程项目。基于 PETA 和 Market-1501 数据集，使用 ImageNet 预训练 ResNet 进行迁移学习，完成行人性别二分类任务，并部署至 Android 手机端。

## 实验结果

| 数据集 | 模型 | Accuracy | mA | F1 | AUC-ROC |
|--------|------|----------|-----|-----|---------|
| PETA | **ResNet-18** | **91.76%** | **91.59%** | **92.56%** | **97.09%** |
| PETA | ResNet-50 | 89.95% | 89.79% | 90.90% | 96.20% |
| Market-1501 | **ResNet-18** | **91.06%** | **91.01%** | 91.90% | 96.54% |
| Market-1501 | ResNet-50 | 90.05% | 89.85% | 91.09% | 95.95% |

最优配置（PETA + ResNet-18）在手机端实测：推理延迟 ~60ms，三张测试图片全部识别正确。

## 项目结构

```
├── scripts/                # 训练、评估、部署脚本
│   ├── train.py            # 模型训练
│   ├── dataset.py          # 数据集加载
│   ├── model.py            # 模型定义
│   ├── evaluate_models.py  # 模型评估
│   ├── optimize_model.py   # FP16/剪枝优化
│   ├── export_android.py   # ONNX 导出
│   ├── analyze_datasets.py # 数据集分析
│   ├── plot_results.py     # 结果可视化
│   └── prepare_labels.py   # 标签预处理
├── GenderClassifierApp/    # Android 应用源码
├── android_demo/           # Android 部署示例
├── figures/                # 论文图表
├── outputs/                # 实验结果 JSON/CSV
└── 大数据综合实践-仲旭东-2395141057.docx  # 课程报告
```

## 环境配置

```bash
pip install torch torchvision scikit-learn matplotlib pillow scipy onnx onnxruntime
```

- Python 3.10+
- PyTorch 2.0+（支持 MPS / CUDA / CPU）

## 快速开始

### 1. 准备数据集

下载 [PETA](https://mmlab.ie.cuhk.edu.hk/projects/PETA.html) 和 [Market-1501](https://zheng-lab.cecs.anu.edu.au/Project/project_reid.html) 数据集，放入 `data/` 目录：

```
data/
├── PETA/PETA dataset/      # 各子数据集文件夹 + Label.txt
└── Market-1501/
    ├── bounding_box_train/
    ├── query/
    └── market_attribute.mat
```

### 2. 生成标签

```bash
python scripts/prepare_labels.py
```

### 3. 训练模型

```bash
python scripts/train.py
```

默认训练 4 组实验（2 数据集 × 2 模型），结果保存至 `outputs/`。

### 4. 评估

```bash
python scripts/evaluate_models.py
python scripts/plot_results.py
```

### 5. 导出 ONNX 并部署

```bash
python scripts/export_android.py
```

将生成的 `GenderClassifier.onnx` 放入 `GenderClassifierApp/app/src/main/assets/`，用 Android Studio 编译安装。

## Android 应用

使用 ONNX Runtime Android SDK 推理，支持：
- 相册选择图片识别
- 拍照实时识别
- 显示性别标签与置信度

测试设备：Xiaomi (Android 16, arm64-v8a)，推理延迟 57-64ms。

## 参考文献

1. Cai et al., "HOG-assisted deep feature learning for pedestrian gender recognition," *J. Franklin Inst.*, 2018.
2. Cai et al., "Adaptive Decision Fusion in Probability Space for Pedestrian Gender Recognition," *Applied Sciences*, 2026.
3. Cai et al., "Cascading scene and viewpoint feature learning for pedestrian gender recognition," *IEEE IoT J.*, 2020.
