"""
行人性别识别模型定义。
基于 ImageNet 预训练的 ResNet，替换最后全连接层用于二分类。
"""

import torch
import torch.nn as nn
from torchvision import models


def create_model(
    arch: str = "resnet50",
    num_classes: int = 2,
    pretrained: bool = True,
) -> nn.Module:
    """创建分类模型。

    支持的架构: resnet18, resnet50
    """
    weights_map = {
        "resnet18": models.ResNet18_Weights.DEFAULT,
        "resnet50": models.ResNet50_Weights.DEFAULT,
    }

    if arch not in weights_map:
        raise ValueError(f"不支持的架构: {arch}，可选: {list(weights_map.keys())}")

    weights = weights_map[arch] if pretrained else None
    model = getattr(models, arch)(weights=weights)

    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)

    return model


class GenderClassifier(nn.Module):
    """带有可选特征融合的性别分类器。"""

    def __init__(self, arch: str = "resnet50", pretrained: bool = True):
        super().__init__()
        self.backbone = create_model(arch, num_classes=2, pretrained=pretrained)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)
