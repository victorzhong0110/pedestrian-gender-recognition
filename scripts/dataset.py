"""
行人性别识别数据集加载器。
支持 PETA 和 Market-1501 数据集的统一加载。
"""

import csv
from pathlib import Path
from typing import Optional

from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


DATA_DIR = Path(__file__).resolve().parent.parent / "data"

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_train_transforms(input_size: int = 224) -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize((input_size + 32, input_size + 32)),
        transforms.RandomCrop(input_size),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        transforms.RandomErasing(p=0.3, scale=(0.02, 0.2)),
    ])


def get_eval_transforms(input_size: int = 224) -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize((input_size, input_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


class GenderDataset(Dataset):
    """统一的性别识别数据集。"""

    def __init__(
        self,
        csv_path: str,
        transform: Optional[transforms.Compose] = None,
        split_filter: Optional[str] = None,
    ):
        self.data_dir = DATA_DIR
        self.transform = transform or get_eval_transforms()

        self.samples: list[tuple[str, int]] = []
        with open(csv_path) as f:
            reader = csv.DictReader(f)
            for row in reader:
                if split_filter and row.get("split") != split_filter:
                    continue
                self.samples.append((row["image_path"], int(row["gender"])))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple:
        rel_path, label = self.samples[idx]
        img_path = self.data_dir / rel_path

        img = Image.open(img_path).convert("RGB")
        if self.transform:
            img = self.transform(img)

        return img, label

    def get_class_weights(self) -> list[float]:
        """计算类别权重用于加权损失函数。"""
        counts = [0, 0]
        for _, label in self.samples:
            counts[label] += 1
        total = sum(counts)
        return [total / (2 * c) for c in counts]
