"""
行人性别识别模型训练脚本。

用法:
    KMP_DUPLICATE_LIB_OK=TRUE python3 scripts/train.py --dataset market1501 --arch resnet50 --epochs 30
    KMP_DUPLICATE_LIB_OK=TRUE python3 scripts/train.py --dataset peta --arch resnet18 --epochs 30
    KMP_DUPLICATE_LIB_OK=TRUE python3 scripts/train.py --dataset both --arch resnet50 --epochs 30
"""

import argparse
import csv
import json
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

from dataset import GenderDataset, get_train_transforms, get_eval_transforms
from model import GenderClassifier

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="行人性别识别训练")
    parser.add_argument("--dataset", choices=["peta", "market1501", "both"], default="market1501")
    parser.add_argument("--arch", choices=["resnet18", "resnet50"], default="resnet50")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--input-size", type=int, default=224)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def build_datasets(args: argparse.Namespace) -> tuple:
    """根据参数构建训练集和测试集。"""
    train_tf = get_train_transforms(args.input_size)
    eval_tf = get_eval_transforms(args.input_size)

    market_csv = str(DATA_DIR / "market1501_gender_labels.csv")
    peta_csv = str(DATA_DIR / "peta_gender_labels.csv")

    if args.dataset == "market1501":
        train_ds = GenderDataset(market_csv, transform=train_tf, split_filter="bounding_box_train")
        test_ds = GenderDataset(market_csv, transform=eval_tf, split_filter="query")
        return train_ds, test_ds

    if args.dataset == "peta":
        full_ds = GenderDataset(peta_csv, transform=None)
        n_total = len(full_ds)
        n_train = int(0.8 * n_total)
        n_test = n_total - n_train

        generator = torch.Generator().manual_seed(args.seed)
        train_indices, test_indices = random_split(range(n_total), [n_train, n_test], generator=generator)

        train_ds = _SubsetWithTransform(full_ds, list(train_indices), train_tf)
        test_ds = _SubsetWithTransform(full_ds, list(test_indices), eval_tf)
        return train_ds, test_ds

    # both: Market-1501 train + PETA 80% for training, Market-1501 query for testing
    market_train = GenderDataset(market_csv, transform=train_tf, split_filter="bounding_box_train")
    peta_full = GenderDataset(peta_csv, transform=None)
    n_peta = len(peta_full)
    n_peta_train = int(0.8 * n_peta)

    generator = torch.Generator().manual_seed(args.seed)
    peta_train_idx, _ = random_split(range(n_peta), [n_peta_train, n_peta - n_peta_train], generator=generator)
    peta_train = _SubsetWithTransform(peta_full, list(peta_train_idx), train_tf)

    train_ds = torch.utils.data.ConcatDataset([market_train, peta_train])
    test_ds = GenderDataset(market_csv, transform=eval_tf, split_filter="query")
    return train_ds, test_ds


class _SubsetWithTransform(torch.utils.data.Dataset):
    def __init__(self, dataset: GenderDataset, indices: list[int], transform):
        self.dataset = dataset
        self.indices = indices
        self.transform = transform

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> tuple:
        real_idx = self.indices[idx]
        rel_path, label = self.dataset.samples[real_idx]
        from PIL import Image
        img = Image.open(self.dataset.data_dir / rel_path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, label


def compute_class_weights(dataset) -> torch.Tensor:
    """从数据集中计算类别权重。"""
    counts = [0, 0]
    if hasattr(dataset, "samples"):
        for _, label in dataset.samples:
            counts[label] += 1
    elif hasattr(dataset, "datasets"):
        for ds in dataset.datasets:
            if hasattr(ds, "dataset") and hasattr(ds.dataset, "samples"):
                for i in ds.indices:
                    counts[ds.dataset.samples[i][1]] += 1
            elif hasattr(ds, "samples"):
                for _, label in ds.samples:
                    counts[label] += 1
    else:
        return torch.tensor([1.0, 1.0])

    total = sum(counts)
    if counts[0] == 0 or counts[1] == 0:
        return torch.tensor([1.0, 1.0])
    return torch.tensor([total / (2 * counts[0]), total / (2 * counts[1])])


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> tuple[float, float]:
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        correct += predicted.eq(labels).sum().item()
        total += labels.size(0)

    return running_loss / total, correct / total


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> dict:
    model.eval()
    running_loss = 0.0
    all_preds = []
    all_labels = []

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)
        loss = criterion(outputs, labels)

        running_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        all_preds.extend(predicted.cpu().tolist())
        all_labels.extend(labels.cpu().tolist())

    total = len(all_labels)
    acc = accuracy_score(all_labels, all_preds)
    prec = precision_score(all_labels, all_preds, average="binary", zero_division=0)
    rec = recall_score(all_labels, all_preds, average="binary", zero_division=0)
    f1 = f1_score(all_labels, all_preds, average="binary", zero_division=0)
    cm = confusion_matrix(all_labels, all_preds)

    return {
        "loss": running_loss / total,
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "confusion_matrix": cm.tolist(),
        "predictions": all_preds,
        "labels": all_labels,
    }


def main():
    args = parse_args()
    OUTPUT_DIR.mkdir(exist_ok=True)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"设备: {device}")

    torch.manual_seed(args.seed)

    print(f"\n{'='*50}")
    print(f"数据集: {args.dataset} | 模型: {args.arch}")
    print(f"Epochs: {args.epochs} | Batch: {args.batch_size} | LR: {args.lr}")
    print(f"{'='*50}\n")

    train_ds, test_ds = build_datasets(args)
    print(f"训练集: {len(train_ds)} 张图像")
    print(f"测试集: {len(test_ds)} 张图像")

    pin = device.type == "cuda"
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=pin,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin,
    )

    model = GenderClassifier(arch=args.arch, pretrained=True).to(device)

    class_weights = compute_class_weights(train_ds).to(device)
    print(f"类别权重: female={class_weights[0]:.3f}, male={class_weights[1]:.3f}")

    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    history = {"train_loss": [], "train_acc": [], "test_loss": [], "test_acc": []}
    best_acc = 0.0

    exp_name = f"{args.dataset}_{args.arch}"
    model_path = OUTPUT_DIR / f"{exp_name}_best.pth"

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()

        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        test_result = evaluate(model, test_loader, criterion, device)
        scheduler.step()

        elapsed = time.time() - t0
        lr = optimizer.param_groups[0]["lr"]

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["test_loss"].append(test_result["loss"])
        history["test_acc"].append(test_result["accuracy"])

        print(
            f"Epoch {epoch:3d}/{args.epochs} | "
            f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
            f"Test Loss: {test_result['loss']:.4f} Acc: {test_result['accuracy']:.4f} | "
            f"LR: {lr:.6f} | {elapsed:.1f}s"
        )

        if test_result["accuracy"] > best_acc:
            best_acc = test_result["accuracy"]
            torch.save(model.state_dict(), model_path)
            print(f"  >> 保存最优模型 (Acc: {best_acc:.4f})")

    # 最终评估
    print(f"\n{'='*50}")
    print(f"最优测试准确率: {best_acc:.4f}")
    print(f"{'='*50}")

    model.load_state_dict(torch.load(model_path, weights_only=True))
    final_result = evaluate(model, test_loader, criterion, device)

    print(f"\n分类报告:")
    print(classification_report(
        final_result["labels"],
        final_result["predictions"],
        target_names=["Female", "Male"],
    ))

    print(f"混淆矩阵:")
    cm = final_result["confusion_matrix"]
    print(f"  预测→    Female  Male")
    print(f"  Female   {cm[0][0]:5d}  {cm[0][1]:5d}")
    print(f"  Male     {cm[1][0]:5d}  {cm[1][1]:5d}")

    result_path = OUTPUT_DIR / f"{exp_name}_results.json"
    with open(result_path, "w") as f:
        json.dump({
            "args": vars(args),
            "best_accuracy": best_acc,
            "final_metrics": {
                "accuracy": final_result["accuracy"],
                "precision": final_result["precision"],
                "recall": final_result["recall"],
                "f1": final_result["f1"],
                "confusion_matrix": final_result["confusion_matrix"],
            },
            "history": history,
        }, f, indent=2, ensure_ascii=False)

    history_path = OUTPUT_DIR / f"{exp_name}_history.csv"
    with open(history_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_loss", "train_acc", "test_loss", "test_acc"])
        for i in range(len(history["train_loss"])):
            writer.writerow([
                i + 1,
                f"{history['train_loss'][i]:.6f}",
                f"{history['train_acc'][i]:.6f}",
                f"{history['test_loss'][i]:.6f}",
                f"{history['test_acc'][i]:.6f}",
            ])

    print(f"\n结果已保存: {result_path}")
    print(f"训练历史: {history_path}")
    print(f"模型权重: {model_path}")


if __name__ == "__main__":
    main()
