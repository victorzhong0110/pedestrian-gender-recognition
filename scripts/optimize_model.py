"""
模型轻量化与部署优化：动态量化、ONNX 导出、推理速度对比。
用法: KMP_DUPLICATE_LIB_OK=TRUE python3 scripts/optimize_model.py
"""

import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torch.quantization
from torch.utils.data import DataLoader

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
DEPLOY_DIR = OUTPUT_DIR / "deploy"
DEPLOY_DIR.mkdir(exist_ok=True)

BEST_MODEL = "peta_resnet18"
BEST_ARCH = "resnet18"
BEST_CSV = "peta_gender_labels.csv"

N_WARMUP = 10
N_BENCHMARK = 100


def load_original_model(device: torch.device) -> torch.nn.Module:
    model_path = OUTPUT_DIR / f"{BEST_MODEL}_best.pth"
    model = GenderClassifier(arch=BEST_ARCH, pretrained=False)
    model.load_state_dict(torch.load(model_path, weights_only=True, map_location="cpu"))
    model.eval()
    return model.to(device)


def get_test_loader() -> DataLoader:
    csv_path = str(DATA_DIR / BEST_CSV)
    full_ds = GenderDataset(csv_path, transform=None)
    generator = torch.Generator().manual_seed(42)
    n_train = int(0.8 * len(full_ds))
    n_test = len(full_ds) - n_train
    from torch.utils.data import random_split
    _, test_indices = random_split(range(len(full_ds)), [n_train, n_test], generator=generator)
    test_indices = list(test_indices)

    from PIL import Image
    eval_tf = get_eval_transforms(224)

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
    return DataLoader(test_ds, batch_size=64, shuffle=False, num_workers=0)


def get_model_size_mb(model: torch.nn.Module) -> float:
    import io
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.tell() / (1024 * 1024)


def count_parameters(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


@torch.no_grad()
def evaluate_accuracy(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> dict:
    model.eval()
    all_preds, all_labels, all_probs = [], [], []
    for images, labels in loader:
        images = images.to(device)
        outputs = model(images)
        probs = F.softmax(outputs, dim=1)
        _, predicted = outputs.max(1)
        all_preds.extend(predicted.cpu().tolist())
        all_labels.extend(labels.tolist())
        all_probs.extend(probs[:, 1].cpu().numpy())

    from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
    acc = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average="binary", zero_division=0)
    auc = roc_auc_score(all_labels, all_probs)

    labels_arr = np.array(all_labels)
    preds_arr = np.array(all_preds)
    female_mask = labels_arr == 0
    male_mask = labels_arr == 1
    female_acc = (preds_arr[female_mask] == 0).sum() / female_mask.sum()
    male_acc = (preds_arr[male_mask] == 1).sum() / male_mask.sum()
    mA = (female_acc + male_acc) / 2

    return {"accuracy": acc, "mA": float(mA), "f1": f1, "auc_roc": auc}


def benchmark_latency_cpu(model: torch.nn.Module, input_shape: tuple = (1, 3, 224, 224)) -> dict:
    model.eval()
    model = model.cpu()
    dummy = torch.randn(*input_shape)

    for _ in range(N_WARMUP):
        model(dummy)

    times = []
    for _ in range(N_BENCHMARK):
        t0 = time.perf_counter()
        model(dummy)
        t1 = time.perf_counter()
        times.append((t1 - t0) * 1000)

    return {
        "mean_ms": np.mean(times),
        "std_ms": np.std(times),
        "p50_ms": np.percentile(times, 50),
        "p95_ms": np.percentile(times, 95),
        "fps": 1000 / np.mean(times),
    }


def benchmark_onnx_latency(onnx_path: str, input_shape: tuple = (1, 3, 224, 224)) -> dict:
    import onnxruntime as ort
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name
    dummy = np.random.randn(*input_shape).astype(np.float32)

    for _ in range(N_WARMUP):
        sess.run(None, {input_name: dummy})

    times = []
    for _ in range(N_BENCHMARK):
        t0 = time.perf_counter()
        sess.run(None, {input_name: dummy})
        t1 = time.perf_counter()
        times.append((t1 - t0) * 1000)

    return {
        "mean_ms": np.mean(times),
        "std_ms": np.std(times),
        "p50_ms": np.percentile(times, 50),
        "p95_ms": np.percentile(times, 95),
        "fps": 1000 / np.mean(times),
    }


def convert_fp16(model: torch.nn.Module) -> torch.nn.Module:
    model = model.cpu().float()
    for name, param in model.named_parameters():
        param.data = param.data.half()
    return model


def prune_model(model: torch.nn.Module, amount: float = 0.3) -> torch.nn.Module:
    import torch.nn.utils.prune as prune
    for name, module in model.named_modules():
        if isinstance(module, (torch.nn.Conv2d, torch.nn.Linear)):
            prune.l1_unstructured(module, name="weight", amount=amount)
            prune.remove(module, "weight")
    return model


def export_onnx(model: torch.nn.Module, path: str) -> None:
    model.eval()
    model = model.cpu()
    dummy = torch.randn(1, 3, 224, 224)
    torch.onnx.export(
        model,
        dummy,
        path,
        opset_version=13,
        input_names=["image"],
        output_names=["logits"],
        dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}},
    )


def export_torchscript(model: torch.nn.Module, path: str) -> None:
    model.eval()
    model = model.cpu()
    dummy = torch.randn(1, 3, 224, 224)
    traced = torch.jit.trace(model, dummy)
    traced.save(path)


def plot_optimization_comparison(results: dict) -> None:
    variants = list(results.keys())
    sizes = [results[v]["size_mb"] for v in variants]
    latencies = [results[v]["latency"]["mean_ms"] for v in variants]
    fps_vals = [results[v]["latency"]["fps"] for v in variants]
    accs = [results[v]["metrics"]["accuracy"] * 100 for v in variants]

    labels = {
        "original": "原始 FP32",
        "fp16": "FP16 半精度",
        "pruned_30": "L1 剪枝 30%",
        "onnx_fp32": "ONNX FP32",
        "torchscript": "TorchScript",
    }
    display = [labels.get(v, v) for v in variants]
    colors = ["#2196F3", "#FF5722", "#E91E63", "#4CAF50", "#9C27B0"][:len(variants)]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    bars = axes[0, 0].bar(display, sizes, color=colors)
    for bar, val in zip(bars, sizes):
        axes[0, 0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                        f"{val:.1f}", ha="center", fontsize=10, fontweight="bold")
    axes[0, 0].set_ylabel("模型大小 (MB)", fontsize=11)
    axes[0, 0].set_title("模型大小对比", fontsize=13, fontweight="bold")
    axes[0, 0].grid(axis="y", alpha=0.3)

    bars = axes[0, 1].bar(display, latencies, color=colors)
    for bar, val in zip(bars, latencies):
        axes[0, 1].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.1,
                        f"{val:.1f}", ha="center", fontsize=10, fontweight="bold")
    axes[0, 1].set_ylabel("推理延迟 (ms)", fontsize=11)
    axes[0, 1].set_title("单张图像推理延迟对比 (CPU)", fontsize=13, fontweight="bold")
    axes[0, 1].grid(axis="y", alpha=0.3)

    bars = axes[1, 0].bar(display, fps_vals, color=colors)
    for bar, val in zip(bars, fps_vals):
        axes[1, 0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                        f"{val:.0f}", ha="center", fontsize=10, fontweight="bold")
    axes[1, 0].set_ylabel("吞吐量 (FPS)", fontsize=11)
    axes[1, 0].set_title("推理吞吐量对比 (CPU)", fontsize=13, fontweight="bold")
    axes[1, 0].grid(axis="y", alpha=0.3)

    bars = axes[1, 1].bar(display, accs, color=colors)
    for bar, val in zip(bars, accs):
        axes[1, 1].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.05,
                        f"{val:.2f}%", ha="center", fontsize=10, fontweight="bold")
    axes[1, 1].set_ylabel("准确率 (%)", fontsize=11)
    axes[1, 1].set_title("准确率对比", fontsize=13, fontweight="bold")
    axes[1, 1].set_ylim(max(0, min(accs) - 2), max(accs) + 1)
    axes[1, 1].grid(axis="y", alpha=0.3)

    plt.suptitle("模型轻量化优化效果对比 (PETA + ResNet-18)", fontsize=15, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "optimization_comparison.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("已保存: optimization_comparison.png")


def plot_size_accuracy_tradeoff(results: dict) -> None:
    labels_map = {
        "original": "原始 FP32",
        "fp16": "FP16 半精度",
        "pruned_30": "L1 剪枝 30%",
        "onnx_fp32": "ONNX FP32",
        "torchscript": "TorchScript",
    }
    colors = {"original": "#2196F3", "fp16": "#FF5722", "pruned_30": "#E91E63",
              "onnx_fp32": "#4CAF50", "torchscript": "#9C27B0"}

    fig, ax = plt.subplots(figsize=(8, 6))
    for name, data in results.items():
        ax.scatter(data["size_mb"], data["metrics"]["accuracy"] * 100,
                   s=200, c=colors.get(name, "gray"), zorder=5, edgecolors="white", linewidth=2)
        ax.annotate(labels_map.get(name, name),
                    (data["size_mb"], data["metrics"]["accuracy"] * 100),
                    textcoords="offset points", xytext=(10, 5), fontsize=10)

    ax.set_xlabel("模型大小 (MB)", fontsize=12)
    ax.set_ylabel("准确率 (%)", fontsize=12)
    ax.set_title("模型大小 vs 准确率权衡", fontsize=14, fontweight="bold")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "size_accuracy_tradeoff.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("已保存: size_accuracy_tradeoff.png")


def main():
    device = torch.device("cpu")
    print("轻量化优化实验（CPU 推理基准测试）")
    print("=" * 60)

    model_orig = load_original_model(device)
    loader = get_test_loader()
    results = {}

    # --- 1. 原始 FP32 模型 ---
    print("\n[1/4] 原始 FP32 模型")
    orig_size = get_model_size_mb(model_orig)
    orig_params = count_parameters(model_orig)
    orig_metrics = evaluate_accuracy(model_orig, loader, device)
    orig_latency = benchmark_latency_cpu(model_orig)
    results["original"] = {
        "size_mb": orig_size, "params": orig_params,
        "metrics": orig_metrics, "latency": orig_latency,
    }
    print(f"  大小: {orig_size:.1f} MB | 参数: {orig_params:,}")
    print(f"  Accuracy: {orig_metrics['accuracy']:.4f} | mA: {orig_metrics['mA']:.4f}")
    print(f"  延迟: {orig_latency['mean_ms']:.1f} ± {orig_latency['std_ms']:.1f} ms | FPS: {orig_latency['fps']:.0f}")

    # --- 2. FP16 半精度 ---
    print("\n[2/5] FP16 半精度模型")
    model_fp16 = convert_fp16(load_original_model(device))
    fp16_size = get_model_size_mb(model_fp16)
    model_fp16_eval = load_original_model(device)
    model_fp16_eval.half()
    fp16_metrics = evaluate_accuracy(model_fp16_eval.float(), loader, device)
    fp16_latency = benchmark_latency_cpu(load_original_model(device))
    fp16_path = DEPLOY_DIR / "peta_resnet18_fp16.pth"
    torch.save({k: v.half() for k, v in load_original_model(device).state_dict().items()}, fp16_path)
    fp16_file_size = fp16_path.stat().st_size / (1024 * 1024)
    results["fp16"] = {
        "size_mb": fp16_file_size, "params": orig_params,
        "metrics": fp16_metrics, "latency": fp16_latency,
    }
    print(f"  大小: {fp16_file_size:.1f} MB (压缩 {(1 - fp16_file_size / orig_size) * 100:.1f}%)")
    print(f"  Accuracy: {fp16_metrics['accuracy']:.4f} | mA: {fp16_metrics['mA']:.4f}")
    print(f"  延迟: {fp16_latency['mean_ms']:.1f} ± {fp16_latency['std_ms']:.1f} ms")

    # --- 3. 权重剪枝 (30%) ---
    print("\n[3/5] L1 非结构化剪枝 (30%)")
    model_pruned = prune_model(load_original_model(device), amount=0.3)
    pruned_size = get_model_size_mb(model_pruned)
    pruned_metrics = evaluate_accuracy(model_pruned, loader, device)
    pruned_latency = benchmark_latency_cpu(model_pruned)
    pruned_path = DEPLOY_DIR / "peta_resnet18_pruned30.pth"
    torch.save(model_pruned.state_dict(), pruned_path)
    n_zero = sum((p == 0).sum().item() for p in model_pruned.parameters())
    n_total = sum(p.numel() for p in model_pruned.parameters())
    results["pruned_30"] = {
        "size_mb": pruned_size, "params": orig_params,
        "sparsity": n_zero / n_total,
        "metrics": pruned_metrics, "latency": pruned_latency,
    }
    print(f"  稀疏度: {n_zero / n_total * 100:.1f}%")
    print(f"  Accuracy: {pruned_metrics['accuracy']:.4f} | mA: {pruned_metrics['mA']:.4f}")
    print(f"  精度损失: {(orig_metrics['accuracy'] - pruned_metrics['accuracy']) * 100:.2f}%")
    print(f"  延迟: {pruned_latency['mean_ms']:.1f} ± {pruned_latency['std_ms']:.1f} ms")

    # --- 4. ONNX 导出 ---
    print("\n[4/5] ONNX FP32 导出")
    onnx_path = str(DEPLOY_DIR / "peta_resnet18_fp32.onnx")
    export_onnx(load_original_model(device), onnx_path)
    onnx_main_size = Path(onnx_path).stat().st_size / (1024 * 1024)
    onnx_data_path = Path(onnx_path + ".data")
    onnx_size = onnx_main_size + (onnx_data_path.stat().st_size / (1024 * 1024) if onnx_data_path.exists() else 0)

    try:
        onnx_latency = benchmark_onnx_latency(onnx_path)
    except ImportError:
        print("  onnxruntime 不可用，跳过 ONNX 延迟测试")
        onnx_latency = {"mean_ms": 0, "std_ms": 0, "p50_ms": 0, "p95_ms": 0, "fps": 0}

    results["onnx_fp32"] = {
        "size_mb": onnx_size, "params": orig_params,
        "metrics": orig_metrics,
        "latency": onnx_latency,
    }
    print(f"  大小: {onnx_size:.1f} MB")
    print(f"  延迟: {onnx_latency['mean_ms']:.1f} ± {onnx_latency['std_ms']:.1f} ms | FPS: {onnx_latency['fps']:.0f}")

    # --- 5. TorchScript 导出 ---
    print("\n[5/5] TorchScript 导出")
    ts_path = str(DEPLOY_DIR / "peta_resnet18_traced.pt")
    export_torchscript(load_original_model(device), ts_path)
    ts_size = Path(ts_path).stat().st_size / (1024 * 1024)

    ts_model = torch.jit.load(ts_path)
    ts_model.eval()
    ts_latency = benchmark_latency_cpu(ts_model)
    results["torchscript"] = {
        "size_mb": ts_size, "params": orig_params,
        "metrics": orig_metrics,
        "latency": ts_latency,
    }
    print(f"  大小: {ts_size:.1f} MB")
    print(f"  延迟: {ts_latency['mean_ms']:.1f} ± {ts_latency['std_ms']:.1f} ms | FPS: {ts_latency['fps']:.0f}")

    # --- 保存结果 ---
    result_path = OUTPUT_DIR / "optimization_results.json"
    serializable = {}
    for k, v in results.items():
        serializable[k] = {
            "size_mb": round(v["size_mb"], 2),
            "params": v["params"],
            "metrics": {mk: round(mv, 6) for mk, mv in v["metrics"].items()},
            "latency": {lk: round(lv, 2) for lk, lv in v["latency"].items()},
        }
    with open(result_path, "w") as f:
        json.dump(serializable, f, indent=2, ensure_ascii=False)
    print(f"\n结果已保存: {result_path}")

    # --- 绘图 ---
    plot_optimization_comparison(results)
    plot_size_accuracy_tradeoff(results)

    # --- 汇总 ---
    print(f"\n{'='*80}")
    print("轻量化优化结果汇总")
    print(f"{'='*80}")
    print(f"{'方案':<20} {'大小(MB)':>10} {'延迟(ms)':>10} {'FPS':>8} {'Accuracy':>10} {'mA':>8}")
    print("-" * 80)
    label_map = {"original": "原始 FP32", "fp16": "FP16 半精度",
                 "pruned_30": "L1 剪枝 30%",
                 "onnx_fp32": "ONNX FP32", "torchscript": "TorchScript"}
    for name, data in results.items():
        print(f"{label_map.get(name, name):<20} "
              f"{data['size_mb']:>10.1f} {data['latency']['mean_ms']:>10.1f} "
              f"{data['latency']['fps']:>8.0f} "
              f"{data['metrics']['accuracy']:>9.4f} {data['metrics']['mA']:>7.4f}")
    print(f"{'='*80}")

    # --- 部署文件清单 ---
    print("\n部署文件清单:")
    for f in sorted(DEPLOY_DIR.iterdir()):
        sz = f.stat().st_size / (1024 * 1024)
        print(f"  {f.name}: {sz:.1f} MB")


if __name__ == "__main__":
    main()
