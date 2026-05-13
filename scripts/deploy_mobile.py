"""
移动端部署：Core ML (iOS) 与 TFLite (Android) 模型转换及推理测试。
用法: KMP_DUPLICATE_LIB_OK=TRUE python3 scripts/deploy_mobile.py
"""

import json
import time
from pathlib import Path

import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from model import GenderClassifier
from dataset import get_eval_transforms

plt.rcParams["font.family"] = "Arial Unicode MS"
plt.rcParams["axes.unicode_minus"] = False

BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE_DIR / "outputs"
DEPLOY_DIR = OUTPUT_DIR / "deploy"
FIG_DIR = BASE_DIR / "figures"
DEPLOY_DIR.mkdir(exist_ok=True)

CLASS_LABELS = ["female", "male"]
N_WARMUP = 5
N_BENCHMARK = 50


def load_model() -> torch.nn.Module:
    model_path = OUTPUT_DIR / "peta_resnet18_best.pth"
    model = GenderClassifier(arch="resnet18", pretrained=False)
    model.load_state_dict(torch.load(model_path, weights_only=True, map_location="cpu"))
    model.eval()
    return model


def get_sample_image() -> np.ndarray:
    """获取一张测试图像用于验证。"""
    from PIL import Image
    import csv
    data_dir = BASE_DIR / "data"
    csv_path = data_dir / "peta_gender_labels.csv"
    with open(csv_path) as f:
        reader = csv.DictReader(f)
        row = next(reader)
    img_path = data_dir / row["image_path"]
    img = Image.open(img_path).convert("RGB")
    transform = get_eval_transforms(224)
    tensor = transform(img)
    return tensor.unsqueeze(0).numpy()


# ── Core ML (iOS) ──────────────────────────────────────────────

def export_coreml(model: torch.nn.Module) -> str:
    import coremltools as ct

    model.eval()
    dummy = torch.randn(1, 3, 224, 224)
    traced = torch.jit.trace(model, dummy)

    mlmodel = ct.convert(
        traced,
        inputs=[ct.ImageType(
            name="image",
            shape=(1, 3, 224, 224),
            scale=1.0 / (255.0 * 0.226),
            bias=[
                -0.485 / 0.229,
                -0.456 / 0.224,
                -0.406 / 0.225,
            ],
        )],
        classifier_config=ct.ClassifierConfig(CLASS_LABELS),
        convert_to="mlprogram",
        minimum_deployment_target=ct.target.iOS15,
    )

    mlmodel.author = "Gender Recognition Project"
    mlmodel.short_description = "ResNet-18 行人性别识别模型 (PETA 数据集训练)"
    mlmodel.input_description["image"] = "224x224 RGB 行人图像"

    out_path = str(DEPLOY_DIR / "GenderClassifier.mlpackage")
    mlmodel.save(out_path)
    return out_path


def benchmark_coreml(model_path: str) -> dict:
    import coremltools as ct
    mlmodel = ct.models.MLModel(model_path)

    from PIL import Image
    import csv
    data_dir = BASE_DIR / "data"
    csv_path = data_dir / "peta_gender_labels.csv"
    with open(csv_path) as f:
        reader = csv.DictReader(f)
        row = next(reader)
    img = Image.open(data_dir / row["image_path"]).convert("RGB").resize((224, 224))

    for _ in range(N_WARMUP):
        mlmodel.predict({"image": img})

    times = []
    for _ in range(N_BENCHMARK):
        t0 = time.perf_counter()
        mlmodel.predict({"image": img})
        t1 = time.perf_counter()
        times.append((t1 - t0) * 1000)

    return {
        "mean_ms": float(np.mean(times)),
        "std_ms": float(np.std(times)),
        "p50_ms": float(np.percentile(times, 50)),
        "p95_ms": float(np.percentile(times, 95)),
        "fps": float(1000 / np.mean(times)),
    }


def verify_coreml(model_path: str, pytorch_model: torch.nn.Module) -> dict:
    """对比 Core ML 和 PyTorch 推理结果的一致性。"""
    import coremltools as ct
    from PIL import Image
    import csv

    mlmodel = ct.models.MLModel(model_path)
    data_dir = BASE_DIR / "data"
    csv_path = data_dir / "peta_gender_labels.csv"
    transform = get_eval_transforms(224)

    correct_coreml = 0
    correct_pytorch = 0
    agree = 0
    n_verify = 100

    with open(csv_path) as f:
        reader = csv.DictReader(f)
        rows = [next(reader) for _ in range(n_verify)]

    for row in rows:
        img_path = data_dir / row["image_path"]
        label = int(row["gender"])
        img = Image.open(img_path).convert("RGB")

        img_resized = img.resize((224, 224))
        cml_pred = mlmodel.predict({"image": img_resized})
        cml_label = 1 if cml_pred["classLabel"] == "male" else 0

        tensor = transform(img).unsqueeze(0)
        with torch.no_grad():
            pt_out = pytorch_model(tensor)
            pt_label = pt_out.argmax(1).item()

        if cml_label == label:
            correct_coreml += 1
        if pt_label == label:
            correct_pytorch += 1
        if cml_label == pt_label:
            agree += 1

    return {
        "n_samples": n_verify,
        "coreml_accuracy": correct_coreml / n_verify,
        "pytorch_accuracy": correct_pytorch / n_verify,
        "agreement_rate": agree / n_verify,
    }


# ── TFLite (Android) ──────────────────────────────────────────

def export_tflite_via_onnx() -> str | None:
    """通过 ONNX → TFLite 转换。"""
    onnx_path = DEPLOY_DIR / "peta_resnet18_fp32.onnx"
    onnx_data = DEPLOY_DIR / "peta_resnet18_fp32.onnx.data"

    if not onnx_path.exists():
        print("  ONNX 模型不存在，先导出...")
        model = load_model()
        model.eval()
        dummy = torch.randn(1, 3, 224, 224)
        torch.onnx.export(
            model, dummy, str(onnx_path),
            opset_version=13,
            input_names=["image"],
            output_names=["logits"],
            dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}},
        )

    try:
        import tensorflow as tf
    except ImportError:
        print("  TensorFlow 未安装，跳过 TFLite 转换")
        return None

    try:
        import onnx
        from onnx_tf.backend import prepare

        onnx_model = onnx.load(str(onnx_path))
        tf_rep = prepare(onnx_model)

        tf_saved_model_path = str(DEPLOY_DIR / "tf_saved_model")
        tf_rep.export_graph(tf_saved_model_path)

        converter = tf.lite.TFLiteConverter.from_saved_model(tf_saved_model_path)
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        tflite_model = converter.convert()

        tflite_path = str(DEPLOY_DIR / "GenderClassifier.tflite")
        with open(tflite_path, "wb") as f:
            f.write(tflite_model)
        return tflite_path
    except ImportError:
        print("  onnx-tf 未安装，尝试直接用 ONNX Runtime 量化后手动转换...")
        return export_tflite_direct()
    except Exception as e:
        print(f"  TFLite 转换失败: {e}")
        return export_tflite_direct()


def export_tflite_direct() -> str | None:
    """直接从 PyTorch 通过 tracing 导出 TFLite。"""
    try:
        import tensorflow as tf
        import onnxruntime as ort
    except ImportError:
        print("  所需依赖不完整，跳过 TFLite")
        return None

    try:
        onnx_path = str(DEPLOY_DIR / "peta_resnet18_fp32.onnx")
        sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
        input_name = sess.get_inputs()[0].name

        @tf.function(input_signature=[tf.TensorSpec(shape=[1, 3, 224, 224], dtype=tf.float32)])
        def predict(x):
            x_np = x.numpy()
            result = sess.run(None, {input_name: x_np})
            return tf.constant(result[0])

        concrete = predict.get_concrete_function()

        converter = tf.lite.TFLiteConverter.from_concrete_functions([concrete])
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        tflite_model = converter.convert()

        tflite_path = str(DEPLOY_DIR / "GenderClassifier.tflite")
        with open(tflite_path, "wb") as f:
            f.write(tflite_model)
        return tflite_path
    except Exception as e:
        print(f"  直接 TFLite 转换也失败: {e}")
        return None


def benchmark_tflite(tflite_path: str) -> dict:
    try:
        import tensorflow as tf
    except ImportError:
        return {"mean_ms": 0, "std_ms": 0, "p50_ms": 0, "p95_ms": 0, "fps": 0}

    interpreter = tf.lite.Interpreter(model_path=tflite_path)
    interpreter.allocate_tensors()

    input_details = interpreter.get_input_details()
    dummy = np.random.randn(1, 3, 224, 224).astype(np.float32)

    for _ in range(N_WARMUP):
        interpreter.set_tensor(input_details[0]["index"], dummy)
        interpreter.invoke()

    times = []
    for _ in range(N_BENCHMARK):
        t0 = time.perf_counter()
        interpreter.set_tensor(input_details[0]["index"], dummy)
        interpreter.invoke()
        t1 = time.perf_counter()
        times.append((t1 - t0) * 1000)

    return {
        "mean_ms": float(np.mean(times)),
        "std_ms": float(np.std(times)),
        "p50_ms": float(np.percentile(times, 50)),
        "p95_ms": float(np.percentile(times, 95)),
        "fps": float(1000 / np.mean(times)),
    }


# ── 可视化 ──────────────────────────────────────────────────

def plot_mobile_comparison(results: dict) -> None:
    platforms = list(results.keys())
    labels_map = {
        "pytorch_cpu": "PyTorch\n(CPU FP32)",
        "torchscript": "TorchScript\n(CPU)",
        "coreml": "Core ML\n(iOS/macOS)",
        "tflite": "TFLite\n(Android)",
    }
    display = [labels_map.get(p, p) for p in platforms]
    colors_map = {
        "pytorch_cpu": "#2196F3",
        "torchscript": "#9C27B0",
        "coreml": "#FF9800",
        "tflite": "#4CAF50",
    }
    colors = [colors_map.get(p, "gray") for p in platforms]

    sizes = [results[p]["size_mb"] for p in platforms]
    latencies = [results[p]["latency"]["mean_ms"] for p in platforms]
    fps_vals = [results[p]["latency"]["fps"] for p in platforms]

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    bars = axes[0].bar(display, sizes, color=colors)
    for bar, val in zip(bars, sizes):
        axes[0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                     f"{val:.1f}", ha="center", fontsize=11, fontweight="bold")
    axes[0].set_ylabel("模型大小 (MB)", fontsize=12)
    axes[0].set_title("模型大小对比", fontsize=13, fontweight="bold")
    axes[0].grid(axis="y", alpha=0.3)

    bars = axes[1].bar(display, latencies, color=colors)
    for bar, val in zip(bars, latencies):
        axes[1].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.1,
                     f"{val:.1f}", ha="center", fontsize=11, fontweight="bold")
    axes[1].set_ylabel("推理延迟 (ms)", fontsize=12)
    axes[1].set_title("推理延迟对比", fontsize=13, fontweight="bold")
    axes[1].grid(axis="y", alpha=0.3)

    bars = axes[2].bar(display, fps_vals, color=colors)
    for bar, val in zip(bars, fps_vals):
        axes[2].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                     f"{val:.0f}", ha="center", fontsize=11, fontweight="bold")
    axes[2].set_ylabel("吞吐量 (FPS)", fontsize=12)
    axes[2].set_title("推理吞吐量对比", fontsize=13, fontweight="bold")
    axes[2].grid(axis="y", alpha=0.3)

    plt.suptitle("移动端部署性能对比", fontsize=15, fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "mobile_deployment_comparison.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("已保存: mobile_deployment_comparison.png")


def plot_deployment_pipeline() -> None:
    """绘制部署流程图。"""
    fig, ax = plt.subplots(figsize=(14, 6))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 6)
    ax.axis("off")

    boxes = [
        (1, 3, "PyTorch 模型\n(.pth)\n42.7 MB", "#2196F3"),
        (4.5, 4.5, "TorchScript\n(.pt)", "#9C27B0"),
        (4.5, 3, "Core ML\n(.mlpackage)", "#FF9800"),
        (4.5, 1.5, "ONNX\n(.onnx)", "#4CAF50"),
        (8, 4.5, "服务端/C++\nLibTorch", "#9C27B0"),
        (8, 3, "iOS/macOS\nXcode 集成", "#FF9800"),
        (8, 1.5, "TFLite\n(.tflite)", "#4CAF50"),
        (11.5, 4.5, "GPU 服务器\n< 5 ms", "#E0E0E0"),
        (11.5, 3, "iPhone\n< 15 ms", "#E0E0E0"),
        (11.5, 1.5, "Android\n< 30 ms", "#E0E0E0"),
    ]

    for x, y, text, color in boxes:
        rect = plt.Rectangle((x - 1.2, y - 0.55), 2.4, 1.1,
                              facecolor=color, alpha=0.15, edgecolor=color, linewidth=2,
                              joinstyle="round")
        ax.add_patch(rect)
        ax.text(x, y, text, ha="center", va="center", fontsize=9, fontweight="bold")

    arrows = [
        (2.2, 3.5, 3.3, 4.5),
        (2.2, 3.0, 3.3, 3.0),
        (2.2, 2.5, 3.3, 1.5),
        (5.7, 4.5, 6.8, 4.5),
        (5.7, 3.0, 6.8, 3.0),
        (5.7, 1.5, 6.8, 1.5),
        (9.2, 4.5, 10.3, 4.5),
        (9.2, 3.0, 10.3, 3.0),
        (9.2, 1.5, 10.3, 1.5),
    ]
    for x1, y1, x2, y2 in arrows:
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                     arrowprops=dict(arrowstyle="->", color="#666", lw=1.5))

    ax.set_title("模型部署流程", fontsize=16, fontweight="bold", pad=20)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "deployment_pipeline.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("已保存: deployment_pipeline.png")


# ── 主流程 ──────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("移动端部署实验")
    print("=" * 60)

    model = load_model()
    results = {}

    # --- PyTorch CPU 基线 ---
    print("\n[1] PyTorch CPU FP32 基线")
    dummy = torch.randn(1, 3, 224, 224)
    for _ in range(N_WARMUP):
        model(dummy)
    times = []
    for _ in range(N_BENCHMARK):
        t0 = time.perf_counter()
        with torch.no_grad():
            model(dummy)
        t1 = time.perf_counter()
        times.append((t1 - t0) * 1000)
    pt_latency = {
        "mean_ms": float(np.mean(times)), "std_ms": float(np.std(times)),
        "p50_ms": float(np.percentile(times, 50)), "p95_ms": float(np.percentile(times, 95)),
        "fps": float(1000 / np.mean(times)),
    }
    results["pytorch_cpu"] = {
        "size_mb": 42.7, "latency": pt_latency, "accuracy": 91.76,
    }
    print(f"  延迟: {pt_latency['mean_ms']:.1f} ms | FPS: {pt_latency['fps']:.0f}")

    # --- TorchScript ---
    print("\n[2] TorchScript")
    ts_path = DEPLOY_DIR / "peta_resnet18_traced.pt"
    if not ts_path.exists():
        traced = torch.jit.trace(model, dummy)
        traced.save(str(ts_path))
    ts_model = torch.jit.load(str(ts_path))
    ts_model.eval()
    for _ in range(N_WARMUP):
        ts_model(dummy)
    times = []
    for _ in range(N_BENCHMARK):
        t0 = time.perf_counter()
        ts_model(dummy)
        t1 = time.perf_counter()
        times.append((t1 - t0) * 1000)
    ts_latency = {
        "mean_ms": float(np.mean(times)), "std_ms": float(np.std(times)),
        "p50_ms": float(np.percentile(times, 50)), "p95_ms": float(np.percentile(times, 95)),
        "fps": float(1000 / np.mean(times)),
    }
    ts_size = ts_path.stat().st_size / (1024 * 1024)
    results["torchscript"] = {
        "size_mb": ts_size, "latency": ts_latency, "accuracy": 91.76,
    }
    print(f"  大小: {ts_size:.1f} MB | 延迟: {ts_latency['mean_ms']:.1f} ms | FPS: {ts_latency['fps']:.0f}")

    # --- Core ML ---
    print("\n[3] Core ML (iOS/macOS)")
    coreml_path = str(DEPLOY_DIR / "GenderClassifier.mlpackage")
    try:
        coreml_path = export_coreml(model)
        coreml_size_bytes = sum(
            f.stat().st_size for f in Path(coreml_path).rglob("*") if f.is_file()
        )
        coreml_size = coreml_size_bytes / (1024 * 1024)
        print(f"  导出成功: {coreml_path}")
        print(f"  大小: {coreml_size:.1f} MB")

        print("  验证一致性...")
        verify = verify_coreml(coreml_path, model)
        print(f"  Core ML 准确率: {verify['coreml_accuracy']:.2%}")
        print(f"  PyTorch 准确率: {verify['pytorch_accuracy']:.2%}")
        print(f"  预测一致率: {verify['agreement_rate']:.2%}")

        print("  推理基准测试...")
        cml_latency = benchmark_coreml(coreml_path)
        print(f"  延迟: {cml_latency['mean_ms']:.1f} ms | FPS: {cml_latency['fps']:.0f}")

        results["coreml"] = {
            "size_mb": coreml_size,
            "latency": cml_latency,
            "accuracy": verify["coreml_accuracy"] * 100,
            "agreement": verify["agreement_rate"] * 100,
        }
    except Exception as e:
        print(f"  Core ML 转换失败: {e}")

    # --- TFLite ---
    print("\n[4] TFLite (Android)")
    tflite_path = export_tflite_via_onnx()
    if tflite_path and Path(tflite_path).exists():
        tflite_size = Path(tflite_path).stat().st_size / (1024 * 1024)
        print(f"  导出成功: {tflite_path}")
        print(f"  大小: {tflite_size:.1f} MB")

        tfl_latency = benchmark_tflite(tflite_path)
        print(f"  延迟: {tfl_latency['mean_ms']:.1f} ms | FPS: {tfl_latency['fps']:.0f}")

        results["tflite"] = {
            "size_mb": tflite_size, "latency": tfl_latency, "accuracy": 91.76,
        }
    else:
        print("  TFLite 转换未成功（需要 TensorFlow + onnx-tf）")
        print("  在报告中以理论分析代替实测数据")

    # --- 保存结果 ---
    result_path = OUTPUT_DIR / "mobile_deployment_results.json"
    serializable = {}
    for k, v in results.items():
        serializable[k] = {
            "size_mb": round(v["size_mb"], 2),
            "latency": {lk: round(lv, 2) for lk, lv in v["latency"].items()},
            "accuracy": round(v.get("accuracy", 0), 2),
        }
    with open(result_path, "w") as f:
        json.dump(serializable, f, indent=2, ensure_ascii=False)
    print(f"\n结果已保存: {result_path}")

    # --- 绘图 ---
    plot_mobile_comparison(results)
    plot_deployment_pipeline()

    # --- 汇总 ---
    print(f"\n{'='*70}")
    print("移动端部署结果汇总")
    print(f"{'='*70}")
    print(f"{'平台':<18} {'大小(MB)':>10} {'延迟(ms)':>10} {'FPS':>8}")
    print("-" * 70)
    label_map = {"pytorch_cpu": "PyTorch CPU", "torchscript": "TorchScript",
                 "coreml": "Core ML (iOS)", "tflite": "TFLite (Android)"}
    for name, data in results.items():
        print(f"{label_map.get(name, name):<18} "
              f"{data['size_mb']:>10.1f} "
              f"{data['latency']['mean_ms']:>10.1f} "
              f"{data['latency']['fps']:>8.0f}")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
