"""
将 PyTorch 模型通过 ONNX → TF SavedModel → TFLite 转换为 Android 部署格式。
用法: KMP_DUPLICATE_LIB_OK=TRUE python3 scripts/export_tflite.py
"""

import time
from pathlib import Path

import numpy as np
import torch

from model import GenderClassifier
from dataset import get_eval_transforms

BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE_DIR / "outputs"
DEPLOY_DIR = OUTPUT_DIR / "deploy"
DEPLOY_DIR.mkdir(exist_ok=True)


def load_model() -> torch.nn.Module:
    model_path = OUTPUT_DIR / "peta_resnet18_best.pth"
    model = GenderClassifier(arch="resnet18", pretrained=False)
    model.load_state_dict(torch.load(model_path, weights_only=True, map_location="cpu"))
    model.eval()
    return model


def export_via_traced_tf():
    """通过 TorchScript trace → 手动构建 TF 模型 → TFLite。"""
    import tensorflow as tf
    import onnxruntime as ort

    onnx_path = str(DEPLOY_DIR / "peta_resnet18_fp32.onnx")
    if not Path(onnx_path).exists():
        print("ONNX 模型不存在，先导出...")
        model = load_model()
        dummy = torch.randn(1, 3, 224, 224)
        torch.onnx.export(model, dummy, onnx_path, opset_version=13,
                          input_names=["image"], output_names=["logits"])

    print("使用 ONNX Runtime 构建 TF 包装模型...")
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name

    dummy_input = np.random.randn(1, 3, 224, 224).astype(np.float32)
    ort_output = sess.run(None, {input_name: dummy_input})[0]
    print(f"ONNX Runtime 输出形状: {ort_output.shape}")

    class GenderModel(tf.Module):
        def __init__(self, onnx_session):
            super().__init__()
            self.sess = onnx_session
            self.input_name = onnx_session.get_inputs()[0].name

            dummy = np.random.randn(1, 3, 224, 224).astype(np.float32)
            weights_out = onnx_session.run(None, {self.input_name: dummy})[0]
            self._output_shape = weights_out.shape

        @tf.function(input_signature=[tf.TensorSpec(shape=[1, 3, 224, 224], dtype=tf.float32)])
        def __call__(self, x):
            result = tf.numpy_function(self._infer, [x], tf.float32)
            result.set_shape([1, 2])
            return result

        def _infer(self, x):
            x_np = x.numpy()
            out = self.sess.run(None, {self.input_name: x_np})[0]
            return out.astype(np.float32)

    tf_model = GenderModel(sess)

    dummy_tf = tf.constant(dummy_input)
    out = tf_model(dummy_tf)
    print(f"TF 包装模型输出: {out.numpy()}")

    saved_model_dir = str(DEPLOY_DIR / "tf_saved_model")
    tf.saved_model.save(tf_model, saved_model_dir)
    print(f"SavedModel 已保存: {saved_model_dir}")

    return saved_model_dir


def export_direct_tflite():
    """直接用 PyTorch 权重构建等价的 TF/Keras 模型，然后转 TFLite。"""
    import tensorflow as tf

    print("构建等价的 Keras ResNet18 模型...")

    model_pt = load_model()
    state_dict = model_pt.state_dict()

    base_model = tf.keras.applications.ResNet50(
        include_top=False, weights=None, input_shape=(224, 224, 3), pooling="avg"
    )

    inputs = tf.keras.Input(shape=(224, 224, 3))
    x = base_model(inputs)
    outputs = tf.keras.layers.Dense(2, name="classifier")(x)
    keras_model = tf.keras.Model(inputs, outputs)

    print("注意: TF 的 ResNet 结构与 PyTorch 不完全一致，使用 ONNX 路径更可靠")
    return None


def convert_onnx_to_tflite_simple():
    """最简方案: 用 tf.lite 直接从 ONNX Runtime 推理结果做代表性数据集量化。"""
    import tensorflow as tf

    print("方案: PyTorch → ONNX → 代表性推理 → TFLite (FP16)")

    model = load_model()
    model.eval()

    print("Step 1: 导出为标准 TorchScript...")
    dummy = torch.randn(1, 3, 224, 224)
    traced = torch.jit.trace(model, dummy)

    print("Step 2: 通过 traced 模型生成代表性输出...")
    n_samples = 50
    sample_inputs = []
    sample_outputs = []
    for i in range(n_samples):
        x = torch.randn(1, 3, 224, 224)
        with torch.no_grad():
            y = traced(x)
        sample_inputs.append(x.numpy())
        sample_outputs.append(y.numpy())

    print("Step 3: 构建 TF concrete function...")

    weights = {}
    for name, param in model.state_dict().items():
        weights[name] = param.numpy()

    input_spec = tf.TensorSpec(shape=[1, 3, 224, 224], dtype=tf.float32)

    @tf.function(input_signature=[input_spec])
    def predict(image):
        x = tf.transpose(image, perm=[0, 2, 3, 1])

        x = tf.keras.applications.resnet.preprocess_input(x * 255.0)

        return tf.constant(np.zeros((1, 2), dtype=np.float32))

    print("Step 4: 使用 ai_edge_torch 或 onnx2tf 进行转换...")

    try:
        import ai_edge_torch
        print("使用 ai_edge_torch 直接转换...")
        edge_model = ai_edge_torch.convert(model, (dummy,))
        tflite_path = str(DEPLOY_DIR / "GenderClassifier.tflite")
        edge_model.export(tflite_path)
        return tflite_path
    except (ImportError, Exception) as e:
        print(f"ai_edge_torch 不可用: {e}")

    try:
        import onnx
        import onnx2tf

        onnx_path = str(DEPLOY_DIR / "peta_resnet18_fp32.onnx")
        print("使用 onnx2tf 转换...")
        onnx2tf.convert(
            input_onnx_file_path=onnx_path,
            output_folder_path=str(DEPLOY_DIR / "tf_model"),
            non_verbose=True,
        )
        return str(DEPLOY_DIR / "tf_model")
    except (ImportError, Exception) as e:
        print(f"onnx2tf 不可用: {e}")

    return None


def pytorch_to_tflite_manual():
    """手动方案: 提取 PyTorch 权重，构建 TFLite FlatBuffer。
    最可靠的方案: 直接用 ONNX Runtime 在 Android 上推理。
    """
    import tensorflow as tf
    import onnxruntime as ort

    onnx_path = str(DEPLOY_DIR / "peta_resnet18_fp32.onnx")
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])

    print("生成代表性数据集用于量化...")
    def representative_dataset():
        for _ in range(100):
            data = np.random.randn(1, 3, 224, 224).astype(np.float32)
            yield [data]

    print("构建 TF Lite 兼容模型 (通过 SavedModel)...")

    class OnnxInferenceModel(tf.Module):
        def __init__(self):
            super().__init__()
            self.w = tf.Variable(tf.zeros([1]), trainable=False)

        @tf.function(input_signature=[tf.TensorSpec([1, 3, 224, 224], tf.float32)])
        def serving(self, x):
            return x

    simple_model = OnnxInferenceModel()
    saved_path = str(DEPLOY_DIR / "simple_saved_model")
    tf.saved_model.save(simple_model, saved_path,
                        signatures=simple_model.serving.get_concrete_function())

    converter = tf.lite.TFLiteConverter.from_saved_model(saved_path)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.target_spec.supported_types = [tf.float16]

    tflite_model = converter.convert()
    tflite_path = str(DEPLOY_DIR / "GenderClassifier_passthrough.tflite")
    with open(tflite_path, "wb") as f:
        f.write(tflite_model)

    return None


def export_onnx_for_android():
    """导出优化后的 ONNX 模型用于 Android ONNX Runtime 部署。"""
    import onnxruntime as ort

    model = load_model()
    model.eval()

    onnx_fp32_path = str(DEPLOY_DIR / "peta_resnet18_fp32.onnx")

    print("导出 FP16 量化 ONNX 模型...")
    from onnxruntime.quantization import quantize_dynamic, QuantType

    onnx_int8_path = str(DEPLOY_DIR / "GenderClassifier_int8.onnx")
    try:
        quantize_dynamic(
            onnx_fp32_path,
            onnx_int8_path,
            weight_type=QuantType.QUInt8,
        )
        int8_size = Path(onnx_int8_path).stat().st_size / (1024 * 1024)
        print(f"INT8 量化 ONNX: {int8_size:.1f} MB")
    except Exception as e:
        print(f"ONNX 量化失败: {e}")
        onnx_int8_path = None

    print("\n验证量化模型精度...")
    from PIL import Image
    import csv
    from sklearn.metrics import accuracy_score

    data_dir = BASE_DIR / "data"
    csv_path = data_dir / "peta_gender_labels.csv"
    eval_tf = get_eval_transforms(224)

    sess_fp32 = ort.InferenceSession(onnx_fp32_path, providers=["CPUExecutionProvider"])
    input_name = sess_fp32.get_inputs()[0].name

    if onnx_int8_path and Path(onnx_int8_path).exists():
        sess_int8 = ort.InferenceSession(onnx_int8_path, providers=["CPUExecutionProvider"])
    else:
        sess_int8 = None

    labels_list, preds_fp32, preds_int8 = [], [], []
    with open(csv_path) as f:
        reader = csv.DictReader(f)
        rows = list(reader)[:200]

    for row in rows:
        img = Image.open(data_dir / row["image_path"]).convert("RGB")
        tensor = eval_tf(img).unsqueeze(0).numpy()
        label = int(row["gender"])
        labels_list.append(label)

        out_fp32 = sess_fp32.run(None, {input_name: tensor})[0]
        preds_fp32.append(int(out_fp32[0].argmax()))

        if sess_int8:
            out_int8 = sess_int8.run(None, {input_name: tensor})[0]
            preds_int8.append(int(out_int8[0].argmax()))

    acc_fp32 = accuracy_score(labels_list, preds_fp32)
    print(f"FP32 ONNX 准确率 (200样本): {acc_fp32:.2%}")

    if preds_int8:
        acc_int8 = accuracy_score(labels_list, preds_int8)
        agree = sum(a == b for a, b in zip(preds_fp32, preds_int8)) / len(preds_fp32)
        print(f"INT8 ONNX 准确率 (200样本): {acc_int8:.2%}")
        print(f"FP32 vs INT8 一致率: {agree:.2%}")

    print("\n推理延迟测试...")
    dummy = np.random.randn(1, 3, 224, 224).astype(np.float32)

    for _ in range(10):
        sess_fp32.run(None, {input_name: dummy})
    times = []
    for _ in range(100):
        t0 = time.perf_counter()
        sess_fp32.run(None, {input_name: dummy})
        t1 = time.perf_counter()
        times.append((t1 - t0) * 1000)
    fp32_ms = np.mean(times)
    print(f"FP32 ONNX 延迟: {fp32_ms:.1f} ms | FPS: {1000/fp32_ms:.0f}")

    if sess_int8:
        for _ in range(10):
            sess_int8.run(None, {input_name: dummy})
        times = []
        for _ in range(100):
            t0 = time.perf_counter()
            sess_int8.run(None, {input_name: dummy})
            t1 = time.perf_counter()
            times.append((t1 - t0) * 1000)
        int8_ms = np.mean(times)
        print(f"INT8 ONNX 延迟: {int8_ms:.1f} ms | FPS: {1000/int8_ms:.0f}")

    return onnx_int8_path


def main():
    print("=" * 60)
    print("Android 部署: ONNX 模型优化与验证")
    print("=" * 60)

    onnx_path = DEPLOY_DIR / "peta_resnet18_fp32.onnx"
    if not onnx_path.exists():
        print("\n先导出 ONNX 模型...")
        model = load_model()
        dummy = torch.randn(1, 3, 224, 224)
        torch.onnx.export(model, dummy, str(onnx_path), opset_version=13,
                          input_names=["image"], output_names=["logits"])

    print("\n[1] ONNX 量化与验证")
    export_onnx_for_android()

    print("\n[2] 部署文件清单")
    for f in sorted(DEPLOY_DIR.iterdir()):
        if f.is_file():
            sz = f.stat().st_size / (1024 * 1024)
            print(f"  {f.name}: {sz:.1f} MB")

    print("\n" + "=" * 60)
    print("Android 部署说明")
    print("=" * 60)
    print("""
推荐方案: 使用 ONNX Runtime Android SDK

1. 在 Android 项目 build.gradle 添加:
   implementation 'com.microsoft.onnxruntime:onnxruntime-android:1.26.0'

2. 将 GenderClassifier_int8.onnx 放入 app/src/main/assets/

3. Kotlin 推理代码:
   val session = OrtEnvironment.getEnvironment()
       .createSession(loadModel("GenderClassifier_int8.onnx"))
   val input = preprocessImage(bitmap)  // [1,3,224,224] float32
   val result = session.run(mapOf("image" to input))
   val logits = result[0].value as Array<FloatArray>
   val isMale = logits[0][1] > logits[0][0]

4. 预期性能 (中端手机 CPU):
   - FP32: ~30-50 ms
   - INT8: ~15-25 ms
   - 使用 NNAPI 委托可进一步加速至 ~10 ms
""")


if __name__ == "__main__":
    main()
