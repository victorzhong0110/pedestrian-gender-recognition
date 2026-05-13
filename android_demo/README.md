# 行人性别识别 Android Demo

## 快速开始

1. 用 Android Studio 创建新项目 (Empty Activity, Kotlin, minSdk 24)

2. 添加依赖 (app/build.gradle):
```gradle
dependencies {
    implementation 'com.microsoft.onnxruntime:onnxruntime-android:1.26.0'
}
```

3. 复制模型文件:
   将 `outputs/deploy/GenderClassifier.onnx` 复制到 `app/src/main/assets/`

4. 复制 `GenderClassifier.kt` 到项目中

5. 在 Activity 中使用:
```kotlin
val classifier = GenderClassifier(this)
val result = classifier.predict(bitmap)
// result.label = "男性" 或 "女性"
// result.confidence = 0.0 ~ 1.0
classifier.close()
```

## 模型信息

| 项目 | 值 |
|------|-----|
| 模型格式 | ONNX (FP32) |
| 模型大小 | ~43 MB |
| 输入尺寸 | 1×3×224×224 (NCHW, RGB, ImageNet 归一化) |
| 输出 | 2 维 logits [female, male] |
| 预期延迟 | 30-50 ms (中端手机 CPU) |
