package com.example.genderclassifier

import ai.onnxruntime.*
import android.content.Context
import android.graphics.Bitmap
import java.nio.FloatBuffer

data class GenderResult(
    val label: String,
    val confidence: Float,
    val isMale: Boolean,
    val inferenceTimeMs: Long
)

class GenderClassifier(context: Context) {

    private val env = OrtEnvironment.getEnvironment()
    private val session: OrtSession

    // ImageNet 归一化参数
    private val mean = floatArrayOf(0.485f, 0.456f, 0.406f)
    private val std = floatArrayOf(0.229f, 0.224f, 0.225f)

    init {
        val modelBytes = context.assets.open("GenderClassifier.onnx").readBytes()
        session = env.createSession(modelBytes)
    }

    fun predict(bitmap: Bitmap): GenderResult {
        val startTime = System.currentTimeMillis()

        // 缩放到 224x224
        val resized = Bitmap.createScaledBitmap(bitmap, 224, 224, true)

        // 转为 NCHW 格式并归一化
        val inputBuffer = FloatBuffer.allocate(1 * 3 * 224 * 224)
        val pixels = IntArray(224 * 224)
        resized.getPixels(pixels, 0, 224, 0, 0, 224, 224)

        for (c in 0..2) {
            for (i in pixels.indices) {
                val pixel = pixels[i]
                val value = when (c) {
                    0 -> ((pixel shr 16) and 0xFF) / 255.0f  // R
                    1 -> ((pixel shr 8) and 0xFF) / 255.0f   // G
                    2 -> (pixel and 0xFF) / 255.0f            // B
                    else -> 0f
                }
                inputBuffer.put((value - mean[c]) / std[c])
            }
        }
        inputBuffer.rewind()

        // 推理
        val inputTensor = OnnxTensor.createTensor(
            env, inputBuffer, longArrayOf(1, 3, 224, 224)
        )
        val output = session.run(mapOf("image" to inputTensor))
        val logits = (output[0].value as Array<FloatArray>)[0]

        // Softmax
        val maxLogit = maxOf(logits[0], logits[1])
        val exp0 = Math.exp((logits[0] - maxLogit).toDouble()).toFloat()
        val exp1 = Math.exp((logits[1] - maxLogit).toDouble()).toFloat()
        val sum = exp0 + exp1
        val probFemale = exp0 / sum
        val probMale = exp1 / sum

        val isMale = probMale > probFemale
        val confidence = if (isMale) probMale else probFemale
        val label = if (isMale) "男性" else "女性"

        val inferenceTime = System.currentTimeMillis() - startTime

        inputTensor.close()
        output.close()

        return GenderResult(label, confidence, isMale, inferenceTime)
    }

    fun close() {
        session.close()
        env.close()
    }
}
