package com.example.genderclassifier

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.graphics.Bitmap
import java.io.File
import java.io.FileOutputStream
import java.nio.FloatBuffer
import kotlin.math.exp

data class ClassificationResult(
    val gender: String,
    val confidence: Float,
    val inferenceTimeMs: Long
)

class GenderClassifier private constructor(
    private val ortEnvironment: OrtEnvironment,
    private val ortSession: OrtSession
) {

    companion object {
        private const val MODEL_FILENAME = "GenderClassifier.onnx"
        private const val INPUT_SIZE = 224
        private val MEAN = floatArrayOf(0.485f, 0.456f, 0.406f)
        private val STD = floatArrayOf(0.229f, 0.224f, 0.225f)
        private val LABELS = arrayOf("女性", "男性")

        fun create(context: Context, log: (String) -> Unit): GenderClassifier {
            val t0 = System.currentTimeMillis()

            log("[1/5] 检查模型文件...")
            val modelFile = File(context.filesDir, MODEL_FILENAME)
            log("  目标路径: ${modelFile.absolutePath}")

            if (!modelFile.exists()) {
                log("[2/5] 从 assets 复制模型到本地存储...")
                try {
                    val assetList = context.assets.list("") ?: emptyArray()
                    log("  assets 文件列表: ${assetList.joinToString()}")
                    if (MODEL_FILENAME !in assetList) {
                        throw RuntimeException("ERR_ASSET_NOT_FOUND: assets 中不存在 $MODEL_FILENAME")
                    }
                    context.assets.open(MODEL_FILENAME).use { input ->
                        val available = input.available()
                        log("  asset 大小(available): ${available / 1024 / 1024}MB ($available bytes)")
                        FileOutputStream(modelFile).use { output ->
                            val buf = ByteArray(65536)
                            var total = 0L
                            var n: Int
                            while (input.read(buf).also { n = it } != -1) {
                                output.write(buf, 0, n)
                                total += n
                            }
                            output.flush()
                            log("  复制完成: ${total / 1024 / 1024}MB ($total bytes)")
                        }
                    }
                } catch (e: Throwable) {
                    modelFile.delete()
                    throw RuntimeException("ERR_COPY_ASSET: ${e.javaClass.simpleName}: ${e.message}", e)
                }
            } else {
                log("[2/5] 模型文件已存在, 跳过复制")
            }

            val fileSize = modelFile.length()
            log("[3/5] 本地模型文件大小: ${fileSize / 1024 / 1024}MB ($fileSize bytes)")
            if (fileSize < 1_000_000) {
                throw RuntimeException("ERR_FILE_TOO_SMALL: 模型文件仅 $fileSize bytes, 可能复制不完整")
            }

            log("[4/5] 创建 ONNX Runtime 环境...")
            val env: OrtEnvironment
            try {
                env = OrtEnvironment.getEnvironment()
                log("  OrtEnvironment OK")
            } catch (e: Throwable) {
                throw RuntimeException("ERR_ORT_ENV: ${e.javaClass.simpleName}: ${e.message}", e)
            }

            log("[5/5] 创建推理会话 (这步可能较慢)...")
            val session: OrtSession
            try {
                session = env.createSession(modelFile.absolutePath)
                log("  OrtSession OK")
            } catch (e: Throwable) {
                throw RuntimeException("ERR_ORT_SESSION: ${e.javaClass.simpleName}: ${e.message}", e)
            }

            val elapsed = System.currentTimeMillis() - t0
            log("✓ 模型加载完成, 耗时 ${elapsed}ms")

            return GenderClassifier(env, session)
        }
    }

    fun classify(bitmap: Bitmap): ClassificationResult {
        val startTime = System.currentTimeMillis()

        val resized = Bitmap.createScaledBitmap(bitmap, INPUT_SIZE, INPUT_SIZE, true)
        val inputTensor = preprocessImage(resized)
        if (resized !== bitmap) {
            resized.recycle()
        }

        val inputName = ortSession.inputNames.first()
        val shape = longArrayOf(1L, 3L, INPUT_SIZE.toLong(), INPUT_SIZE.toLong())
        val onnxTensor = OnnxTensor.createTensor(ortEnvironment, inputTensor, shape)

        val output = ortSession.run(mapOf(inputName to onnxTensor))
        val logits = (output[0].value as Array<FloatArray>)[0]

        onnxTensor.close()
        output.close()

        val probabilities = softmax(logits)
        val predictedIndex = probabilities.indices.maxByOrNull { probabilities[it] } ?: 0
        val confidence = probabilities[predictedIndex]
        val gender = LABELS[predictedIndex]

        val inferenceTime = System.currentTimeMillis() - startTime

        return ClassificationResult(
            gender = gender,
            confidence = confidence,
            inferenceTimeMs = inferenceTime
        )
    }

    fun close() {
        ortSession.close()
        ortEnvironment.close()
    }

    private fun preprocessImage(bitmap: Bitmap): FloatBuffer {
        val pixels = IntArray(INPUT_SIZE * INPUT_SIZE)
        bitmap.getPixels(pixels, 0, INPUT_SIZE, 0, 0, INPUT_SIZE, INPUT_SIZE)

        val buffer = FloatBuffer.allocate(1 * 3 * INPUT_SIZE * INPUT_SIZE)

        for (c in 0 until 3) {
            for (i in pixels.indices) {
                val pixel = pixels[i]
                val channelValue = when (c) {
                    0 -> (pixel shr 16 and 0xFF) / 255.0f
                    1 -> (pixel shr 8 and 0xFF) / 255.0f
                    2 -> (pixel and 0xFF) / 255.0f
                    else -> 0f
                }
                buffer.put((channelValue - MEAN[c]) / STD[c])
            }
        }
        buffer.rewind()
        return buffer
    }

    private fun softmax(logits: FloatArray): FloatArray {
        val maxLogit = logits.max()
        val exps = logits.map { exp((it - maxLogit).toDouble()).toFloat() }
        val sumExps = exps.sum()
        return exps.map { it / sumExps }.toFloatArray()
    }
}
