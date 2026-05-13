package com.example.genderclassifier

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.ImageDecoder
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.provider.MediaStore
import android.view.View
import android.widget.FrameLayout
import android.widget.ImageView
import android.widget.ScrollView
import android.widget.TextView
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import androidx.core.content.FileProvider
import com.google.android.material.button.MaterialButton
import com.google.android.material.card.MaterialCardView
import java.io.File
import java.text.DecimalFormat
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

class MainActivity : AppCompatActivity() {

    private lateinit var imageView: ImageView
    private lateinit var placeholderText: TextView
    private lateinit var resultCard: MaterialCardView
    private lateinit var resultGender: TextView
    private lateinit var resultConfidence: TextView
    private lateinit var resultTime: TextView
    private lateinit var loadingOverlay: FrameLayout
    private lateinit var btnPickImage: MaterialButton
    private lateinit var btnTakePhoto: MaterialButton
    private lateinit var debugScrollView: ScrollView
    private lateinit var debugText: TextView

    private var classifier: GenderClassifier? = null
    private var cameraImageUri: Uri? = null
    private val debugLog = StringBuilder()

    private val pickImageLauncher = registerForActivityResult(
        ActivityResultContracts.GetContent()
    ) { uri ->
        if (uri != null) {
            handleImageUri(uri)
        }
    }

    private val takePictureLauncher = registerForActivityResult(
        ActivityResultContracts.TakePicture()
    ) { success ->
        if (success) {
            cameraImageUri?.let { handleImageUri(it) }
        }
    }

    private val cameraPermissionLauncher = registerForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { granted ->
        if (granted) {
            launchCamera()
        } else {
            Toast.makeText(this, "需要相机权限才能拍照", Toast.LENGTH_SHORT).show()
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        imageView = findViewById(R.id.imageView)
        placeholderText = findViewById(R.id.placeholderText)
        resultCard = findViewById(R.id.resultCard)
        resultGender = findViewById(R.id.resultGender)
        resultConfidence = findViewById(R.id.resultConfidence)
        resultTime = findViewById(R.id.resultTime)
        loadingOverlay = findViewById(R.id.loadingOverlay)
        btnPickImage = findViewById(R.id.btnPickImage)
        btnTakePhoto = findViewById(R.id.btnTakePhoto)
        debugScrollView = findViewById(R.id.debugScrollView)
        debugText = findViewById(R.id.debugText)

        btnPickImage.setOnClickListener { pickImageLauncher.launch("image/*") }
        btnTakePhoto.setOnClickListener { requestCameraPermission() }

        showDebugPanel()
        appendDebug("=== 行人性别识别 调试日志 ===")
        appendDebug("Android ${Build.VERSION.RELEASE} (API ${Build.VERSION.SDK_INT})")
        appendDebug("设备: ${Build.MANUFACTURER} ${Build.MODEL}")
        appendDebug("ABI: ${Build.SUPPORTED_ABIS.joinToString()}")
        val rt = Runtime.getRuntime()
        appendDebug("内存: max=${rt.maxMemory()/1024/1024}MB, total=${rt.totalMemory()/1024/1024}MB, free=${rt.freeMemory()/1024/1024}MB")
        appendDebug("---")

        initClassifier()
    }

    override fun onDestroy() {
        super.onDestroy()
        classifier?.close()
    }

    private fun showDebugPanel() {
        debugScrollView.visibility = View.VISIBLE
        findViewById<FrameLayout>(R.id.imageContainer).visibility = View.GONE
        resultCard.visibility = View.GONE
    }

    private fun hideDebugPanel() {
        debugScrollView.visibility = View.GONE
        findViewById<FrameLayout>(R.id.imageContainer).visibility = View.VISIBLE
    }

    private fun appendDebug(msg: String) {
        val ts = SimpleDateFormat("HH:mm:ss.SSS", Locale.US).format(Date())
        val line = "[$ts] $msg\n"
        if (Thread.currentThread() == mainLooper.thread) {
            debugLog.append(line)
            debugText.text = debugLog.toString()
            debugScrollView.post { debugScrollView.fullScroll(View.FOCUS_DOWN) }
        } else {
            runOnUiThread {
                debugLog.append(line)
                debugText.text = debugLog.toString()
                debugScrollView.post { debugScrollView.fullScroll(View.FOCUS_DOWN) }
            }
        }
    }

    private fun initClassifier() {
        appendDebug("开始加载模型...")

        Thread {
            try {
                val c = GenderClassifier.create(applicationContext) { msg ->
                    appendDebug(msg)
                }
                runOnUiThread {
                    classifier = c
                    appendDebug(">>> 模型已就绪，可以开始识别 <<<")
                    hideDebugPanel()
                    Toast.makeText(this, "模型加载完成", Toast.LENGTH_SHORT).show()
                }
            } catch (e: Throwable) {
                val stackTrace = e.stackTraceToString().take(2000)
                appendDebug("!!! 模型加载失败 !!!")
                appendDebug("错误类型: ${e.javaClass.name}")
                appendDebug("错误消息: ${e.message}")
                if (e.cause != null) {
                    appendDebug("原因: ${e.cause?.javaClass?.name}: ${e.cause?.message}")
                }
                appendDebug("--- 堆栈跟踪 ---")
                appendDebug(stackTrace)
                runOnUiThread {
                    Toast.makeText(this, "模型加载失败，请查看屏幕日志", Toast.LENGTH_LONG).show()
                }
            }
        }.start()
    }

    private fun requestCameraPermission() {
        when {
            ContextCompat.checkSelfPermission(
                this, Manifest.permission.CAMERA
            ) == PackageManager.PERMISSION_GRANTED -> launchCamera()
            else -> cameraPermissionLauncher.launch(Manifest.permission.CAMERA)
        }
    }

    private fun launchCamera() {
        val photoFile = File(cacheDir, "camera_photo_${System.currentTimeMillis()}.jpg")
        cameraImageUri = FileProvider.getUriForFile(
            this,
            "${packageName}.fileprovider",
            photoFile
        )
        takePictureLauncher.launch(cameraImageUri!!)
    }

    private fun handleImageUri(uri: Uri) {
        try {
            val bitmap = loadBitmapFromUri(uri) ?: run {
                Toast.makeText(this, "无法加载图片", Toast.LENGTH_SHORT).show()
                return
            }
            displayImage(bitmap)
            runInference(bitmap)
        } catch (e: Exception) {
            Toast.makeText(this, "处理图片出错: ${e.message}", Toast.LENGTH_SHORT).show()
        }
    }

    private fun loadBitmapFromUri(uri: Uri): Bitmap? {
        return if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
            val source = ImageDecoder.createSource(contentResolver, uri)
            ImageDecoder.decodeBitmap(source) { decoder, _, _ ->
                decoder.allocator = ImageDecoder.ALLOCATOR_SOFTWARE
                decoder.isMutableRequired = true
            }
        } else {
            @Suppress("DEPRECATION")
            MediaStore.Images.Media.getBitmap(contentResolver, uri)
        }
    }

    private fun displayImage(bitmap: Bitmap) {
        imageView.setImageBitmap(bitmap)
        placeholderText.visibility = View.GONE
    }

    private fun runInference(bitmap: Bitmap) {
        val currentClassifier = classifier
        if (currentClassifier == null) {
            Toast.makeText(this, "模型尚未加载完成，请稍候", Toast.LENGTH_SHORT).show()
            return
        }

        showLoading(true)

        Thread {
            try {
                val result = currentClassifier.classify(bitmap)
                runOnUiThread {
                    showLoading(false)
                    displayResult(result)
                }
            } catch (e: Exception) {
                runOnUiThread {
                    showLoading(false)
                    Toast.makeText(
                        this,
                        "识别失败: ${e.message}",
                        Toast.LENGTH_LONG
                    ).show()
                }
            }
        }.start()
    }

    private fun displayResult(result: ClassificationResult) {
        val pctFormat = DecimalFormat("0.0")
        val confidencePct = pctFormat.format(result.confidence * 100)

        resultGender.text = result.gender
        resultConfidence.text = "置信度: ${confidencePct}%"
        resultTime.text = "推理耗时: ${result.inferenceTimeMs}ms"
        resultCard.visibility = View.VISIBLE
    }

    private fun showLoading(show: Boolean) {
        loadingOverlay.visibility = if (show) View.VISIBLE else View.GONE
        btnPickImage.isEnabled = !show
        btnTakePhoto.isEnabled = !show
    }
}
