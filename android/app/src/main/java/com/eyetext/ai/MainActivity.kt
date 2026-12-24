package com.eyetext.ai

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.os.Bundle
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageCapture
import androidx.camera.core.ImageCaptureException
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.core.content.ContextCompat
import com.eyetext.ai.databinding.ActivityMainBinding
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.text.TextRecognition
import com.google.mlkit.vision.text.latin.TextRecognizerOptions
import java.nio.ByteBuffer
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors

/**
 * EyeText AI — Phase 9 Android Prototype.
 *
 * Uses CameraX for high-resolution eye capture, applies corneal ROI cropping,
 * radial distortion unwarping, and contrast normalization, then runs on-device
 * Google ML Kit Text Recognition.
 */
class MainActivity : AppCompatActivity() {

    private lateinit var binding: ActivityMainBinding
    private lateinit var cameraExecutor: ExecutorService
    private var imageCapture: ImageCapture? = null
    private val textRecognizer = TextRecognition.getClient(TextRecognizerOptions.DEFAULT_OPTIONS)

    private val cameraPermissionLauncher =
        registerForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
            if (granted) startCamera() else {
                Toast.makeText(this, "Camera permission is required for EyeText AI.", Toast.LENGTH_LONG).show()
            }
        }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        binding = ActivityMainBinding.inflate(layoutInflater)
        setContentView(binding.root)

        cameraExecutor = Executors.newSingleThreadExecutor()

        binding.captureButton.setOnClickListener { captureAndAnalyze() }

        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA)
            == PackageManager.PERMISSION_GRANTED
        ) {
            startCamera()
        } else {
            cameraPermissionLauncher.launch(Manifest.permission.CAMERA)
        }
    }

    private fun startCamera() {
        val providerFuture = ProcessCameraProvider.getInstance(this)
        providerFuture.addListener({
            val cameraProvider = providerFuture.get()
            val preview = Preview.Builder().build().also {
                it.surfaceProvider = binding.previewView.surfaceProvider
            }
            imageCapture = ImageCapture.Builder()
                .setCaptureMode(ImageCapture.CAPTURE_MODE_MAXIMIZE_QUALITY)
                .build()

            cameraProvider.unbindAll()
            cameraProvider.bindToLifecycle(
                this,
                CameraSelector.DEFAULT_BACK_CAMERA,
                preview,
                imageCapture
            )
            binding.statusText.text = "Align eye inside box and tap Capture & Read"
        }, ContextCompat.getMainExecutor(this))
    }

    private fun captureAndAnalyze() {
        val capture = imageCapture ?: return
        val mirror = binding.mirrorSwitch.isChecked
        binding.statusText.text = "Capturing & reconstructing reflection..."

        capture.takePicture(
            cameraExecutor,
            object : ImageCapture.OnImageCapturedCallback() {
                override fun onCaptureSuccess(image: ImageProxy) {
                    val bitmap = imageProxyToBitmap(image)
                    image.close()

                    if (bitmap == null) {
                        runOnUiThread { binding.statusText.text = "Failed to decode frame." }
                        return
                    }

                    val sharpness = CornealImageProcessor.computeSharpness(bitmap)
                    val processed = CornealImageProcessor.preprocessForOcr(
                        source = bitmap,
                        unwarpK1 = -0.10f,
                        mirrorFlip = mirror
                    )

                    val inputImage = InputImage.fromBitmap(processed, 0)
                    textRecognizer.process(inputImage)
                        .addOnSuccessListener { result ->
                            val clean = result.text.trim().replace(Regex("\\s+"), " ")
                            runOnUiThread {
                                binding.patchPreview.setImageBitmap(processed)
                                binding.ocrResultText.text = clean.ifEmpty { "(no confident text)" }
                                binding.statusText.text = "Sharpness: %.0f | On-device ML Kit OCR".format(sharpness)
                            }
                        }
                        .addOnFailureListener { exc ->
                            runOnUiThread {
                                binding.statusText.text = "OCR failed: ${exc.localizedMessage}"
                            }
                        }
                }

                override fun onError(exception: ImageCaptureException) {
                    runOnUiThread {
                        binding.statusText.text = "Capture error: ${exception.localizedMessage}"
                    }
                }
            }
        )
    }

    private fun imageProxyToBitmap(image: ImageProxy): Bitmap? {
        val buffer: ByteBuffer = image.planes[0].buffer
        val bytes = ByteArray(buffer.remaining())
        buffer.get(bytes)
        return BitmapFactory.decodeByteArray(bytes, 0, bytes.size)
    }

    override fun onDestroy() {
        super.onDestroy()
        textRecognizer.close()
        cameraExecutor.shutdown()
    }
}
