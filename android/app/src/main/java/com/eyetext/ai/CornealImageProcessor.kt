package com.eyetext.ai

import android.graphics.Bitmap
import android.graphics.Color
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * EyeText AI — On-device Corneal Reflection Preprocessor (Phase 9).
 *
 * Mirrors the Python Phase 4–5 pipeline on Android without requiring native
 * OpenCV JNI binaries for the initial PoC:
 *   1. Crop center corneal ROI (matching the camera alignment overlay).
 *   2. Optional horizontal mirror flip (for mirrored corneal optics).
 *   3. Inverse radial distortion correction (`unwarpK1`) for convex cornea.
 *   4. Contrast stretch / luminance enhancement for Google ML Kit OCR.
 */
object CornealImageProcessor {

    fun preprocessForOcr(
        source: Bitmap,
        roiWidthRatio: Float = 0.56f,
        roiHeightRatio: Float = 0.30f,
        unwarpK1: Float = -0.10f,
        mirrorFlip: Boolean = false
    ): Bitmap {
        val cropped = cropCenterRoi(source, roiWidthRatio, roiHeightRatio)
        val oriented = if (mirrorFlip) flipHorizontal(cropped) else cropped
        val unwarped = if (kotlin.math.abs(unwarpK1) > 0.001f) {
            radialUnwarp(oriented, unwarpK1)
        } else {
            oriented
        }
        return stretchContrastGrayscale(unwarped)
    }

    fun cropCenterRoi(src: Bitmap, widthRatio: Float, heightRatio: Float): Bitmap {
        val cw = max(32, (src.width * widthRatio).roundToInt()).coerceAtMost(src.width)
        val ch = max(32, (src.height * heightRatio).roundToInt()).coerceAtMost(src.height)
        val x = (src.width - cw) / 2
        val y = (src.height - ch) / 2
        return Bitmap.createBitmap(src, x, y, cw, ch)
    }

    fun flipHorizontal(src: Bitmap): Bitmap {
        val matrix = android.graphics.Matrix().apply { postScale(-1f, 1f, src.width / 2f, src.height / 2f) }
        return Bitmap.createBitmap(src, 0, 0, src.width, src.height, matrix, true)
    }

    fun radialUnwarp(src: Bitmap, k1: Float): Bitmap {
        val w = src.width
        val h = src.height
        val dst = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
        val srcPixels = IntArray(w * h)
        val dstPixels = IntArray(w * h)
        src.getPixels(srcPixels, 0, w, 0, 0, w, h)

        val cx = (w - 1) / 2.0f
        val cy = (h - 1) / 2.0f
        val norm = max(cx, max(cy, 1.0f))

        for (y in 0 until h) {
            val ny = (y - cy) / norm
            for (x in 0 until w) {
                val nx = (x - cx) / norm
                val r2 = nx * nx + ny * ny
                val factor = 1.0f + k1 * r2
                val sx = (nx * factor * norm + cx).roundToInt()
                val sy = (ny * factor * norm + cy).roundToInt()
                dstPixels[y * w + x] = if (sx in 0 until w && sy in 0 until h) {
                    srcPixels[sy * w + sx]
                } else {
                    Color.WHITE
                }
            }
        }
        dst.setPixels(dstPixels, 0, w, 0, 0, w, h)
        return dst
    }

    fun stretchContrastGrayscale(src: Bitmap): Bitmap {
        val w = src.width
        val h = src.height
        val pixels = IntArray(w * h)
        src.getPixels(pixels, 0, w, 0, 0, w, h)

        var minLum = 255
        var maxLum = 0
        val lums = IntArray(pixels.size)
        for (i in pixels.indices) {
            val c = pixels[i]
            val lum = (0.299 * Color.red(c) + 0.587 * Color.green(c) + 0.114 * Color.blue(c)).roundToInt()
            lums[i] = lum
            if (lum < minLum) minLum = lum
            if (lum > maxLum) maxLum = lum
        }

        val span = max(1, maxLum - minLum)
        for (i in pixels.indices) {
            val v = (((lums[i] - minLum) * 255) / span).coerceIn(0, 255)
            pixels[i] = Color.rgb(v, v, v)
        }
        return Bitmap.createBitmap(pixels, w, h, Bitmap.Config.ARGB_8888)
    }

    /** Compute a quick focus/sharpness indicator using discrete Laplacian variance. */
    fun computeSharpness(src: Bitmap): Double {
        val step = max(1, min(src.width, src.height) / 120)
        val w = src.width
        val h = src.height
        var sum = 0.0
        var sumSq = 0.0
        var count = 0

        fun lum(x: Int, y: Int): Int {
            val c = src.getPixel(x, y)
            return (0.299 * Color.red(c) + 0.587 * Color.green(c) + 0.114 * Color.blue(c)).roundToInt()
        }

        var y = step
        while (y < h - step) {
            var x = step
            while (x < w - step) {
                val lap = (-4 * lum(x, y) + lum(x - step, y) + lum(x + step, y) + lum(x, y - step) + lum(x, y + step)).toDouble()
                sum += lap
                sumSq += lap * lap
                count++
                x += step
            }
            y += step
        }
        if (count == 0) return 0.0
        val mean = sum / count
        return (sumSq / count) - (mean * mean)
    }
}
