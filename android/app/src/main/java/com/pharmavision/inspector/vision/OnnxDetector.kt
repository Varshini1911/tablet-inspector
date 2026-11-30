package com.pharmavision.inspector.vision

import android.content.Context
import android.graphics.Bitmap
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.io.Closeable
import java.nio.FloatBuffer

/**
 * EfficientAD-S detector running on ONNX Runtime. The exported graph already
 * contains anomalib's preprocessing, so we only resize and feed RGB [0,1] NCHW.
 */
class OnnxDetector(context: Context) : Closeable {

    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    private val session: OrtSession
    private val scoreIndex: Int
    private val mapIndex: Int

    val inputName: String
    val width = 256
    val height = 256

    init {
        val bytes = context.assets.open("models/efficientad_pill.onnx").readBytes()
        val options = OrtSession.SessionOptions().apply {
            setIntraOpNumThreads(4)
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
        }
        session = env.createSession(bytes, options)
        inputName = session.inputNames.first()
        val names = session.outputNames.toList()
        scoreIndex = names.indexOf("pred_score")
        mapIndex = names.indexOf("anomaly_map")
        require(scoreIndex >= 0 && mapIndex >= 0) { "unexpected ONNX outputs: $names" }
    }

    fun detect(bitmap: Bitmap): Detection {
        val scaled = Bitmap.createScaledBitmap(bitmap, width, height, true)
        val pixels = IntArray(width * height)
        scaled.getPixels(pixels, 0, width, 0, 0, width, height)
        if (scaled !== bitmap) scaled.recycle()

        val plane = width * height
        val data = FloatArray(3 * plane)
        for (i in pixels.indices) {
            val pixel = pixels[i]
            data[i] = ((pixel shr 16) and 0xFF) / 255f
            data[plane + i] = ((pixel shr 8) and 0xFF) / 255f
            data[2 * plane + i] = (pixel and 0xFF) / 255f
        }

        OnnxTensor.createTensor(env, FloatBuffer.wrap(data), longArrayOf(1, 3, width.toLong(), height.toLong()))
            .use { input ->
                session.run(mapOf(inputName to input)).use { result ->
                    val score = (result.get(scoreIndex) as OnnxTensor).floatBuffer.get(0)
                    val mapTensor = result.get(mapIndex) as OnnxTensor
                    val map = FloatArray(plane)
                    mapTensor.floatBuffer.get(map)
                    return Detection(score, map)
                }
            }
    }

    override fun close() {
        session.close()
    }
}

data class Detection(val score: Float, val anomalyMap: FloatArray)
