package com.pharmavision.inspector.vision

import android.content.Context
import android.graphics.Bitmap
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import org.json.JSONObject
import java.io.Closeable
import java.nio.FloatBuffer

/**
 * MobileNetV3-Small crop classifier. Input [1,3,128,128] RGB [0,1]; output
 * softmax probabilities. Normalisation is baked into the exported graph.
 */
class DefectTypeHead(context: Context) : Closeable {

    private val env = OrtEnvironment.getEnvironment()
    private val session: OrtSession
    private val inputName: String
    private val size = 128
    val classes: List<String>

    init {
        val contract = JSONObject(context.assets.open("config/defect_types.json").bufferedReader().use { it.readText() })
        classes = contract.getJSONArray("classes").let { array -> List(array.length()) { array.getString(it) } }
        val bytes = context.assets.open("models/defect_type_head.onnx").readBytes()
        val options = OrtSession.SessionOptions().apply { setIntraOpNumThreads(2) }
        session = env.createSession(bytes, options)
        inputName = session.inputNames.first()
    }

    fun classify(image: Bitmap, region: DefectRegion, mapSize: Int = 256): Pair<String, Float> =
        classifyTop(image, region, mapSize, 1).firstOrNull() ?: ("unknown" to 0f)

    /** Top-k class probabilities, highest first. */
    fun classifyTop(
        image: Bitmap,
        region: DefectRegion,
        mapSize: Int = 256,
        k: Int = 3,
    ): List<Pair<String, Float>> {
        val scaleX = image.width.toFloat() / mapSize
        val scaleY = image.height.toFloat() / mapSize
        val pad = 0.45f * maxOf(region.w, region.h)
        val x0 = ((region.x - pad) * scaleX).toInt().coerceIn(0, image.width - 1)
        val y0 = ((region.y - pad) * scaleY).toInt().coerceIn(0, image.height - 1)
        val x1 = ((region.x + region.w + pad) * scaleX).toInt().coerceIn(x0 + 1, image.width)
        val y1 = ((region.y + region.h + pad) * scaleY).toInt().coerceIn(y0 + 1, image.height)

        val crop = Bitmap.createBitmap(image, x0, y0, x1 - x0, y1 - y0)
        val scaled = Bitmap.createScaledBitmap(crop, size, size, true)
        if (crop !== image) crop.recycle()

        val pixels = IntArray(size * size)
        scaled.getPixels(pixels, 0, size, 0, 0, size, size)
        if (scaled !== image) scaled.recycle()

        val plane = size * size
        val data = FloatArray(3 * plane)
        for (i in pixels.indices) {
            val pixel = pixels[i]
            data[i] = ((pixel shr 16) and 0xFF) / 255f
            data[plane + i] = ((pixel shr 8) and 0xFF) / 255f
            data[2 * plane + i] = (pixel and 0xFF) / 255f
        }

        OnnxTensor.createTensor(env, FloatBuffer.wrap(data), longArrayOf(1, 3, size.toLong(), size.toLong()))
            .use { input ->
                session.run(mapOf(inputName to input)).use { result ->
                    val buffer = (result.get(0) as OnnxTensor).floatBuffer
                    val probs = FloatArray(buffer.capacity())
                    buffer.get(probs)
                    return probs.indices
                        .sortedByDescending { probs[it] }
                        .take(k.coerceAtLeast(1))
                        .map { classes.getOrElse(it) { "unknown" } to probs[it] }
                }
            }
    }

    override fun close() {
        session.close()
    }
}
