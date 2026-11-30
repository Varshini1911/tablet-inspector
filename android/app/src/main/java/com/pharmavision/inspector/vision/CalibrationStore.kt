package com.pharmavision.inspector.vision

import android.content.Context

data class CalibrationResult(
    val imageThreshold: Float,
    val mapThreshold: Float,
    val samples: Int,
)

/**
 * Persists the on-device thresholds. Defaults come from the MVTec calibration
 * shipped in assets; the "calibrate on good units" flow replaces them with
 * values measured through the tablet's own camera and lighting.
 */
class CalibrationStore(
    context: Context,
    val defaultImage: Float,
    val defaultMap: Float,
) {
    private val prefs = context.getSharedPreferences("calibration", Context.MODE_PRIVATE)

    var imageThreshold: Float = prefs.getFloat("image_threshold", defaultImage)
        private set
    var mapThreshold: Float = prefs.getFloat("map_threshold", defaultMap)
        private set
    var roiZoom: Float = prefs.getFloat("roi_zoom", 0.72f)
        private set
    var goodSamples: Int = prefs.getInt("good_samples", 0)
        private set

    fun apply(result: CalibrationResult) {
        imageThreshold = result.imageThreshold
        mapThreshold = result.mapThreshold
        goodSamples = result.samples
        prefs.edit()
            .putFloat("image_threshold", result.imageThreshold)
            .putFloat("map_threshold", result.mapThreshold)
            .putInt("good_samples", result.samples)
            .apply()
    }

    fun setZoom(zoom: Float) {
        roiZoom = zoom.coerceIn(0.35f, 1f)
        prefs.edit().putFloat("roi_zoom", roiZoom).apply()
    }

    fun reset() {
        prefs.edit().clear().apply()
        imageThreshold = defaultImage
        mapThreshold = defaultMap
        goodSamples = 0
        roiZoom = 0.72f
    }
}

/**
 * Accumulates detector scores and anomaly-map values from known-good units.
 * A 1024-bin histogram keeps memory flat even for many 256x256 maps.
 */
class Calibrator {
    private val scores = ArrayList<Float>()
    private val histogram = IntArray(1024)
    private var mapValues = 0

    val samples: Int get() = scores.size

    fun add(score: Float, map: FloatArray) {
        scores.add(score.coerceIn(0f, 1f))
        for (value in map) {
            val v = value.coerceIn(0f, 1f)
            histogram[(v * 1023f).toInt()]++
            mapValues++
        }
    }

    fun compute(defaultImage: Float, defaultMap: Float): CalibrationResult {
        if (scores.size < 5) return CalibrationResult(defaultImage, defaultMap, scores.size)
        val maxScore = scores.maxOrNull() ?: defaultImage
        // Leave a 10% margin above the worst good unit, but never above 0.995.
        val image = (maxScore * 1.10f).coerceIn(defaultImage, 0.995f)

        val target = (mapValues * 0.999f).toInt().coerceAtLeast(1)
        var seen = 0
        var bin = 0
        while (bin < histogram.size - 1 && seen < target) {
            seen += histogram[bin]
            if (seen < target) bin++
        }
        val p999 = ((bin + 1).toFloat() / 1023f).coerceIn(0f, 1f)
        val map = (p999 * 1.10f).coerceIn(defaultMap, 0.995f)
        return CalibrationResult(image, map, scores.size)
    }

    fun clear() {
        scores.clear()
        histogram.fill(0)
        mapValues = 0
    }
}
