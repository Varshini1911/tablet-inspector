package com.pharmavision.inspector.vision

/** A hot region on the anomaly map, in 256x256 detector coordinates. */
data class DefectRegion(
    val x: Int,
    val y: Int,
    val w: Int,
    val h: Int,
    val areaRatio: Float,
    val score: Float,
    val defectType: String? = null,
    val typeConfidence: Float? = null,
)

data class SeverityConfig(
    val minorMaxAreaRatio: Float,
    val majorMaxAreaRatio: Float,
    val criticalMinAnomalyScore: Float,
)

/**
 * Threshold the heatmap and return bounding boxes of hot regions.
 * Mirrors `training/severity.py::extract_regions` (4-connected, min area in px).
 */
fun extractRegions(
    map: FloatArray,
    width: Int,
    height: Int,
    threshold: Float,
    minAreaPx: Int = 16,
    maxRegions: Int = 10,
): List<DefectRegion> {
    val total = width * height
    val mask = BooleanArray(total) { map[it] >= threshold }
    val visited = BooleanArray(total)
    val stack = IntArray(total)
    val regions = ArrayList<DefectRegion>()

    for (start in 0 until total) {
        if (!mask[start] || visited[start]) continue
        var sp = 0
        stack[sp++] = start
        visited[start] = true
        var minX = width
        var maxX = -1
        var minY = height
        var maxY = -1
        var count = 0
        var peak = 0f
        while (sp > 0) {
            val index = stack[--sp]
            val x = index % width
            val y = index / width
            count++
            if (x < minX) minX = x
            if (x > maxX) maxX = x
            if (y < minY) minY = y
            if (y > maxY) maxY = y
            val value = map[index]
            if (value > peak) peak = value
            if (x > 0) {
                val n = index - 1
                if (mask[n] && !visited[n]) { visited[n] = true; stack[sp++] = n }
            }
            if (x < width - 1) {
                val n = index + 1
                if (mask[n] && !visited[n]) { visited[n] = true; stack[sp++] = n }
            }
            if (y > 0) {
                val n = index - width
                if (mask[n] && !visited[n]) { visited[n] = true; stack[sp++] = n }
            }
            if (y < height - 1) {
                val n = index + width
                if (mask[n] && !visited[n]) { visited[n] = true; stack[sp++] = n }
            }
        }
        if (count < minAreaPx) continue
        regions.add(
            DefectRegion(
                x = minX,
                y = minY,
                w = maxX - minX + 1,
                h = maxY - minY + 1,
                areaRatio = count.toFloat() / total.toFloat(),
                score = peak,
            )
        )
    }
    regions.sortByDescending { it.areaRatio }
    return regions.take(maxRegions)
}

/** Mirrors `training/severity.py::classify_severity`. */
fun classifySeverity(
    anomalyScore: Float,
    regions: List<DefectRegion>,
    config: SeverityConfig,
    imageThreshold: Float,
): String {
    if (anomalyScore >= config.criticalMinAnomalyScore) return "critical"
    if (regions.isEmpty()) {
        return if (anomalyScore >= imageThreshold) "minor" else "none"
    }
    val totalArea = regions.sumOf { it.areaRatio.toDouble() }.toFloat()
    if (totalArea > config.majorMaxAreaRatio) return "critical"
    if (totalArea > config.minorMaxAreaRatio) return "major"
    return "minor"
}
