package com.pharmavision.inspector.advisory

import com.pharmavision.inspector.vision.DefectRegion
import org.json.JSONArray
import org.json.JSONObject

data class VisionSummary(
    val batchId: String,
    val unitId: String,
    val product: String,
    val anomalyScore: Float,
    val severity: String,
    val regions: List<DefectRegion>,
    val recentDefectRate: Float,
) {
    fun toJson(): JSONObject = JSONObject().apply {
        put("batch_id", batchId)
        put("unit_id", unitId)
        put("product", product)
        put("anomaly_score", anomalyScore.toDouble())
        put("severity", severity)
        put("defect_regions", JSONArray().apply {
            regions.forEach { region ->
                put(JSONObject().apply {
                    put("x", region.x)
                    put("y", region.y)
                    put("w", region.w)
                    put("h", region.h)
                    put("area_ratio", region.areaRatio.toDouble())
                    put("score", region.score.toDouble())
                    region.defectType?.let { put("defect_type", it) }
                    region.typeConfidence?.let { put("defect_type_confidence", it.toDouble()) }
                })
            }
        })
        put("recent_defect_rate", recentDefectRate.toDouble())
    }
}

data class Proposal(val verdict: String, val reason: String, val nextSteps: List<String>)

data class Override(
    val id: String,
    val whenClause: String,
    val from: String,
    val to: String,
    val reason: String,
)

data class Decision(
    val verdict: String,
    val proposed: String,
    val reason: String,
    val nextSteps: List<String>,
    val overrides: List<Override>,
    val source: String,
)

data class SopRules(
    val minorMaxAreaRatio: Float,
    val majorMaxAreaRatio: Float,
    val criticalMinAnomalyScore: Float,
    val overrides: List<JSONObject>,
    val verdictOrder: List<String>,
)

fun parseSopRules(json: String): SopRules {
    val root = JSONObject(json)
    val severity = root.getJSONObject("severity")
    val overrides = root.optJSONArray("overrides") ?: JSONArray()
    val order = root.optJSONArray("verdict_order")?.let { array -> List(array.length()) { array.getString(it) } }
        ?: listOf("accept", "rework", "quarantine", "reject")
    return SopRules(
        minorMaxAreaRatio = severity.getDouble("minor_max_area_ratio").toFloat(),
        majorMaxAreaRatio = severity.getDouble("major_max_area_ratio").toFloat(),
        criticalMinAnomalyScore = severity.getDouble("critical_min_anomaly_score").toFloat(),
        overrides = List(overrides.length()) { overrides.getJSONObject(it) },
        verdictOrder = order,
    )
}
