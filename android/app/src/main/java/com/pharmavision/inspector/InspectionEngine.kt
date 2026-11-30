package com.pharmavision.inspector

import android.content.Context
import android.graphics.Bitmap
import com.pharmavision.inspector.advisory.Decision
import com.pharmavision.inspector.advisory.LlamaAdvisor
import com.pharmavision.inspector.advisory.SopRules
import com.pharmavision.inspector.advisory.TemplateAdvisor
import com.pharmavision.inspector.advisory.VisionSummary
import com.pharmavision.inspector.advisory.decide
import com.pharmavision.inspector.advisory.parseSopRules
import com.pharmavision.inspector.data.InspectionLog
import com.pharmavision.inspector.vision.CalibrationResult
import com.pharmavision.inspector.vision.CalibrationStore
import com.pharmavision.inspector.vision.Calibrator
import com.pharmavision.inspector.vision.DefectRegion
import com.pharmavision.inspector.vision.DefectTypeHead
import com.pharmavision.inspector.vision.OnnxDetector
import com.pharmavision.inspector.vision.PillRoi
import com.pharmavision.inspector.vision.RoiCrop
import com.pharmavision.inspector.vision.SeverityConfig
import com.pharmavision.inspector.vision.classifySeverity
import com.pharmavision.inspector.vision.extractRegions
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import org.json.JSONObject

data class InspectionResult(
    val summary: VisionSummary,
    val decision: Decision,
    val detectionMs: Long,
    val advisoryMs: Long,
    val totalMs: Long,
    val imageThreshold: Float,
    val mapThreshold: Float,
    val roiAutomatic: Boolean,
    val pillCount: Int,
    val maskedPills: Int,
)

/**
 * Orchestrates: ROI crop -> ONNX detector -> severity -> defect names ->
 * advisory (Llama on ExecuTorch, template fallback) -> SOP guardrails ->
 * SQLite log.
 *
 * Vision and advisory stay separate: the detector never talks to Llama, and the
 * final verdict always comes from the SOP table, not the model.
 */
class InspectionEngine(private val context: Context) {

    private val log = InspectionLog(context)
    val llama = LlamaAdvisor(context)

    private var detector: OnnxDetector? = null
    private var head: DefectTypeHead? = null
    private val rules: SopRules
    private val severityConfig: SeverityConfig
    private val calibration: CalibrationStore
    private var calibrator: Calibrator? = null

    var imageThreshold: Float = 0f
        private set
    var mapThreshold: Float = 0f
        private set
    var calibratedSamples: Int = 0
        private set

    val roiZoom: Float get() = calibration.roiZoom
    val isCalibrating: Boolean get() = calibrator != null
    val calibrationCount: Int get() = calibrator?.samples ?: 0

    init {
        val thresholds = JSONObject(
            context.assets.open("config/thresholds_pill.json").bufferedReader().use { it.readText() }
        )
        calibration = CalibrationStore(
            context,
            thresholds.getDouble("image_threshold").toFloat(),
            thresholds.getDouble("map_threshold").toFloat(),
        )
        imageThreshold = calibration.imageThreshold
        mapThreshold = calibration.mapThreshold
        calibratedSamples = calibration.goodSamples

        rules = parseSopRules(
            context.assets.open("config/sop_rules.json").bufferedReader().use { it.readText() }
        )
        severityConfig = SeverityConfig(
            minorMaxAreaRatio = rules.minorMaxAreaRatio,
            majorMaxAreaRatio = rules.majorMaxAreaRatio,
            criticalMinAnomalyScore = rules.criticalMinAnomalyScore,
        )
    }

    /** Load ONNX sessions once; call from a background dispatcher. */
    suspend fun warmUp() = withContext(Dispatchers.IO) {
        if (detector == null) detector = OnnxDetector(context)
        if (head == null) head = runCatching { DefectTypeHead(context) }.getOrNull()
    }

    suspend fun inspect(
        bitmap: Bitmap,
        batchId: String,
        unitId: String,
    ): InspectionResult = withContext(Dispatchers.IO) {
        val activeDetector = detector ?: OnnxDetector(context).also { detector = it }
        val activeHead = head ?: runCatching { DefectTypeHead(context) }.getOrNull().also { head = it }

        val totalStart = System.currentTimeMillis()
        // Batch and single-pill captures use the same path: every segmented
        // pill is inspected on its own masked crop, and the worst result drives
        // the verdict for the unit/tray.
        val rois = PillRoi.extractAll(bitmap, calibration.roiZoom, maxPills = 60)
        // No plausible pill: never inspect the background or the tray. Report
        // an empty frame and let the operator reframe instead of flagging it.
        if (rois.size == 1 && !rois[0].automatic) {
            rois.forEach { it.bitmap.recycle() }
            val summary = VisionSummary(
                batchId = batchId,
                unitId = unitId,
                product = "pill",
                anomalyScore = 0f,
                severity = "none",
                regions = emptyList(),
                recentDefectRate = log.defectRate(batchId),
            )
            // Never "accept" a frame with no pill in it: nothing was inspected.
            // "retake" is not an SOP verdict, is not logged, and renders grey.
            return@withContext InspectionResult(
                summary = summary,
                decision = Decision(
                    verdict = NO_PILL_VERDICT,
                    proposed = NO_PILL_VERDICT,
                    reason = "No pill detected — reposition the unit and capture again.",
                    nextSteps = listOf("Place one or more pills fully inside the frame."),
                    overrides = emptyList(),
                    source = "roi",
                ),
                detectionMs = 0,
                advisoryMs = 0,
                totalMs = System.currentTimeMillis() - totalStart,
                imageThreshold = imageThreshold,
                mapThreshold = mapThreshold,
                roiAutomatic = false,
                pillCount = 0,
                maskedPills = 0,
            )
        }
        try {
            val detectionStart = System.currentTimeMillis()
            var worstScore = -1f
            var worstRegions: List<DefectRegion> = emptyList()
            val displayRegions = ArrayList<DefectRegion>()
            var automatic = false
            var maskedPills = 0

            for (roi in rois) {
                try {
                    val detection = activeDetector.detect(roi.bitmap)
                    val regions = extractRegions(
                        map = detection.anomalyMap,
                        width = activeDetector.width,
                        height = activeDetector.height,
                        threshold = mapThreshold,
                    ).map { region ->
                        val named = activeHead?.classify(roi.bitmap, region, activeDetector.width)
                        if (named != null && named.first != "none" && named.second >= 0.30f) {
                            region.copy(defectType = named.first, typeConfidence = named.second)
                        } else {
                            region
                        }
                    }
                    // Regions are transformed back to the captured frame so the
                    // overlay lands on each pill, not on its crop.
                    displayRegions += regions.map { it.toDisplayFrame(roi, bitmap, activeDetector.width) }
                    if (detection.score > worstScore) {
                        worstScore = detection.score
                        worstRegions = regions
                    }
                    if (roi.automatic) automatic = true
                    if (roi.masked) maskedPills++
                } finally {
                    roi.bitmap.recycle()
                }
            }
            val detectionMs = System.currentTimeMillis() - detectionStart
            if (worstScore < 0f) worstScore = 0f

            val severity = classifySeverity(
                anomalyScore = worstScore,
                regions = worstRegions,
                config = severityConfig,
                imageThreshold = imageThreshold,
            )

            val summary = VisionSummary(
                batchId = batchId,
                unitId = unitId,
                product = "pill",
                anomalyScore = worstScore,
                severity = severity,
                regions = displayRegions,
                recentDefectRate = log.defectRate(batchId),
            )

            val advisoryStart = System.currentTimeMillis()
            val decision = advise(summary)
            val advisoryMs = System.currentTimeMillis() - advisoryStart

            val totalMs = System.currentTimeMillis() - totalStart
            log.insert(summary, decision, totalMs)

            InspectionResult(
                summary = summary,
                decision = decision,
                detectionMs = detectionMs,
                advisoryMs = advisoryMs,
                totalMs = totalMs,
                imageThreshold = imageThreshold,
                mapThreshold = mapThreshold,
                roiAutomatic = automatic,
                pillCount = rois.size,
                maskedPills = maskedPills,
            )
        } finally {
            // Normally every crop is recycled inside the loop; this covers an
            // exception before a crop was visited.
            rois.forEach { if (!it.bitmap.isRecycled) it.bitmap.recycle() }
        }
    }

    fun startCalibration() {
        calibrator = Calibrator()
    }

    fun cancelCalibration() {
        calibrator = null
    }

    /**
     * Run the detector on one known-good unit and accumulate its score/map.
     * Returns the anomaly score so the UI can show progress.
     */
    suspend fun addCalibrationSample(bitmap: Bitmap): Float = withContext(Dispatchers.IO) {
        val activeDetector = detector ?: OnnxDetector(context).also { detector = it }
        val active = calibrator ?: error("Calibration is not running")
        // Calibrate on the same masked per-pill crops used at inspection time,
        // so a single pill or a whole tray of good units both work.
        val rois = PillRoi.extractAll(bitmap, calibration.roiZoom, maxPills = 60)
        if (rois.size == 1 && !rois[0].automatic) {
            rois.forEach { it.bitmap.recycle() }
            return@withContext -1f
        }
        var worst = 0f
        try {
            for (roi in rois) {
                try {
                    val detection = activeDetector.detect(roi.bitmap)
                    active.add(detection.score, detection.anomalyMap)
                    if (detection.score > worst) worst = detection.score
                } finally {
                    roi.bitmap.recycle()
                }
            }
        } finally {
            rois.forEach { if (!it.bitmap.isRecycled) it.bitmap.recycle() }
        }
        worst
    }

    fun applyCalibration(): CalibrationResult {
        val active = calibrator ?: error("Calibration is not running")
        val result = active.compute(calibration.defaultImage, calibration.defaultMap)
        calibration.apply(result)
        imageThreshold = result.imageThreshold
        mapThreshold = result.mapThreshold
        calibratedSamples = result.samples
        calibrator = null
        return result
    }

    fun resetCalibration() {
        calibration.reset()
        imageThreshold = calibration.defaultImage
        mapThreshold = calibration.defaultMap
        calibratedSamples = 0
        calibrator = null
    }

    private suspend fun advise(summary: VisionSummary): Decision {
        // Only attempt a load when the files exist and no attempt has failed.
        // A failed 1.1 GB load must not be retried on every capture.
        if (llama.state is LlamaAdvisor.State.NotInstalled && llama.isInstalled) {
            llama.prepare()
        }
        if (llama.state is LlamaAdvisor.State.Ready) {
            val parsed = llama.propose(summary)
            if (parsed?.proposal != null) {
                return decide(summary, parsed.proposal, rules)
            }
        }
        return TemplateAdvisor.decide(summary, rules)
    }

    fun log(): InspectionLog = log

    fun close() {
        detector?.close()
        detector = null
        head?.close()
        head = null
        llama.close()
    }
}

const val NO_PILL_VERDICT = "retake"

/**
 * Map a region from the 256x256 crop back into the 256-space of the full
 * captured frame, which is what the overlay draws against.
 */
private fun DefectRegion.toDisplayFrame(roi: RoiCrop, source: Bitmap, mapSize: Int): DefectRegion {
    val pxPerMap = roi.size.toFloat() / mapSize
    val fx = mapSize.toFloat() / source.width
    val fy = mapSize.toFloat() / source.height
    val nx = ((roi.x + x * pxPerMap) * fx).toInt().coerceIn(0, mapSize - 1)
    val ny = ((roi.y + y * pxPerMap) * fy).toInt().coerceIn(0, mapSize - 1)
    val nw = (w * pxPerMap * fx).toInt().coerceAtLeast(1)
    val nh = (h * pxPerMap * fy).toInt().coerceAtLeast(1)
    return copy(x = nx, y = ny, w = nw, h = nh)
}
