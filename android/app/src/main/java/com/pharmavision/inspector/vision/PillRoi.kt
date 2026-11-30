package com.pharmavision.inspector.vision

import android.graphics.Bitmap
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * A square crop of the camera frame that is fed to the detector.
 *
 * [bitmap] is already 256x256 and, when a pill was found, has every pixel that
 * does not belong to the selected pill replaced with the dark MVTec
 * background.  The detector therefore sees one pill on black, not a tray.
 */
data class RoiCrop(
    val bitmap: Bitmap,
    val x: Int,
    val y: Int,
    val size: Int,
    val automatic: Boolean,
    val masked: Boolean,
)

/**
 * EfficientAD was trained on 800x800 MVTec images where a single pill fills
 * most of the frame on a near-black background.
 *
 * A camera frame of a tray contains many pills and a coloured tray, which is
 * far outside that distribution and scores as anomalous even when every pill
 * is perfect.  This finds pills by *local* contrast instead of contrast
 * against the frame border: a pill is brighter than the surface immediately
 * around it, while a tray is a large uniform region and is not detected at
 * all.  Each pill becomes its own connected component, is cropped on its own
 * and has every pixel outside it painted black.
 *
 * Both single-pill and tray captures use the same path: a single pill produces
 * one region, a tray produces one region per pill.
 *
 * Local contrast is measured against the *minimum* of a small (21 px) and a
 * large (81 px) window.  The small window keeps tiny pills in a batch visible;
 * the large window keeps the interior of a close-up pill filled instead of
 * producing a ring.
 */
object PillRoi {

    const val OUTPUT = 256
    private const val SEG = 128
    private const val DARK_BG = 0xFF0D0D16.toInt()

    /** Below ~0.07% of the thumbnail is a speck, not a pill. */
    private const val MIN_AREA = 12

    /** A plausible pill covers 0.03%..60% of the frame. */
    private const val MIN_FRACTION = 0.0003f
    private const val MAX_FRACTION = 0.60f

    /** How much brighter than its local background a pill must be. */
    private const val CONTRAST = 12f

    private const val RADIUS_SMALL = 10
    private const val RADIUS_LARGE = 40

    /** Background-colour fallback (close-ups, dark-on-light pills). */
    private const val BG_MIN_DISTANCE = 30f
    private const val BG_EDGE_CONTRAST = 20f
    private const val BG_MAX_FRACTION = 0.85f

    private data class Blob(
        val label: Int,
        val minX: Int,
        val minY: Int,
        val maxX: Int,
        val maxY: Int,
        val area: Int,
        val meanLum: Float,
    ) {
        val touchesBorder: Boolean
            get() = minX == 0 || minY == 0 || maxX == SEG - 1 || maxY == SEG - 1

        val aspect: Float
            get() = (maxX - minX + 1).toFloat() / (maxY - minY + 1)

        val solidity: Float
            get() = area.toFloat() / ((maxX - minX + 1) * (maxY - minY + 1))
    }

    /** Largest single pill. Kept for callers that inspect one unit. */
    fun extract(source: Bitmap, zoom: Float = 0.72f): RoiCrop =
        extractAll(source, zoom, maxPills = 1).first()

    /**
     * Every plausible pill in the frame, largest first. A tray yields one item
     * per pill; a single-pill close-up yields one item in total.
     */
    fun extractAll(source: Bitmap, zoom: Float = 0.72f, maxPills: Int = 60): List<RoiCrop> {
        val minSide = min(source.width, source.height)
        val pixels = IntArray(SEG * SEG)
        val small = Bitmap.createScaledBitmap(source, SEG, SEG, true)
        small.getPixels(pixels, 0, SEG, 0, 0, SEG, SEG)
        if (small !== source) small.recycle()

        val lum = FloatArray(SEG * SEG) { luminance(pixels[it]) }
        val integral = integralImage(lum)
        val median = median(lum)

        val foreground = BooleanArray(SEG * SEG)
        for (y in 0 until SEG) {
            for (x in 0 until SEG) {
                val local = min(
                    boxMean(integral, y, x, RADIUS_SMALL),
                    boxMean(integral, y, x, RADIUS_LARGE),
                )
                foreground[y * SEG + x] = lum[y * SEG + x] - local > CONTRAST
            }
        }
        close3x3(foreground)

        val labels = IntArray(SEG * SEG) { -1 }
        val blobs = segment(foreground, labels, lum)

        val plausible = blobs
            .filter { blob ->
                !blob.touchesBorder &&
                    blob.area.toFloat() / (SEG * SEG) in MIN_FRACTION..MAX_FRACTION &&
                    blob.solidity >= 0.45f &&
                    blob.aspect in 0.25f..3.5f &&
                    blob.meanLum >= median + 15f
            }
            .sortedByDescending { it.area }
            .take(maxPills.coerceAtLeast(1))

        if (plausible.isNotEmpty()) {
            return plausible.map { blob -> cropForBlob(source, labels, blob, minSide) }
        }

        // Close-ups (pill fills >50% of the frame, so it *is* the median
        // brightness) and pills darker than their background fail the
        // local-contrast test above. Retry by colour distance from the frame
        // border, which is background whenever the pill is fully in frame.
        val bgLabels = IntArray(SEG * SEG) { -1 }
        val fromBackground = backgroundContrastBlobs(pixels, lum, bgLabels)
            .sortedByDescending { it.area }
            .take(maxPills.coerceAtLeast(1))
        if (fromBackground.isNotEmpty()) {
            return fromBackground.map { blob -> cropForBlob(source, bgLabels, blob, minSide) }
        }
        return listOf(fallbackCrop(source, zoom, minSide))
    }

    /**
     * Foreground = pixels whose RGB distance from the median border colour
     * exceeds an Otsu threshold (at least [BG_MIN_DISTANCE]). A blob must also
     * show a sharp colour step across its outline ([BG_EDGE_CONTRAST]), so
     * lighting gradients and vignetting on an empty surface are not pills.
     */
    private fun backgroundContrastBlobs(
        pixels: IntArray,
        lum: FloatArray,
        labels: IntArray,
    ): List<Blob> {
        val n = SEG * SEG
        val r = FloatArray(n) { ((pixels[it] shr 16) and 0xFF).toFloat() }
        val g = FloatArray(n) { ((pixels[it] shr 8) and 0xFF).toFloat() }
        val b = FloatArray(n) { (pixels[it] and 0xFF).toFloat() }

        val border = ArrayList<Int>(4 * SEG)
        for (i in 0 until SEG) {
            border += i
            border += (SEG - 1) * SEG + i
            border += i * SEG
            border += i * SEG + SEG - 1
        }
        fun borderMedian(channel: FloatArray): Float {
            val values = FloatArray(border.size) { channel[border[it]] }
            values.sort()
            return values[values.size / 2]
        }
        val bgR = borderMedian(r)
        val bgG = borderMedian(g)
        val bgB = borderMedian(b)

        val distance = FloatArray(n) {
            val dr = r[it] - bgR
            val dg = g[it] - bgG
            val db = b[it] - bgB
            sqrt(dr * dr + dg * dg + db * db)
        }
        val threshold = max(otsu(distance), BG_MIN_DISTANCE)
        val foreground = BooleanArray(n) { distance[it] > threshold }
        close3x3(foreground)
        fillHoles(foreground, SEG, SEG)
        val opened = dilate(erode(foreground))
        System.arraycopy(opened, 0, foreground, 0, n)

        return segment(foreground, labels, lum).filter { blob ->
            !blob.touchesBorder &&
                blob.area.toFloat() / n in MIN_FRACTION..BG_MAX_FRACTION &&
                blob.solidity >= 0.45f &&
                blob.aspect in 0.25f..3.5f &&
                edgeContrast(labels, blob.label, r, g, b) >= BG_EDGE_CONTRAST
        }
    }

    /** RGB distance between a 2 px band just inside and just outside the blob. */
    private fun edgeContrast(labels: IntArray, label: Int, r: FloatArray, g: FloatArray, b: FloatArray): Float {
        val blob = BooleanArray(SEG * SEG) { labels[it] == label }
        val eroded = erode(erode(blob))
        val dilated = dilate(dilate(blob))
        var inN = 0
        var outN = 0
        val inSum = FloatArray(3)
        val outSum = FloatArray(3)
        for (i in blob.indices) {
            if (blob[i] && !eroded[i]) {
                inN++; inSum[0] += r[i]; inSum[1] += g[i]; inSum[2] += b[i]
            } else if (dilated[i] && !blob[i]) {
                outN++; outSum[0] += r[i]; outSum[1] += g[i]; outSum[2] += b[i]
            }
        }
        if (inN == 0 || outN == 0) return 0f
        var sq = 0f
        for (c in 0 until 3) {
            val d = inSum[c] / inN - outSum[c] / outN
            sq += d * d
        }
        return sqrt(sq)
    }

    /** Otsu threshold over [0, max] with 256 bins. */
    private fun otsu(values: FloatArray): Float {
        val hi = values.maxOrNull()?.takeIf { it > 0f } ?: return 0f
        val bins = 256
        val hist = IntArray(bins)
        for (v in values) hist[((v / hi) * (bins - 1)).toInt().coerceIn(0, bins - 1)]++
        val total = values.size.toDouble()
        var sumAll = 0.0
        for (i in 0 until bins) sumAll += i.toDouble() * hist[i]
        var wB = 0.0
        var sumB = 0.0
        var best = -1.0
        var t = 0
        for (i in 0 until bins) {
            wB += hist[i]
            if (wB == 0.0) continue
            val wF = total - wB
            if (wF == 0.0) break
            sumB += i.toDouble() * hist[i]
            val mB = sumB / wB
            val mF = (sumAll - sumB) / wF
            val between = wB * wF * (mB - mF) * (mB - mF)
            if (between > best) {
                best = between
                t = i
            }
        }
        return (t + 0.5f) * hi / (bins - 1)
    }

    private fun segment(
        foreground: BooleanArray,
        labels: IntArray,
        lum: FloatArray,
    ): List<Blob> {
        val blobs = ArrayList<Blob>()
        val queue = IntArray(SEG * SEG)
        for (start in 0 until SEG * SEG) {
            if (!foreground[start] || labels[start] != -1) continue
            val label = blobs.size
            var head = 0
            var tail = 0
            queue[tail++] = start
            labels[start] = label
            var minX = SEG
            var minY = SEG
            var maxX = -1
            var maxY = -1
            var area = 0
            var lumSum = 0f
            while (head < tail) {
                val index = queue[head++]
                val x = index % SEG
                val y = index / SEG
                area++
                lumSum += lum[index]
                if (x < minX) minX = x
                if (x > maxX) maxX = x
                if (y < minY) minY = y
                if (y > maxY) maxY = y
                for (dy in -1..1) {
                    val ny = y + dy
                    if (ny < 0 || ny >= SEG) continue
                    for (dx in -1..1) {
                        if (dx == 0 && dy == 0) continue
                        val nx = x + dx
                        if (nx < 0 || nx >= SEG) continue
                        val next = ny * SEG + nx
                        if (foreground[next] && labels[next] == -1) {
                            labels[next] = label
                            queue[tail++] = next
                        }
                    }
                }
            }
            if (area >= MIN_AREA) {
                blobs.add(Blob(label, minX, minY, maxX, maxY, area, lumSum / area))
            }
        }
        return blobs
    }

    private fun cropForBlob(
        source: Bitmap,
        labels: IntArray,
        blob: Blob,
        minSide: Int,
    ): RoiCrop {
        val sx = source.width.toFloat() / SEG
        val sy = source.height.toFloat() / SEG
        val left = blob.minX * sx
        val right = (blob.maxX + 1) * sx
        val top = blob.minY * sy
        val bottom = (blob.maxY + 1) * sy
        val side = (max(right - left, bottom - top) * 1.18f)
            .toInt()
            .coerceIn(32, minSide)
        val cx = ((left + right) / 2f).toInt()
        val cy = ((top + bottom) / 2f).toInt()
        val x = (cx - side / 2).coerceIn(0, source.width - side)
        val y = (cy - side / 2).coerceIn(0, source.height - side)

        val raw = Bitmap.createBitmap(source, x, y, side, side)
        val scaled = Bitmap.createScaledBitmap(raw, OUTPUT, OUTPUT, true)
        if (scaled !== raw) raw.recycle()

        val masked = maskSelectedPill(
            crop = scaled,
            labels = labels,
            chosen = blob,
            sourceX = x,
            sourceY = y,
            sourceSide = side,
            sourceWidth = source.width,
            sourceHeight = source.height,
        )
        return RoiCrop(
            bitmap = masked,
            x = x,
            y = y,
            size = side,
            automatic = true,
            masked = true,
        )
    }

    private fun fallbackCrop(source: Bitmap, zoom: Float, minSide: Int): RoiCrop {
        val side = (minSide * zoom.coerceIn(0.35f, 1f)).toInt().coerceIn(32, minSide)
        val x = ((source.width - side) / 2).coerceIn(0, source.width - side)
        val y = ((source.height - side) / 2).coerceIn(0, source.height - side)
        val raw = Bitmap.createBitmap(source, x, y, side, side)
        val scaled = Bitmap.createScaledBitmap(raw, OUTPUT, OUTPUT, true)
        if (scaled !== raw) raw.recycle()
        return RoiCrop(
            bitmap = scaled,
            x = x,
            y = y,
            size = side,
            automatic = false,
            masked = false,
        )
    }

    /**
     * Paint every output pixel whose source location is not part of the chosen
     * blob (dilated by one pixel) to the dark MVTec background.
     */
    private fun maskSelectedPill(
        crop: Bitmap,
        labels: IntArray,
        chosen: Blob,
        sourceX: Int,
        sourceY: Int,
        sourceSide: Int,
        sourceWidth: Int,
        sourceHeight: Int,
    ): Bitmap {
        val w = crop.width
        val h = crop.height
        val out = IntArray(w * h)
        crop.getPixels(out, 0, w, 0, 0, w, h)

        val xScale = SEG.toFloat() / sourceWidth
        val yScale = SEG.toFloat() / sourceHeight
        val inMask = BooleanArray(w * h)
        for (oy in 0 until h) {
            val sy = sourceY + (oy + 0.5f) * sourceSide / h
            val my = (sy * yScale).toInt().coerceIn(0, SEG - 1)
            for (ox in 0 until w) {
                val sx = sourceX + (ox + 0.5f) * sourceSide / w
                val mx = (sx * xScale).toInt().coerceIn(0, SEG - 1)
                if (labels[my * SEG + mx] == chosen.label) inMask[oy * w + ox] = true
            }
        }

        // Fill holes inside the pill (imprint letters, speckles) without
        // filling the background, which is connected to the crop border.
        fillHoles(inMask, w, h)

        // Dilate by one pixel so anti-aliased pill edges are not cut off.
        val dilated = BooleanArray(w * h)
        for (oy in 0 until h) {
            for (ox in 0 until w) {
                if (!inMask[oy * w + ox]) continue
                for (dy in -1..1) {
                    val ny = oy + dy
                    if (ny < 0 || ny >= h) continue
                    for (dx in -1..1) {
                        val nx = ox + dx
                        if (nx < 0 || nx >= w) continue
                        dilated[ny * w + nx] = true
                    }
                }
            }
        }

        var kept = 0
        for (i in out.indices) {
            if (dilated[i]) kept++ else out[i] = DARK_BG
        }
        // If the mask is degenerate, do not return an all-black image.
        if (kept < w * h * 0.01f) return crop

        val masked = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
        masked.setPixels(out, 0, w, 0, 0, w, h)
        if (masked !== crop) crop.recycle()
        return masked
    }

    /** Mark every background region not connected to the crop border as pill. */
    private fun fillHoles(mask: BooleanArray, w: Int, h: Int) {
        val reached = BooleanArray(w * h)
        val stack = IntArray(w * h)
        var sp = 0

        fun push(index: Int) {
            if (!mask[index] && !reached[index]) {
                reached[index] = true
                stack[sp++] = index
            }
        }

        for (x in 0 until w) {
            push(x)
            push((h - 1) * w + x)
        }
        for (y in 0 until h) {
            push(y * w)
            push(y * w + w - 1)
        }
        while (sp > 0) {
            val index = stack[--sp]
            val x = index % w
            val y = index / w
            if (x > 0) push(index - 1)
            if (x < w - 1) push(index + 1)
            if (y > 0) push(index - w)
            if (y < h - 1) push(index + w)
        }
        for (i in mask.indices) {
            if (!mask[i] && !reached[i]) mask[i] = true
        }
    }

    private fun luminance(pixel: Int): Float {
        val r = (pixel shr 16) and 0xFF
        val g = (pixel shr 8) and 0xFF
        val b = pixel and 0xFF
        return (r * 299 + g * 587 + b * 114) / 1000f
    }

    /** Summed-area table with a zero row/column so box sums need no bounds tests. */
    private fun integralImage(values: FloatArray): DoubleArray {
        val stride = SEG + 1
        val integral = DoubleArray(stride * stride)
        for (y in 0 until SEG) {
            var rowSum = 0.0
            for (x in 0 until SEG) {
                rowSum += values[y * SEG + x]
                integral[(y + 1) * stride + (x + 1)] = integral[y * stride + (x + 1)] + rowSum
            }
        }
        return integral
    }

    private fun boxMean(integral: DoubleArray, y: Int, x: Int, radius: Int): Float {
        val stride = SEG + 1
        val x0 = (x - radius).coerceAtLeast(0)
        val y0 = (y - radius).coerceAtLeast(0)
        val x1 = (x + radius).coerceAtMost(SEG - 1)
        val y1 = (y + radius).coerceAtMost(SEG - 1)
        val sum = integral[(y1 + 1) * stride + (x1 + 1)] -
            integral[y0 * stride + (x1 + 1)] -
            integral[(y1 + 1) * stride + x0] +
            integral[y0 * stride + x0]
        return (sum / ((x1 - x0 + 1) * (y1 - y0 + 1))).toFloat()
    }

    private fun median(values: FloatArray): Float {
        val copy = values.copyOf()
        copy.sort()
        return copy[copy.size / 2]
    }

    /** 3x3 binary closing: joins one-pixel gaps in a pill outline. */
    private fun close3x3(mask: BooleanArray) {
        val dilated = dilate(mask)
        val closed = erode(dilated)
        System.arraycopy(closed, 0, mask, 0, mask.size)
    }

    private fun dilate(mask: BooleanArray): BooleanArray {
        val out = BooleanArray(SEG * SEG)
        for (y in 0 until SEG) {
            for (x in 0 until SEG) {
                if (!mask[y * SEG + x]) continue
                for (dy in -1..1) {
                    val ny = y + dy
                    if (ny < 0 || ny >= SEG) continue
                    for (dx in -1..1) {
                        val nx = x + dx
                        if (nx < 0 || nx >= SEG) continue
                        out[ny * SEG + nx] = true
                    }
                }
            }
        }
        return out
    }

    private fun erode(mask: BooleanArray): BooleanArray {
        val out = BooleanArray(SEG * SEG)
        for (y in 0 until SEG) {
            for (x in 0 until SEG) {
                if (!mask[y * SEG + x]) continue
                var keep = true
                for (dy in -1..1) {
                    val ny = y + dy
                    if (ny < 0 || ny >= SEG) continue
                    for (dx in -1..1) {
                        val nx = x + dx
                        if (nx < 0 || nx >= SEG) continue
                        if (!mask[ny * SEG + nx]) {
                            keep = false
                            break
                        }
                    }
                    if (!keep) break
                }
                out[y * SEG + x] = keep
            }
        }
        return out
    }
}
