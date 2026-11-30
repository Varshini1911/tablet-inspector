package com.pharmavision.inspector.ui

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.Matrix
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageCapture
import androidx.camera.core.ImageCaptureException
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.CameraAlt
import androidx.compose.material.icons.filled.CheckCircle
import androidx.compose.material.icons.filled.CloudOff
import androidx.compose.material.icons.filled.Memory
import androidx.compose.material.icons.filled.Share
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.IntOffset
import androidx.compose.ui.unit.IntSize
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.content.ContextCompat
import androidx.lifecycle.compose.LocalLifecycleOwner
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.pharmavision.inspector.InspectionResult
import com.pharmavision.inspector.InspectorUiState
import com.pharmavision.inspector.InspectorViewModel
import com.pharmavision.inspector.advisory.LlamaAdvisor
import com.pharmavision.inspector.data.InspectionRecord
import com.pharmavision.inspector.ui.theme.Accept
import com.pharmavision.inspector.ui.theme.Accent
import com.pharmavision.inspector.ui.theme.Muted
import com.pharmavision.inspector.ui.theme.Surface
import com.pharmavision.inspector.ui.theme.SurfaceHigh
import com.pharmavision.inspector.ui.theme.verdictColor
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun InspectorScreen(viewModel: InspectorViewModel) {
    val state by viewModel.state.collectAsStateWithLifecycle()
    val context = LocalContext.current
    var hasCamera by remember {
        mutableStateOf(
            ContextCompat.checkSelfPermission(context, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED
        )
    }
    val permissionLauncher = rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
        hasCamera = granted
    }
    val imageCapture = remember { ImageCapture.Builder().setCaptureMode(ImageCapture.CAPTURE_MODE_MINIMIZE_LATENCY).build() }

    Scaffold(
        topBar = {
            TopAppBar(
                title = {
                    Column {
                        Text("PharmaVision Inspector", fontWeight = FontWeight.SemiBold)
                        Text(
                            "EfficientAD · ONNX Runtime · ExecuTorch",
                            fontSize = 11.sp,
                            color = Muted,
                        )
                    }
                },
                colors = TopAppBarDefaults.topAppBarColors(containerColor = Surface),
            )
        },
        containerColor = MaterialTheme.colorScheme.background,
    ) { padding ->
        Column(
            modifier = Modifier
                .padding(padding)
                .fillMaxSize()
                .verticalScroll(rememberScrollState())
                .padding(horizontal = 16.dp, vertical = 12.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp),
        ) {
            StatusRow(state, onRetryLlama = viewModel::relabelLlama)
            LlamaHint(state)

            Card(shape = RoundedCornerShape(18.dp), colors = CardDefaults.cardColors(containerColor = Surface)) {
                Column(Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
                    Box(
                        modifier = Modifier
                            .fillMaxWidth()
                            .aspectRatio(3f / 4f)
                            .clip(RoundedCornerShape(14.dp))
                            .background(Color.Black),
                        contentAlignment = Alignment.Center,
                    ) {
                        if (hasCamera) {
                            CameraPreview(
                                imageCapture = imageCapture,
                                modifier = Modifier.fillMaxSize(),
                            )
                        } else {
                            Column(
                                horizontalAlignment = Alignment.CenterHorizontally,
                                verticalArrangement = Arrangement.spacedBy(8.dp),
                            ) {
                                Icon(Icons.Filled.CameraAlt, contentDescription = null, tint = Muted)
                                Text("Camera permission is required", color = Muted)
                                Button(onClick = { permissionLauncher.launch(Manifest.permission.CAMERA) }) {
                                    Text("Enable camera")
                                }
                            }
                        }
                        if (state.warming || state.busy) {
                            Box(
                                Modifier
                                    .fillMaxSize()
                                    .background(Color.Black.copy(alpha = 0.45f)),
                                contentAlignment = Alignment.Center,
                            ) {
                                Column(horizontalAlignment = Alignment.CenterHorizontally) {
                                    CircularProgressIndicator(color = Accent)
                                    Spacer(Modifier.height(8.dp))
                                    Text(
                                        if (state.warming) "Loading detector…" else "Inspecting unit…",
                                        color = Color.White,
                                    )
                                }
                            }
                        }
                    }
                    OutlinedTextField(
                        value = state.batchId,
                        onValueChange = viewModel::setBatch,
                        label = { Text("Batch ID") },
                        singleLine = true,
                        modifier = Modifier.fillMaxWidth(),
                    )
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.spacedBy(10.dp),
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        if (state.calibrating) {
                            OutlinedButton(onClick = viewModel::cancelCalibration) {
                                Text("Cancel calibration")
                            }
                            Text(
                                "${state.calibCount}/${state.calibTarget} good",
                                color = Muted,
                                fontSize = 12.sp,
                            )
                        } else {
                            OutlinedButton(onClick = viewModel::startCalibration) {
                                Text("Calibrate on good units")
                            }
                        }
                    }
                    Button(
                        onClick = {
                            capture(
                                imageCapture,
                                ContextCompat.getMainExecutor(context),
                                onBitmap = { bitmap ->
                                    if (state.calibrating) viewModel.calibrate(bitmap)
                                    else viewModel.inspect(bitmap)
                                },
                                onError = viewModel::reportError,
                            )
                        },
                        enabled = hasCamera && !state.busy && !state.warming,
                        modifier = Modifier
                            .fillMaxWidth()
                            .height(54.dp),
                        shape = RoundedCornerShape(14.dp),
                    ) {
                        Icon(Icons.Filled.CameraAlt, contentDescription = null)
                        Spacer(Modifier.width(8.dp))
                        Text(
                            when {
                                state.busy && state.calibrating -> "Adding sample…"
                                state.busy -> "Inspecting…"
                                state.calibrating -> "Add good sample (${state.calibCount}/${state.calibTarget})"
                                else -> "Capture & Inspect"
                            },
                            fontSize = 16.sp,
                        )
                    }
                }
            }

            state.error?.let { message ->
                InfoCard(
                    title = "Error",
                    body = message,
                    color = MaterialTheme.colorScheme.error,
                    action = "Dismiss",
                    onAction = viewModel::dismissError,
                )
            }
            state.exportPath?.let { path ->
                InfoCard(
                    title = "CSV exported",
                    body = path,
                    color = Accept,
                    action = "Dismiss",
                    onAction = viewModel::dismissError,
                )
            }
            state.calibMessage?.let { message ->
                InfoCard(
                    title = if (state.calibrating) "Calibration" else "Calibration complete",
                    body = message,
                    color = Accent,
                    action = "Dismiss",
                    onAction = viewModel::dismissCalibrationMessage,
                )
            }

            state.lastResult?.let { result ->
                ResultPanel(result, state.captured)
            }

            Row(horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                OutlinedButton(onClick = viewModel::export, modifier = Modifier.weight(1f)) {
                    Icon(Icons.Filled.Share, contentDescription = null)
                    Spacer(Modifier.width(6.dp))
                    Text("Export CSV")
                }
                OutlinedButton(onClick = viewModel::clearHistory, modifier = Modifier.weight(1f)) {
                    Text("Clear log")
                }
            }

            if (state.history.isNotEmpty()) {
                HistoryCard(state.history)
            }
            Spacer(Modifier.height(24.dp))
        }
    }
}

@Composable
private fun StatusRow(state: InspectorUiState, onRetryLlama: () -> Unit) {
    Row(horizontalArrangement = Arrangement.spacedBy(8.dp), modifier = Modifier.fillMaxWidth()) {
        StatusChip(Icons.Filled.CloudOff, "Offline", Accent)
        val (label, color) = when (val llama = state.llamaState) {
            is LlamaAdvisor.State.Ready -> "Llama ready" to Accept
            is LlamaAdvisor.State.Loading -> "Llama loading" to Color(0xFFF2C94C)
            is LlamaAdvisor.State.Failed -> "Llama error" to MaterialTheme.colorScheme.error
            LlamaAdvisor.State.NotInstalled -> "Template mode" to Muted
        }
        StatusChip(Icons.Filled.Memory, label, color, onClick = onRetryLlama)
        Spacer(Modifier.weight(1f))
        StatusChip(Icons.Filled.CheckCircle, "${state.totalInspected}", Muted)
    }
}

/** Say why Llama is not running instead of only showing a chip colour. */
@Composable
private fun LlamaHint(state: InspectorUiState) {
    val text: String? = when (val llama = state.llamaState) {
        is LlamaAdvisor.State.Failed ->
            "Llama failed to load: ${llama.message}. Tap the chip to retry; see adb logcat -s PharmaVision."
        LlamaAdvisor.State.NotInstalled ->
            "No Llama model found in ${state.llamaModelDir} (needs one .pte + tokenizer.model). " +
                "Run scripts/push_models.sh, then tap the chip."
        else -> null
    }
    if (text != null) Text(text, color = Muted, fontSize = 11.sp)
}

@Composable
private fun StatusChip(
    icon: androidx.compose.ui.graphics.vector.ImageVector,
    label: String,
    color: Color,
    onClick: (() -> Unit)? = null,
) {
    Surface(
        color = SurfaceHigh,
        shape = RoundedCornerShape(999.dp),
        modifier = Modifier.then(
            if (onClick != null) Modifier.clickable(onClick = onClick) else Modifier
        ),
    ) {
        Row(
            Modifier.padding(horizontal = 10.dp, vertical = 6.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(6.dp),
        ) {
            Icon(icon, contentDescription = null, tint = color, modifier = Modifier.size(14.dp))
            Text(label, fontSize = 12.sp, color = color)
        }
    }
}

@Composable
private fun CameraPreview(imageCapture: ImageCapture, modifier: Modifier = Modifier) {
    val context = LocalContext.current
    val lifecycleOwner = LocalLifecycleOwner.current
    val previewView = remember {
        PreviewView(context).apply {
            scaleType = PreviewView.ScaleType.FILL_CENTER
            implementationMode = PreviewView.ImplementationMode.COMPATIBLE
        }
    }
    DisposableEffect(lifecycleOwner) {
        val future = ProcessCameraProvider.getInstance(context)
        val executor = ContextCompat.getMainExecutor(context)
        future.addListener({
            runCatching {
                val provider = future.get()
                val preview = Preview.Builder().build().also { it.setSurfaceProvider(previewView.surfaceProvider) }
                provider.unbindAll()
                provider.bindToLifecycle(
                    lifecycleOwner,
                    CameraSelector.DEFAULT_BACK_CAMERA,
                    preview,
                    imageCapture,
                )
            }
        }, executor)
        onDispose { runCatching { future.get().unbindAll() } }
    }
    AndroidView(factory = { previewView }, modifier = modifier)
}

private fun capture(
    imageCapture: ImageCapture,
    executor: java.util.concurrent.Executor,
    onBitmap: (Bitmap) -> Unit,
    onError: (String) -> Unit,
) {
    imageCapture.takePicture(executor, object : ImageCapture.OnImageCapturedCallback() {
        override fun onCaptureSuccess(image: ImageProxy) {
            try {
                val captured = image.toBitmap()
                val rotation = image.imageInfo.rotationDegrees
                val scaled = downscale(captured, 1280)
                val oriented = if (rotation == 0) scaled else Bitmap.createBitmap(
                    scaled, 0, 0, scaled.width, scaled.height,
                    Matrix().apply { postRotate(rotation.toFloat()) }, true,
                ).also { if (it !== scaled) scaled.recycle() }
                onBitmap(oriented)
            } catch (error: Throwable) {
                onError(error.message ?: "could not decode frame")
            } finally {
                image.close()
            }
        }

        override fun onError(exception: ImageCaptureException) {
            onError(exception.message ?: "capture failed")
        }
    })
}

/** Camera frames can be 12–50 MP; the detector only needs 256 px. */
private fun downscale(bitmap: Bitmap, maxDimension: Int): Bitmap {
    val longest = maxOf(bitmap.width, bitmap.height)
    if (longest <= maxDimension) return bitmap
    val scale = maxDimension.toFloat() / longest
    val width = (bitmap.width * scale).toInt().coerceAtLeast(1)
    val height = (bitmap.height * scale).toInt().coerceAtLeast(1)
    val scaled = Bitmap.createScaledBitmap(bitmap, width, height, true)
    if (scaled !== bitmap) bitmap.recycle()
    return scaled
}

@Composable
private fun ResultPanel(result: InspectionResult, captured: Bitmap?) {
    val summary = result.summary
    val decision = result.decision
    val color = verdictColor(decision.verdict)
    Card(shape = RoundedCornerShape(18.dp), colors = CardDefaults.cardColors(containerColor = Surface)) {
        Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(12.dp)) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Column(Modifier.weight(1f)) {
                    Text("Unit ${summary.unitId}", color = Muted, fontSize = 12.sp)
                    Text(
                        decision.verdict.uppercase(),
                        color = color,
                        fontSize = 30.sp,
                        fontWeight = FontWeight.Bold,
                    )
                }
                Column(horizontalAlignment = Alignment.End) {
                    Text("score %.3f".format(summary.anomalyScore), color = Muted, fontSize = 12.sp)
                    Text("severity ${summary.severity}", color = color, fontSize = 14.sp)
                }
            }

            Row(
                horizontalArrangement = Arrangement.spacedBy(8.dp),
                modifier = Modifier.fillMaxWidth(),
            ) {
                Metric("Detect", "${result.detectionMs} ms", Modifier.weight(1f))
                Metric("Advice", "${result.advisoryMs} ms", Modifier.weight(1f))
                Metric("Total", "${result.totalMs} ms", Modifier.weight(1f))
                Metric("Engine", decision.source, Modifier.weight(1f))
            }

            summary.regions.firstOrNull()?.let { region ->
                val types = summary.regions
                    .mapNotNull { r -> r.defectType?.let { it to (r.typeConfidence ?: 0f) } }
                    .groupBy({ it.first }, { it.second })
                    .mapValues { entry -> entry.value.maxOrNull() ?: 0f }
                    .entries
                    .sortedByDescending { it.value }
                    .take(2)
                Text(
                    buildString {
                        append("${summary.regions.size} hot region(s), largest ")
                        append("%.1f%%".format(region.areaRatio * 100f))
                        if (types.isEmpty()) {
                            append(" · type uncertain")
                        } else {
                            append(" · ")
                            append(types.joinToString(", ") { "${it.key} %.0f%%".format(it.value * 100f) })
                        }
                    },
                    color = Muted,
                    fontSize = 13.sp,
                )
            }

            Text(
                "%d pill%s · %d masked · thresholds img %.3f · map %.3f%s".format(
                    result.pillCount,
                    if (result.pillCount == 1) "" else "s",
                    result.maskedPills,
                    result.imageThreshold,
                    result.mapThreshold,
                    if (result.roiAutomatic) " · auto crop" else " · centre crop",
                ),
                color = Muted,
                fontSize = 11.sp,
            )

            if (decision.proposed != decision.verdict) {
                Text(
                    "Model proposed ${decision.proposed}; SOP raised it to ${decision.verdict}.",
                    color = Color(0xFFF2C94C),
                    fontSize = 13.sp,
                )
            }

            Text(decision.reason, color = MaterialTheme.colorScheme.onSurface, fontSize = 14.sp)

            if (decision.nextSteps.isNotEmpty()) {
                Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
                    Text("Next steps", color = Muted, fontSize = 12.sp, fontWeight = FontWeight.SemiBold)
                    decision.nextSteps.forEach { step ->
                        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                            Text("•", color = color)
                            Text(step, color = MaterialTheme.colorScheme.onSurface, fontSize = 14.sp)
                        }
                    }
                }
            }

            decision.overrides.forEach { override ->
                Text(
                    "SOP ${override.id}: ${override.from} → ${override.to} · ${override.reason}",
                    color = Color(0xFFF2C94C),
                    fontSize = 12.sp,
                )
            }

            Box(
                Modifier
                    .fillMaxWidth()
                    .aspectRatio(1f)
                    .clip(RoundedCornerShape(12.dp)),
            ) {
                AnnotatedCapture(result, captured)
            }
        }
    }
}

@Composable
private fun Metric(label: String, value: String, modifier: Modifier = Modifier) {
    Column(
        modifier
            .background(SurfaceHigh, RoundedCornerShape(10.dp))
            .padding(horizontal = 10.dp, vertical = 6.dp),
    ) {
        Text(label, color = Muted, fontSize = 10.sp)
        Text(
            value,
            color = MaterialTheme.colorScheme.onSurface,
            fontSize = 11.sp,
            fontWeight = FontWeight.SemiBold,
            maxLines = 1,
        )
    }
}

@Composable
private fun AnnotatedCapture(result: InspectionResult, captured: Bitmap?) {
    val image = remember(captured) { captured?.asImageBitmap() }
    Canvas(Modifier.fillMaxSize().background(Color(0xFF0F1726))) {
        if (image != null) {
            val scale = minOf(size.width / image.width, size.height / image.height)
            val drawW = (image.width * scale).toInt()
            val drawH = (image.height * scale).toInt()
            val drawX = ((size.width - drawW) / 2f).toInt()
            val drawY = ((size.height - drawH) / 2f).toInt()
            drawImage(
                image = image,
                dstOffset = IntOffset(drawX, drawY),
                dstSize = IntSize(drawW, drawH),
            )
            val sx = drawW / 256f
            val sy = drawH / 256f
            for (region in result.summary.regions) {
                drawRect(
                    color = Color(0xFFEB5757),
                    topLeft = Offset(drawX + region.x * sx, drawY + region.y * sy),
                    size = Size(region.w * sx, region.h * sy),
                    style = Stroke(width = 4f),
                )
            }
        } else {
            val scale = minOf(size.width, size.height) / 256f
            val offsetX = (size.width - 256f * scale) / 2f
            val offsetY = (size.height - 256f * scale) / 2f
            for (region in result.summary.regions) {
                drawRect(
                    color = Color(0xFFEB5757),
                    topLeft = Offset(offsetX + region.x * scale, offsetY + region.y * scale),
                    size = Size(region.w * scale, region.h * scale),
                    style = Stroke(width = 3f),
                )
            }
        }
    }
}

@Composable
private fun HistoryCard(records: List<InspectionRecord>) {
    val formatter = remember { SimpleDateFormat("HH:mm:ss", Locale.US) }
    Card(shape = RoundedCornerShape(18.dp), colors = CardDefaults.cardColors(containerColor = Surface)) {
        Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
            Text("Recent inspections", fontWeight = FontWeight.SemiBold)
            records.take(8).forEach { record ->
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Box(
                        Modifier
                            .size(10.dp)
                            .background(verdictColor(record.verdict), RoundedCornerShape(999.dp)),
                    )
                    Spacer(Modifier.width(10.dp))
                    Column(Modifier.weight(1f)) {
                        Text(record.unitId, fontSize = 13.sp)
                        Text(
                            "${record.severity} · %.3f · ${record.regionCount} region(s)".format(record.anomalyScore),
                            color = Muted,
                            fontSize = 11.sp,
                        )
                    }
                    Column(horizontalAlignment = Alignment.End) {
                        Text(record.verdict, color = verdictColor(record.verdict), fontSize = 12.sp)
                        Text(formatter.format(Date(record.timestamp)), color = Muted, fontSize = 10.sp)
                    }
                }
            }
        }
    }
}

@Composable
private fun InfoCard(title: String, body: String, color: Color, action: String, onAction: () -> Unit) {
    Card(shape = RoundedCornerShape(14.dp), colors = CardDefaults.cardColors(containerColor = SurfaceHigh)) {
        Column(Modifier.padding(14.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Text(title, color = color, fontWeight = FontWeight.SemiBold, modifier = Modifier.weight(1f))
                TextButton(onClick = onAction) { Text(action) }
            }
            Text(body, color = MaterialTheme.colorScheme.onSurface, fontSize = 13.sp)
        }
    }
}
