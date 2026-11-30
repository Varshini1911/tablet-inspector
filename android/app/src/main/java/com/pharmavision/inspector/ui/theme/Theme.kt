package com.pharmavision.inspector.ui.theme

import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.darkColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.ui.graphics.Color

val Navy = Color(0xFF0B1220)
val Surface = Color(0xFF131C2E)
val SurfaceHigh = Color(0xFF1C2740)
val Accent = Color(0xFF4FD1C5)
val Accept = Color(0xFF38C172)
val Rework = Color(0xFFF2C94C)
val Quarantine = Color(0xFFF2994A)
val Reject = Color(0xFFEB5757)
val Muted = Color(0xFF8FA3BF)

private val Scheme = darkColorScheme(
    primary = Accent,
    onPrimary = Navy,
    secondary = Accent,
    background = Navy,
    onBackground = Color(0xFFE6EDF7),
    surface = Surface,
    onSurface = Color(0xFFE6EDF7),
    surfaceVariant = SurfaceHigh,
    onSurfaceVariant = Muted,
    error = Reject,
)

@Composable
fun PharmaVisionTheme(content: @Composable () -> Unit) {
    MaterialTheme(colorScheme = Scheme, content = content)
}

fun verdictColor(verdict: String): Color = when (verdict) {
    "accept" -> Accept
    "rework" -> Rework
    "quarantine" -> Quarantine
    "reject" -> Reject
    else -> Muted
}
