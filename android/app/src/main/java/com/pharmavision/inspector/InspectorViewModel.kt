package com.pharmavision.inspector

import android.app.Application
import android.graphics.Bitmap
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import com.pharmavision.inspector.advisory.LlamaAdvisor
import com.pharmavision.inspector.data.InspectionRecord
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

data class InspectorUiState(
    val warming: Boolean = true,
    val busy: Boolean = false,
    val captured: Bitmap? = null,
    val lastResult: InspectionResult? = null,
    val batchId: String = "batch-001",
    val unitSeq: Int = 1,
    val history: List<InspectionRecord> = emptyList(),
    val totalInspected: Int = 0,
    val exportPath: String? = null,
    val llamaState: LlamaAdvisor.State = LlamaAdvisor.State.NotInstalled,
    val modelInstalled: Boolean = false,
    val llamaModelDir: String = "",
    val calibrating: Boolean = false,
    val calibCount: Int = 0,
    val calibTarget: Int = 10,
    val calibMessage: String? = null,
    val error: String? = null,
)

class InspectorViewModel(application: Application) : AndroidViewModel(application) {

    private val engine = InspectionEngine(application)

    private val _state = MutableStateFlow(InspectorUiState())
    val state: StateFlow<InspectorUiState> = _state.asStateFlow()

    init {
        _state.update {
            it.copy(
                modelInstalled = engine.llama.isInstalled,
                llamaModelDir = engine.llama.modelDir.absolutePath,
                llamaState = if (engine.llama.isInstalled) LlamaAdvisor.State.Loading else LlamaAdvisor.State.NotInstalled,
            )
        }
        viewModelScope.launch {
            engine.warmUp()
            _state.update { it.copy(warming = false) }
            refreshHistory()
            engine.llama.prepare()
            _state.update { it.copy(llamaState = engine.llama.state) }
        }
    }

    fun setBatch(batch: String) {
        _state.update { it.copy(batchId = batch.ifBlank { "batch-001" }) }
    }

    fun inspect(bitmap: Bitmap) {
        if (_state.value.busy || _state.value.calibrating) return
        _state.update { it.copy(busy = true, error = null, captured = bitmap, exportPath = null) }
        viewModelScope.launch {
            try {
                val current = _state.value
                val unitId = "%s-%04d".format(current.batchId, current.unitSeq)
                val result = engine.inspect(bitmap, current.batchId, unitId)
                // A "no pill" frame is not logged, so it must not consume a unit id.
                val inspected = if (result.pillCount > 0) 1 else 0
                _state.update {
                    it.copy(
                        busy = false,
                        lastResult = result,
                        unitSeq = it.unitSeq + inspected,
                        totalInspected = it.totalInspected + inspected,
                        llamaState = engine.llama.state,
                    )
                }
                refreshHistory()
            } catch (error: Throwable) {
                _state.update { it.copy(busy = false, error = error.message ?: "inspection failed") }
            }
        }
    }

    fun relabelLlama() {
        viewModelScope.launch {
            engine.llama.prepare()
            _state.update { it.copy(llamaState = engine.llama.state) }
        }
    }

    /** Collect known-good units through the tablet camera and set thresholds. */
    fun startCalibration() {
        engine.startCalibration()
        _state.update {
            it.copy(
                calibrating = true,
                calibCount = 0,
                calibMessage = "Place a good pill and capture ${it.calibTarget} samples.",
                error = null,
            )
        }
    }

    fun cancelCalibration() {
        engine.cancelCalibration()
        _state.update { it.copy(calibrating = false, calibCount = 0, calibMessage = null) }
    }

    fun calibrate(bitmap: Bitmap) {
        if (_state.value.busy) return
        _state.update { it.copy(busy = true, error = null, captured = bitmap) }
        viewModelScope.launch {
            try {
                val score = engine.addCalibrationSample(bitmap)
                val count = engine.calibrationCount
                val target = _state.value.calibTarget
                if (score < 0f) {
                    _state.update {
                        it.copy(
                            busy = false,
                            calibMessage = "No pill detected — reposition and capture again.",
                        )
                    }
                    return@launch
                }
                if (count >= target) {
                    val result = engine.applyCalibration()
                    _state.update {
                        it.copy(
                            busy = false,
                            calibrating = false,
                            calibCount = count,
                            calibMessage = "Calibrated on $count good units · image %.3f · map %.3f"
                                .format(result.imageThreshold, result.mapThreshold),
                        )
                    }
                } else {
                    _state.update {
                        it.copy(
                            busy = false,
                            calibCount = count,
                            calibMessage = "Good sample $count/$target · score %.3f".format(score),
                        )
                    }
                }
            } catch (error: Throwable) {
                _state.update { it.copy(busy = false, error = error.message ?: "calibration failed") }
            }
        }
    }

    fun dismissCalibrationMessage() {
        _state.update { it.copy(calibMessage = null) }
    }

    fun export() {
        viewModelScope.launch {
            try {
                val file = withContext(Dispatchers.IO) { engine.log().exportCsv(getApplication<Application>()) }
                _state.update { it.copy(exportPath = file.absolutePath) }
            } catch (error: Throwable) {
                _state.update { it.copy(error = error.message ?: "export failed") }
            }
        }
    }

    fun clearHistory() {
        viewModelScope.launch {
            withContext(Dispatchers.IO) { engine.log().clear() }
            _state.update { it.copy(lastResult = null, captured = null, unitSeq = 1, totalInspected = 0) }
            refreshHistory()
        }
    }

    fun dismissError() {
        _state.update { it.copy(error = null, exportPath = null) }
    }

    fun reportError(message: String) {
        _state.update { it.copy(busy = false, error = message) }
    }

    private fun refreshHistory() {
        viewModelScope.launch {
            val history = withContext(Dispatchers.IO) { engine.log().recent(50) }
            _state.update { it.copy(history = history) }
        }
    }

    override fun onCleared() {
        engine.close()
        super.onCleared()
    }
}
