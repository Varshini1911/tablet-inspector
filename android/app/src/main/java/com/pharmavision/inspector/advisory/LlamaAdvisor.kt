package com.pharmavision.inspector.advisory

import android.content.Context
import android.util.Log
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import org.pytorch.executorch.extension.llm.LlmCallback
import org.pytorch.executorch.extension.llm.LlmModule
import java.io.File

/**
 * Llama 3.2 1B on ExecuTorch (SpinQuant INT4). The model only *proposes* an
 * advisory payload; `Guardrails.decide` applies the SOP table afterwards.
 *
 * The `.pte` and tokenizer are far too large for the APK, so they are pushed to
 * the app's external files directory. See `scripts/push_models.sh`.
 */
class LlamaAdvisor(private val context: Context) {

    sealed interface State {
        data object NotInstalled : State
        data object Loading : State
        data object Ready : State
        data class Failed(val message: String) : State
    }

    private val mutex = Mutex()
    private var module: LlmModule? = null
    @Volatile var state: State = State.NotInstalled
        private set

    val modelDir: File get() = File(context.getExternalFilesDir(null), "models/llama32-1b")
    private val pteFile: File? get() = modelDir.listFiles { file -> file.extension == "pte" }?.firstOrNull()
    private val tokenizerFile: File? get() =
        listOf("tokenizer.model", "tokenizer.bin").map { File(modelDir, it) }.firstOrNull { it.isFile }

    val isInstalled: Boolean get() = pteFile != null && tokenizerFile != null

    /** Load the native module off the main thread. Safe to call repeatedly. */
    suspend fun prepare(): State = withContext(Dispatchers.IO) {
        mutex.withLock {
            if (state is State.Ready) return@withLock state
            val pte = pteFile
            val tokenizer = tokenizerFile
            if (pte == null || tokenizer == null) {
                Log.w(TAG, "Llama not installed: need *.pte + tokenizer.model in ${modelDir.absolutePath}; " +
                    "found ${modelDir.listFiles()?.joinToString { it.name } ?: "no folder"}")
                state = State.NotInstalled
                return@withLock state
            }
            state = State.Loading
            state = try {
                // The Builder classes are internal in the 1.5.1 AAR; use the
                // public convenience constructor instead.
                val loaded = LlmModule(
                    LlmModule.MODEL_TYPE_TEXT,
                    pte.absolutePath,
                    tokenizer.absolutePath,
                    0f,
                )
                loaded.load()
                module = loaded
                Log.i(TAG, "Llama loaded from ${pte.name} (${pte.length() / (1024 * 1024)} MB)")
                State.Ready
            } catch (error: Throwable) {
                // Typical causes: .pte exported with a newer ExecuTorch than the
                // runtime AAR, a truncated adb push, or out-of-memory.
                Log.e(TAG, "Llama load failed for ${pte.absolutePath}", error)
                State.Failed(error.message ?: error.javaClass.simpleName)
            }
            state
        }
    }

    /**
     * Ask the model for an advisory proposal. Returns `null` when the model is
     * unavailable or its text is not schema-valid, so callers use the template.
     */
    suspend fun propose(summary: VisionSummary): LlamaParseResult? = withContext(Dispatchers.IO) {
        val current = module ?: return@withContext null
        val raw = StringBuilder()
        try {
            mutex.withLock {
                current.resetContext()
                // echo=false: the callback must contain only new tokens, otherwise
                // the schema example inside the prompt would be parsed as the answer.
                current.generate(prompt(summary), 768, object : LlmCallback {
                    override fun onResult(result: String) {
                        raw.append(result)
                    }
                }, false)
            }
        } catch (error: Throwable) {
            Log.e(TAG, "Llama generation failed", error)
            return@withContext LlamaParseResult(
                null,
                listOf("<root>: generation failed: ${error.message}"),
            )
        }
        parseLlamaOutput(raw.toString())
    }

    fun close() {
        runCatching { module?.close() }
        module = null
        state = State.NotInstalled
    }

    private companion object {
        const val TAG = "PharmaVision"
    }

    private fun prompt(summary: VisionSummary): String = buildString {
        // Llama 3.2 Instruct chat template. The tokenizer is configured with
        // numBos=0 by the 1.5.1 LlmModule, so the BOS token is written here.
        append("<|begin_of_text|>")
        append("<|start_header_id|>system<|end_header_id|>\n\n")
        append("You are a pharmaceutical line inspection assistant. ")
        append("A vision model inspected one tablet. Read the JSON summary and reply with ONE JSON object only. ")
        append("Do not invent measurements. Do not add commentary or markdown fences.")
        append("<|eot_id|>")
        append("<|start_header_id|>user<|end_header_id|>\n\n")
        append("Vision summary:\n")
        append(summary.toJson().toString())
        append("\n\nChoose verdict from: accept, rework, quarantine, reject. ")
        append("Rules of thumb: none=accept, minor=rework, major=quarantine, critical=reject. ")
        append("Reply with exactly this shape:\n")
        append("""{"verdict":"accept|rework|quarantine|reject","reason":"<=400 chars","next_steps":["<=200 chars"]}""")
        append("<|eot_id|>")
        append("<|start_header_id|>assistant<|end_header_id|>\n\n")
    }
}
