package com.pharmavision.inspector.advisory

import org.json.JSONArray
import org.json.JSONObject

/**
 * Advisory guardrails: validate the Llama proposal, then apply the deterministic
 * SOP override table. The model never has the final say.
 *
 * Port of `advisory/guardrails.py` and `advisory/template_advisor.py`.
 */

private val VERDICT_ORDER = listOf("accept", "rework", "quarantine", "reject")
private val CONDITION = Regex("""^\s*(\w+)\s*(==|>=|<=|>|<)\s*([\w.]+)\s*$""")

/** Result of parsing/validating raw model text. */
data class LlamaParseResult(val proposal: Proposal?, val errors: List<String>) {
    val isValid: Boolean get() = proposal != null
}

/** Strip markdown fences and pull out the first balanced JSON object. */
fun extractJsonObject(raw: String): String? {
    val start = raw.indexOf('{')
    if (start < 0) return null
    var depth = 0
    var inString = false
    var escaped = false
    for (i in start until raw.length) {
        val c = raw[i]
        if (inString) {
            when {
                escaped -> escaped = false
                c == '\\' -> escaped = true
                c == '"' -> inString = false
            }
        } else {
            when (c) {
                '"' -> inString = true
                '{' -> depth++
                '}' -> {
                    depth--
                    if (depth == 0) return raw.substring(start, i + 1)
                }
            }
        }
    }
    return null
}

/**
 * Validate against `llama_output_schema.json`: required verdict/reason/next_steps,
 * verdict enum, reason <= 400 chars, <= 5 steps of <= 200 chars, no extra keys.
 */
fun validateLlamaOutput(json: JSONObject): List<String> {
    val errors = mutableListOf<String>()
    val allowed = setOf("verdict", "reason", "next_steps")
    val keys = json.keys()
    while (keys.hasNext()) {
        val key = keys.next()
        if (key !in allowed) errors += "$key: additional property is not allowed"
    }
    val verdict = json.optString("verdict", "")
    if (verdict !in VERDICT_ORDER) errors += "verdict: must be one of $VERDICT_ORDER"
    if (!json.has("reason") || json.opt("reason") !is String) {
        errors += "reason: required string"
    } else if (json.getString("reason").length > 400) {
        errors += "reason: longer than 400 characters"
    }
    if (!json.has("next_steps") || json.opt("next_steps") !is JSONArray) {
        errors += "next_steps: required array"
    } else {
        val steps = json.getJSONArray("next_steps")
        if (steps.length() > 5) errors += "next_steps: more than 5 items"
        for (i in 0 until steps.length()) {
            val item = steps.opt(i)
            if (item !is String) errors += "next_steps/$i: must be a string"
            else if (item.length > 200) errors += "next_steps/$i: longer than 200 characters"
        }
    }
    return errors
}

fun parseLlamaOutput(raw: String): LlamaParseResult {
    val payload = extractJsonObject(raw)
        ?: return LlamaParseResult(null, listOf("<root>: no JSON object found"))
    return try {
        val json = JSONObject(payload)
        val errors = validateLlamaOutput(json)
        if (errors.isNotEmpty()) return LlamaParseResult(null, errors)
        val steps = json.getJSONArray("next_steps").let { array -> List(array.length()) { array.getString(it) } }
        LlamaParseResult(
            Proposal(
                verdict = json.getString("verdict"),
                reason = json.getString("reason"),
                nextSteps = steps,
            ),
            emptyList(),
        )
    } catch (error: Exception) {
        LlamaParseResult(null, listOf("<root>: ${error.message}"))
    }
}

private fun resolve(field: String, summary: VisionSummary, rules: SopRules): Any = when (field) {
    "recent_defect_rate" -> summary.recentDefectRate
    "severity" -> summary.severity
    "anomaly_score" -> summary.anomalyScore
    "minor_max_area_ratio" -> rules.minorMaxAreaRatio
    "major_max_area_ratio" -> rules.majorMaxAreaRatio
    "critical_min_anomaly_score" -> rules.criticalMinAnomalyScore
    else -> throw IllegalArgumentException("unknown guardrail field: $field")
}

private fun conditionHolds(condition: String, summary: VisionSummary, rules: SopRules): Boolean {
    val match = CONDITION.matchEntire(condition) ?: return false
    val (field, op, raw) = match.destructured
    val left = resolve(field, summary, rules)
    val rightNumber = raw.toFloatOrNull()
    if (left is String || rightNumber == null) {
        val leftText = left.toString()
        val rightText = raw
        return when (op) {
            "==" -> leftText == rightText
            ">" -> leftText > rightText
            "<" -> leftText < rightText
            ">=" -> leftText >= rightText
            "<=" -> leftText <= rightText
            else -> false
        }
    }
    val right = rightNumber
    val leftNumber = when (left) {
        is Float -> left
        is Number -> left.toFloat()
        else -> left.toString().toFloatOrNull() ?: return false
    }
    return when (op) {
        "==" -> leftNumber == right
        ">" -> leftNumber > right
        "<" -> leftNumber < right
        ">=" -> leftNumber >= right
        "<=" -> leftNumber <= right
        else -> false
    }
}

private fun raiseTo(verdict: String, minimum: String, order: List<String>): String =
    if (order.indexOf(minimum) > order.indexOf(verdict)) minimum else verdict

fun applyOverrides(proposedVerdict: String, summary: VisionSummary, rules: SopRules): Decision {
    require(proposedVerdict in VERDICT_ORDER) { "invalid verdict $proposedVerdict" }
    val order = rules.verdictOrder.ifEmpty { VERDICT_ORDER }
    var final = proposedVerdict
    val triggered = mutableListOf<Override>()

    for (rule in rules.overrides) {
        val whenClause = rule.optString("when")
        if (!conditionHolds(whenClause, summary, rules)) continue
        val before = final
        rule.optString("force_verdict").takeIf { it.isNotEmpty() }?.let { forced ->
            if (order.indexOf(forced) >= order.indexOf(final)) final = forced
        }
        rule.optString("min_verdict").takeIf { it.isNotEmpty() }?.let { minimum ->
            final = raiseTo(final, minimum, order)
        }
        if (final != before) {
            triggered += Override(
                id = rule.optString("id", ""),
                whenClause = whenClause,
                from = before,
                to = final,
                reason = rule.optString("reason", ""),
            )
        }
    }
    return Decision(
        verdict = final,
        proposed = proposedVerdict,
        reason = "",
        nextSteps = emptyList(),
        overrides = triggered,
        source = "llama",
    )
}

/** Validate a proposal, apply SOP overrides, and produce the final decision. */
fun decide(summary: VisionSummary, proposal: Proposal, rules: SopRules): Decision {
    val decision = applyOverrides(proposal.verdict, summary, rules)
    return decision.copy(
        reason = decision.overrides.lastOrNull()?.reason?.takeIf { it.isNotEmpty() } ?: proposal.reason,
        nextSteps = proposal.nextSteps,
        source = "llama",
    )
}

/** Deterministic fallback used when Llama is unavailable or emits invalid JSON. */
object TemplateAdvisor {
    private val severityVerdict = mapOf(
        "none" to "accept",
        "minor" to "rework",
        "major" to "quarantine",
        "critical" to "reject",
    )

    private val nextSteps = mapOf(
        "none" to listOf(
            "Return the unit to the line.",
            "Continue the current batch and keep the fixed lighting setup.",
        ),
        "minor" to listOf(
            "Re-check the unit under the same lighting.",
            "If the mark repeats, inspect the punch or die for wear.",
        ),
        "major" to listOf(
            "Quarantine the unit for supervisor review.",
            "Inspect the last 20 units from the same batch.",
        ),
        "critical" to listOf(
            "Reject the unit and stop the line for a tooling check.",
            "Quarantine the current batch and notify the shift supervisor.",
        ),
    )

    fun advise(summary: VisionSummary): Proposal {
        val verdict = severityVerdict[summary.severity] ?: "quarantine"
        val largest = summary.regions.maxOfOrNull { it.areaRatio } ?: 0f
        val reason = if (summary.severity == "none") {
            "No defect regions found (anomaly score ${"%.2f".format(summary.anomalyScore)})."
        } else {
            buildString {
                append(summary.severity.replaceFirstChar { it.uppercase() })
                append(" anomaly: ${summary.regions.size} region(s), largest ")
                append("%.1f%%".format(largest * 100f))
                append(" of the surface, score ${"%.2f".format(summary.anomalyScore)}.")
                if (summary.recentDefectRate > 0f) {
                    append(" Recent defect rate is ${"%.1f%%".format(summary.recentDefectRate * 100f)}.")
                }
            }
        }
        return Proposal(
            verdict = verdict,
            reason = reason.take(400),
            nextSteps = nextSteps[summary.severity] ?: nextSteps.getValue("major"),
        )
    }

    fun decide(summary: VisionSummary, rules: SopRules): Decision {
        val proposal = advise(summary)
        val decision = applyOverrides(proposal.verdict, summary, rules)
        return decision.copy(
            reason = decision.overrides.lastOrNull()?.reason?.takeIf { it.isNotEmpty() } ?: proposal.reason,
            nextSteps = proposal.nextSteps,
            source = "template",
        )
    }
}
