"""Build the prompt sent to Llama 3.2 1B (ExecuTorch) from the vision summary."""

from __future__ import annotations

import json

SYSTEM_PROMPT = (
    "You are an offline quality-control assistant for pharmaceutical tablet and "
    "capsule inspection. You do not inspect images and you do not decide whether "
    "a unit passes. The vision system and the SOP rule table make that decision. "
    "Explain the result and recommend next steps for the operator. "
    "Reply with JSON only, matching this schema exactly: "
    '{"verdict": "accept|rework|quarantine|reject", '
    '"reason": "<=400 chars", '
    '"next_steps": ["<=200 chars", ... up to 5]}. '
    "Never invent measurements that are not in the summary."
)


def build_prompt(summary: dict) -> str:
    """Return the user-turn prompt for the advisory model."""
    payload = json.dumps(summary, separators=(",", ":"), sort_keys=True)
    return (
        "Vision summary (JSON):\n"
        f"{payload}\n\n"
        "Write the JSON response now. Do not add markdown or commentary."
    )


def build_messages(summary: dict) -> list[dict]:
    """Chat-template friendly message list for ExecuTorch Llama runners."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_prompt(summary)},
    ]
