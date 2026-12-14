"""Versioned blind A/B prompts and strict JSON vote parsing for three-round judging."""

from __future__ import annotations

import json
import math
import re
from typing import Any

from .blinding import VALID_RAW_LABELS
from .io_safety import DIRECTIONS

PROMPT_VERSION = "m3-three-round-v1"
VALID_CONFIDENCE_LEVELS = ("low", "medium", "high")

LANGUAGE_NAMES: dict[str, str] = {
    "uzn_Latn": "Northern Uzbek (Latin script)",
    "kaz_Cyrl": "Kazakh (Cyrillic script)",
}

_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)

SYSTEM_PROMPT = (
    "You are an impartial bilingual translation evaluation judge. "
    "Compare two anonymous candidate translations (Translation A and Translation B) "
    "of the same source sentence. System identities are hidden; never guess or mention "
    "which translation system produced A or B. Prioritize meaning accuracy, preservation "
    "of names, numbers, dates, times, quantities, and key relationships, plus target-script "
    "correctness and naturalness. "
    "Choose exactly one label from: A, B, TIE, or REVIEW. "
    "Use REVIEW whenever you have low confidence, cannot reliably verify the meaning in the "
    "source or target language, or see an ambiguous difference that requires human inspection. "
    "Respond with a single valid JSON object only, with no extra prose."
)


def _language_pair_names(direction: str) -> tuple[str, str]:
    if direction not in DIRECTIONS:
        raise ValueError(f"unsupported direction {direction!r}")
    src_code, tgt_code = DIRECTIONS[direction]
    return LANGUAGE_NAMES[src_code], LANGUAGE_NAMES[tgt_code]


def _json_schema_instructions() -> str:
    return (
        "Return ONLY a JSON object with this exact schema:\n"
        "{\n"
        '  "label": "A" | "B" | "TIE" | "REVIEW",\n'
        '  "confidence": "high" | "medium" | "low",\n'
        '  "reason": "<1-3 concise sentences explaining the decision>",\n'
        '  "source_facts": ["<key names, numbers, times, dates, or relations from source>"],\n'
        '  "critical_spans": ["<changed, omitted, or preserved spans affecting quality>"]\n'
        "}"
    )


def build_blind_round_prompt(
    *,
    direction: str,
    source: str,
    candidate_a: str,
    candidate_b: str,
    round_number: int,
) -> tuple[str, str]:
    """Build stateless Round 1 or Round 2 blind A/B prompt (no reference, no route names)."""
    if round_number not in (1, 2):
        raise ValueError(f"blind round prompt only supports round 1 or 2, got {round_number}")
    source_lang, target_lang = _language_pair_names(direction)
    # Round 1 and Round 2 intentionally use identical wording so Round 2 gives
    # zero hint that A and B were swapped from an earlier session.
    user_prompt = (
        f"Language pair: {source_lang} -> {target_lang}\n\n"
        f"Source sentence:\n{source}\n\n"
        f"Translation A:\n{candidate_a}\n\n"
        f"Translation B:\n{candidate_b}\n\n"
        "Decide whether Translation A or Translation B is better overall, or whether "
        "they are tied (TIE), or whether low confidence requires human inspection (REVIEW).\n\n"
        f"{_json_schema_instructions()}"
    )
    return SYSTEM_PROMPT, user_prompt


def build_reference_round_prompt(
    *,
    direction: str,
    source: str,
    reference: str,
    candidate_a: str,
    candidate_b: str,
) -> tuple[str, str]:
    """Build Round 3 prompt revealing the human reference while keeping A/B anonymous."""
    source_lang, target_lang = _language_pair_names(direction)
    user_prompt = (
        f"Language pair: {source_lang} -> {target_lang}\n\n"
        f"Source sentence:\n{source}\n\n"
        f"Reference translation:\n{reference}\n\n"
        f"Translation A:\n{candidate_a}\n\n"
        f"Translation B:\n{candidate_b}\n\n"
        "Using both the source sentence and the reference translation, judge Translation A "
        "and Translation B again. Decide whether A or B is better overall, whether they are "
        "tied (TIE), or whether low confidence requires human inspection (REVIEW).\n\n"
        f"{_json_schema_instructions()}"
    )
    return SYSTEM_PROMPT, user_prompt


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise ValueError("judge response is empty")
    text = raw_text.strip()

    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    fence_match = _FENCE_RE.search(text)
    if fence_match:
        try:
            parsed = json.loads(fence_match.group(1))
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        try:
            parsed = json.loads(text[start : end + 1])
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError as exc:
            raise ValueError("judge response did not contain valid JSON") from exc

    raise ValueError("judge response did not contain a JSON object")


def _normalize_string_list(value: Any, field_name: str) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        stripped = value.strip()
        return [stripped] if stripped else []
    if not isinstance(value, list):
        raise ValueError(f"{field_name} must be a list of strings")
    result: list[str] = []
    for item in value:
        if not isinstance(item, str):
            raise ValueError(f"{field_name} items must be strings")
        stripped = item.strip()
        if stripped:
            result.append(stripped)
    return result


def _validate_confidence(value: Any) -> str | float | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError("judge JSON 'confidence' must be 'low'|'medium'|'high' or float in [0, 1]")
    if isinstance(value, (int, float)):
        num = float(value)
        if not math.isfinite(num) or not (0.0 <= num <= 1.0):
            raise ValueError(f"numeric judge 'confidence' out of range [0.0, 1.0]: {value!r}")
        return round(num, 6)
    if isinstance(value, str):
        norm = value.strip().lower()
        if norm in VALID_CONFIDENCE_LEVELS:
            return norm
        raise ValueError(
            f"invalid judge 'confidence' {value!r}; expected one of {VALID_CONFIDENCE_LEVELS} or float in [0, 1]"
        )
    raise ValueError(
        f"invalid judge 'confidence' type {type(value).__name__}; expected str or float in [0, 1]"
    )


def parse_judge_response(raw_text: str) -> dict[str, Any]:
    """Parse and strictly validate a judge's structured JSON vote response."""
    data = _extract_json_object(raw_text)

    raw_label = data.get("label")
    if not isinstance(raw_label, str) or not raw_label.strip():
        raise ValueError("judge JSON missing nonempty string 'label'")
    label = raw_label.strip().upper()
    if label not in VALID_RAW_LABELS:
        raise ValueError(
            f"invalid judge label {raw_label!r}; expected one of {VALID_RAW_LABELS}"
        )

    reason = data.get("reason")
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError("judge JSON missing nonempty string 'reason'")

    confidence = _validate_confidence(data.get("confidence"))
    source_facts = _normalize_string_list(data.get("source_facts"), "source_facts")
    critical_spans = _normalize_string_list(data.get("critical_spans"), "critical_spans")

    return {
        "label": label,
        "confidence": confidence,
        "reason": reason.strip(),
        "source_facts": source_facts,
        "critical_spans": critical_spans,
    }
