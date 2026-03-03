"""
include/transformers.py
-----------------------
Pure transformation functions used by the clean_and_transform DAG task.
Keeping business logic here (not in the DAG) makes these independently
testable and reusable across pipelines — a data engineering best practice.
"""

import re
import hashlib
from typing import Dict, Any

# ── Speaker anonymization cache ──────────────────────────────────────────────
# Maps raw speaker labels → anonymized IDs within a pipeline run.
# Using a deterministic hash means the same speaker always gets the same
# anonymized ID across pipeline runs (useful for longitudinal analysis)
# without ever storing the original label.
_speaker_cache: Dict[str, str] = {}
_speaker_counter = 0


def anonymize_speakers(raw_speaker_id: str) -> str:
    """
    Replace raw speaker identifiers with anonymized tokens.
    SPEAKER_01, SPEAKER_02, etc. — deterministic within a session.

    Transcripts contain real user voices and must be handled with PII-awareness.

    Args:
        raw_speaker_id: Original speaker label (e.g. "EN2001a.A", "John Smith")

    Returns:
        Anonymized speaker token e.g. "SPEAKER_01"
    """
    global _speaker_counter

    if not raw_speaker_id or raw_speaker_id == "UNKNOWN":
        return "SPEAKER_UNKNOWN"

    if raw_speaker_id not in _speaker_cache:
        _speaker_counter += 1
        _speaker_cache[raw_speaker_id] = f"SPEAKER_{_speaker_counter:02d}"

    return _speaker_cache[raw_speaker_id]


def normalize_text(text: str) -> str:
    """
    Clean raw transcript text:
      - Strip leading/trailing whitespace
      - Collapse multiple spaces into one
      - Remove non-printable / control characters
      - Normalize unicode apostrophes and quotes to ASCII equivalents
      - Lowercase for consistent downstream NLP processing

    Args:
        text: Raw transcript text string

    Returns:
        Cleaned, normalized text string
    """
    if not text:
        return ""

    # Normalize unicode quotes/apostrophes
    text = text.replace("\u2018", "'").replace("\u2019", "'")
    text = text.replace("\u201c", '"').replace("\u201d", '"')

    # Remove control characters (keep printable + whitespace)
    text = re.sub(r"[^\x20-\x7E\n]", " ", text)

    # Collapse whitespace
    text = re.sub(r"\s+", " ", text).strip()

    # Lowercase
    text = text.lower()

    return text


def extract_turn_features(record: Dict[str, Any]) -> Dict[str, Any]:
    """
    Derive additional features from a transcript turn record.
    These become columns in the analytics table.

    Features extracted:
        words_per_second  : speaking pace proxy
        is_long_turn      : boolean flag for turns > 30 seconds
        turn_length_bucket: categorical bucketing of turn length

    Args:
        record: A cleaned transcript turn dict

    Returns:
        Dict of new feature key-value pairs to merge into the record
    """
    duration = record.get("duration_seconds", 0)
    words    = record.get("word_count", 0)

    words_per_second = round(words / duration, 3) if duration > 0 else 0.0

    if duration < 5:
        bucket = "short"
    elif duration < 30:
        bucket = "medium"
    else:
        bucket = "long"

    return {
        "words_per_second":   words_per_second,
        "is_long_turn":       duration > 30,
        "turn_length_bucket": bucket,
    }


def flag_low_quality(record: Dict[str, Any]) -> bool:
    """
    Flag transcript turns that are likely to degrade AI model quality
    if included in training or evaluation datasets.

    Flagging criteria:
      - Text is empty or too short (< 3 words) — likely a disfluency or noise
      - Duration is 0 or negative — malformed timestamp
      - Words-per-second > 10 — likely a transcription error (too fast for speech)
      - Words-per-second == 0 and word_count > 0 — duration missing

    Args:
        record: A transformed transcript turn dict

    Returns:
        True if the record should be excluded from downstream analytics/AI datasets
    """
    text     = record.get("text", "")
    duration = record.get("duration_seconds", 0)
    words    = record.get("word_count", 0)
    wps      = record.get("words_per_second", 0)

    if words < 3:
        return True

    if duration <= 0:
        return True

    if wps > 10:
        return True

    if wps == 0 and words > 0:
        return True

    return False
