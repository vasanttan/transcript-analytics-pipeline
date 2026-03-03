"""
tests/test_transformers.py
--------------------------
Unit tests for the transformer functions in include/transformers.py.
Run with: pytest tests/

Good data engineering practice: test your transformation logic independently
of the pipeline so you can catch bugs before they corrupt the warehouse.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
from include.transformers import (
    normalize_text,
    anonymize_speakers,
    extract_turn_features,
    flag_low_quality,
)


# ── normalize_text ───────────────────────────────────────────────────────────

class TestNormalizeText:
    def test_strips_whitespace(self):
        assert normalize_text("  hello world  ") == "hello world"

    def test_collapses_spaces(self):
        assert normalize_text("too   many    spaces") == "too many spaces"

    def test_lowercases(self):
        assert normalize_text("Hello World") == "hello world"

    def test_normalizes_unicode_quotes(self):
        assert normalize_text("\u201chello\u201d") == '"hello"'

    def test_empty_string(self):
        assert normalize_text("") == ""

    def test_none_returns_empty(self):
        assert normalize_text(None) == ""

    def test_removes_control_chars(self):
        assert normalize_text("hello\x00world") == "hello world"


# ── anonymize_speakers ───────────────────────────────────────────────────────

class TestAnonymizeSpeakers:
    def test_returns_speaker_token(self):
        result = anonymize_speakers("EN2001a.RealName")
        assert result.startswith("SPEAKER_")

    def test_deterministic_same_input(self):
        s1 = anonymize_speakers("SpeakerAlpha")
        s2 = anonymize_speakers("SpeakerAlpha")
        assert s1 == s2

    def test_different_speakers_get_different_tokens(self):
        s1 = anonymize_speakers("UniquePersonA_XYZ")
        s2 = anonymize_speakers("UniquePersonB_XYZ")
        assert s1 != s2

    def test_unknown_speaker(self):
        assert anonymize_speakers("UNKNOWN") == "SPEAKER_UNKNOWN"

    def test_empty_speaker(self):
        assert anonymize_speakers("") == "SPEAKER_UNKNOWN"


# ── extract_turn_features ────────────────────────────────────────────────────

class TestExtractTurnFeatures:
    def _record(self, duration, word_count):
        return {"duration_seconds": duration, "word_count": word_count}

    def test_words_per_second(self):
        feats = extract_turn_features(self._record(10, 20))
        assert feats["words_per_second"] == 2.0

    def test_zero_duration_no_div_error(self):
        feats = extract_turn_features(self._record(0, 10))
        assert feats["words_per_second"] == 0.0

    def test_short_bucket(self):
        feats = extract_turn_features(self._record(3, 5))
        assert feats["turn_length_bucket"] == "short"

    def test_medium_bucket(self):
        feats = extract_turn_features(self._record(15, 30))
        assert feats["turn_length_bucket"] == "medium"

    def test_long_bucket(self):
        feats = extract_turn_features(self._record(60, 100))
        assert feats["turn_length_bucket"] == "long"

    def test_is_long_turn_true(self):
        feats = extract_turn_features(self._record(45, 90))
        assert feats["is_long_turn"] is True

    def test_is_long_turn_false(self):
        feats = extract_turn_features(self._record(10, 20))
        assert feats["is_long_turn"] is False


# ── flag_low_quality ─────────────────────────────────────────────────────────

class TestFlagLowQuality:
    def _record(self, text="hello there everyone", duration=5.0, word_count=3, wps=0.6):
        return {
            "text": text,
            "duration_seconds": duration,
            "word_count": word_count,
            "words_per_second": wps,
        }

    def test_good_record_not_flagged(self):
        assert flag_low_quality(self._record()) is False

    def test_empty_text_flagged(self):
        assert flag_low_quality(self._record(text="", word_count=0, wps=0)) is True

    def test_too_short_flagged(self):
        assert flag_low_quality(self._record(text="ok", word_count=1, wps=0.2)) is True

    def test_zero_duration_flagged(self):
        assert flag_low_quality(self._record(duration=0)) is True

    def test_negative_duration_flagged(self):
        assert flag_low_quality(self._record(duration=-1)) is True

    def test_too_fast_speech_flagged(self):
        # 11 words/second is not humanly possible — likely a timestamp error
        assert flag_low_quality(self._record(wps=11.0)) is True

    def test_missing_duration_with_words_flagged(self):
        assert flag_low_quality(self._record(duration=5, word_count=10, wps=0)) is True
