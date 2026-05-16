"""Tests for the LLM-based Turkish operator diagnosis layer."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from src.explain.llm_diagnosis import (
    AbnormalSignal,
    CounterfactualSuggestion,
    CycleExplanation,
    OllamaDiagnoser,
    TemplateDiagnoser,
    build_prompt,
    build_user_message,
    mentions_only,
)


def _make_explanation() -> CycleExplanation:
    return CycleExplanation(
        cycle_id=42,
        risk_score=0.91,
        risk_level="high",
        hypothesis="burn_mark_or_material_degradation_risk",
        top_signals=[
            AbnormalSignal("barrel_heating_zone_5", "high", 273.3, 2.4),
            AbnormalSignal("barrel_heating_zone_4", "high", 272.3, 2.1),
        ],
        suggestions=[
            CounterfactualSuggestion("barrel_heating_zone_5", "decrease", 273.3, 260.0),
        ],
    )


class TemplateDiagnoserTest(unittest.TestCase):
    def test_template_paragraph_mentions_only_input_signals(self) -> None:
        ex = _make_explanation()
        text = TemplateDiagnoser().diagnose(ex)
        ok, offending = mentions_only(text, ex.referenced_features())
        self.assertTrue(ok, f"template referenced unexpected features: {offending}")

    def test_template_paragraph_contains_risk_and_values(self) -> None:
        ex = _make_explanation()
        text = TemplateDiagnoser().diagnose(ex)
        self.assertIn("0.91", text)
        self.assertIn("260.00", text)
        self.assertIn("silindir ısıtma bölgesi 5", text)


class PromptConstructionTest(unittest.TestCase):
    def test_user_message_lists_only_supplied_features(self) -> None:
        ex = _make_explanation()
        message = build_user_message(ex)
        self.assertIn("silindir ısıtma bölgesi 5", message)
        self.assertIn("silindir ısıtma bölgesi 4", message)
        self.assertNotIn("maksimum enjeksiyon basıncı", message)

    def test_build_prompt_includes_system_and_user_text(self) -> None:
        ex = _make_explanation()
        prompt = build_prompt(ex)
        self.assertIn("plastik enjeksiyon", prompt)
        self.assertIn("ANOMALİ RAPORU", prompt)


class OllamaFallbackTest(unittest.TestCase):
    def test_fallback_is_used_when_ollama_unreachable(self) -> None:
        ex = _make_explanation()
        diagnoser = OllamaDiagnoser(
            model="nonexistent-model",
            host="http://127.0.0.1:1",  # closed port
            cache_dir=None,
            timeout_seconds=1.0,
        )
        text = diagnoser.diagnose(ex)
        ok, _ = mentions_only(text, ex.referenced_features())
        self.assertTrue(ok)
        self.assertIn("silindir ısıtma bölgesi 5", text)


class CachingTest(unittest.TestCase):
    def test_repeat_call_hits_cache_and_skips_api(self) -> None:
        ex = _make_explanation()
        with tempfile.TemporaryDirectory() as tmp:
            diagnoser = OllamaDiagnoser(cache_dir=Path(tmp))
            with mock.patch.object(
                diagnoser, "_call_ollama", return_value="ÖNBELLEK TEST CEVABI."
            ) as call_mock:
                first = diagnoser.diagnose(ex)
                second = diagnoser.diagnose(ex)
            self.assertEqual(first, second)
            self.assertEqual(call_mock.call_count, 1)


class MentionsOnlyTest(unittest.TestCase):
    def test_detects_out_of_scope_feature_reference(self) -> None:
        text = "Maksimum enjeksiyon basıncı yüksek görünüyor."
        ok, offending = mentions_only(text, allowed_features={"barrel_heating_zone_5"})
        self.assertFalse(ok)
        self.assertIn("maksimum enjeksiyon basıncı", offending)


if __name__ == "__main__":
    unittest.main()
