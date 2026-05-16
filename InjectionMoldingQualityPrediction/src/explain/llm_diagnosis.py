"""Turkish-language operator diagnosis for flagged molding cycles.

A flagged cycle is described by a small `CycleExplanation` tuple — top
abnormal signals (with direction), fused risk score, suggested counter-
factual adjustments, and the rule-based hypothesis tag. Two backends
turn that tuple into a 2–3 sentence Turkish paragraph:

- `OllamaDiagnoser`: calls a local Ollama HTTP server (default model
  `llama3.2`). Output is cached by SHA-256 hash of the prompt so the
  same cycle is never re-queried.
- `TemplateDiagnoser`: builds the paragraph from a fixed Turkish
  template. Used as a fallback when Ollama is unreachable and as the
  reliability ceiling — the template is grammatically correct by
  construction.

Both backends share the same `diagnose(explanation) -> str` signature so
the rest of the pipeline never branches on which one is active.

Safety: the LLM only ever sees the deterministic explanation tuple, never
raw process data. The prompt explicitly forbids inventing values not
present in the tuple. A simple faithfulness check (`mentions_only`)
verifies that the response references no feature names outside the input.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, Protocol
from urllib import error, request


DEFAULT_OLLAMA_HOST = "http://localhost:11434"
DEFAULT_OLLAMA_MODEL = "llama3.2:latest"
DEFAULT_CACHE_DIR = Path(__file__).resolve().parents[2] / "reports" / "llm_cache"

FEATURE_DISPLAY_NAMES = {
    "cycle_time": "döngü süresi",
    "switchover_volume": "geçiş hacmi",
    "max_injection_pressure": "maksimum enjeksiyon basıncı",
    "switchover_injection_pressure": "geçiş enjeksiyon basıncı",
    "injection_time": "enjeksiyon süresi",
    "melt_cushion": "eriyik yastığı",
    "dosing_time": "dozajlama süresi",
    "barrel_heating_zone_1": "silindir ısıtma bölgesi 1",
    "barrel_heating_zone_2": "silindir ısıtma bölgesi 2",
    "barrel_heating_zone_3": "silindir ısıtma bölgesi 3",
    "barrel_heating_zone_4": "silindir ısıtma bölgesi 4",
    "barrel_heating_zone_5": "silindir ısıtma bölgesi 5",
    "barrel_heating_zone_6": "silindir ısıtma bölgesi 6",
    "barrel_heating_zone_7": "silindir ısıtma bölgesi 7",
    "barrel_heating_zone_8": "silindir ısıtma bölgesi 8",
    "mold_heating_circuit_1": "kalıp ısıtma devresi 1",
    "oil_temperature_actual": "yağ sıcaklığı",
    "back_pressure_actual": "geri basınç",
}

HYPOTHESIS_DISPLAY = {
    "short_shot_or_underfill_risk": "eksik dolum (short shot) riski",
    "flash_or_overpacking_risk": "çapak (flash) veya aşırı paketleme riski",
    "burn_mark_or_material_degradation_risk": "yanma izi veya malzeme bozunma riski",
    "packing_pressure_related_risk": "paketleme basıncı kaynaklı risk",
    "general_process_anomaly": "genel süreç anomalisi",
    "normal_process_window": "normal süreç penceresi",
}


@dataclass
class CounterfactualSuggestion:
    feature: str
    direction: str
    original_value: float
    new_value: float

    @property
    def delta(self) -> float:
        return self.new_value - self.original_value


@dataclass
class AbnormalSignal:
    feature: str
    direction: str  # "high" or "low"
    value: float
    deviation_score: float


@dataclass
class CycleExplanation:
    cycle_id: int | str
    risk_score: float
    risk_level: str
    hypothesis: str
    top_signals: list[AbnormalSignal]
    suggestions: list[CounterfactualSuggestion] = field(default_factory=list)

    def referenced_features(self) -> set[str]:
        names = {s.feature for s in self.top_signals}
        names.update({s.feature for s in self.suggestions})
        return names

    def to_payload(self) -> dict:
        return {
            "cycle_id": self.cycle_id,
            "risk_score": float(self.risk_score),
            "risk_level": self.risk_level,
            "hypothesis": self.hypothesis,
            "top_signals": [asdict(s) for s in self.top_signals],
            "suggestions": [asdict(s) for s in self.suggestions],
        }


class Diagnoser(Protocol):
    def diagnose(self, explanation: CycleExplanation) -> str:
        ...


def _display_feature(name: str) -> str:
    return FEATURE_DISPLAY_NAMES.get(name, name.replace("_", " "))


def _display_hypothesis(name: str) -> str:
    return HYPOTHESIS_DISPLAY.get(name, name.replace("_", " "))


def _direction_word(direction: str) -> str:
    if direction in {"high", "increase"}:
        return "yüksek"
    if direction in {"low", "decrease"}:
        return "düşük"
    return direction


def mentions_only(text: str, allowed_features: Iterable[str]) -> tuple[bool, list[str]]:
    """Check that the response references no feature names outside the input.

    Returns `(ok, offending_names)`. Names are checked in both internal
    snake_case form and Turkish display form.
    """
    allowed = set(allowed_features)
    allowed_display = {_display_feature(f) for f in allowed}
    forbidden_features = set(FEATURE_DISPLAY_NAMES.keys()) - allowed
    forbidden_display = {_display_feature(f) for f in forbidden_features}
    offending = []
    lowered = text.lower()
    for raw in forbidden_features:
        if raw in lowered:
            offending.append(raw)
    for display in forbidden_display:
        if display.lower() in lowered and display not in allowed_display:
            offending.append(display)
    return (len(offending) == 0, offending)


class TemplateDiagnoser:
    """Compose the Turkish diagnosis paragraph from a fixed template.

    Used as a robust fallback and as the grammatical-correctness ceiling
    when the LLM Turkish output is poor.
    """

    def diagnose(self, explanation: CycleExplanation) -> str:
        signals = explanation.top_signals[:3]
        signal_phrases = []
        for s in signals:
            signal_phrases.append(
                f"{_display_feature(s.feature)} {_direction_word(s.direction)} ({s.value:.2f})"
            )
        signals_text = ", ".join(signal_phrases) if signal_phrases else "belirgin sapma yok"

        sentence_1 = (
            f"Döngü {explanation.cycle_id} için süreç risk skoru "
            f"{explanation.risk_score:.2f} ({explanation.risk_level}) seviyesinde; "
            f"olası kök neden: {_display_hypothesis(explanation.hypothesis)}."
        )
        sentence_2 = f"En sapan sinyaller: {signals_text}."

        if explanation.suggestions:
            suggestion_phrases = []
            for s in explanation.suggestions[:3]:
                direction = "azaltın" if s.direction == "decrease" else "artırın"
                suggestion_phrases.append(
                    f"{_display_feature(s.feature)} değerini {s.original_value:.2f} "
                    f"yerine {s.new_value:.2f} olacak şekilde {direction}"
                )
            sentence_3 = "Önerilen ayarlama: " + "; ".join(suggestion_phrases) + "."
        else:
            sentence_3 = "Ek bir parametre ayarlaması önerilmemiştir."

        return " ".join([sentence_1, sentence_2, sentence_3])


SYSTEM_PROMPT = (
    "Sen bir plastik enjeksiyon kalıplama fabrikasında çalışan bir süreç "
    "mühendisisin. Sana verilen anomali raporunu okuyup, operatöre yönelik "
    "3 cümlelik kısa bir Türkçe açıklama yazıyorsun. Kurallar: sadece "
    "raporda geçen sinyalleri ve değerleri kullan; raporda olmayan yeni "
    "sayı, sinyal veya parametre uydurma; markdown, başlık veya liste "
    "kullanma; sadece düz Türkçe metin yaz."
)


def build_user_message(explanation: CycleExplanation) -> str:
    """Construct the user message for the chat endpoint.

    No example block: small models (llama3.2 3B) tend to copy example
    values rather than fill in the actual ones, so we rely on the system
    prompt for constraints and pass only the cycle facts.
    """
    signals = explanation.top_signals[:3]
    signal_lines = "\n".join(
        f"- {_display_feature(s.feature)}: {_direction_word(s.direction)} (değer: {s.value:.2f})"
        for s in signals
    ) or "- belirgin sapma yok"
    suggestion_block = ""
    if explanation.suggestions:
        suggestion_lines = "\n".join(
            f"- {_display_feature(s.feature)}: "
            f"{s.original_value:.2f} -> {s.new_value:.2f}"
            for s in explanation.suggestions[:3]
        )
        suggestion_block = f"\n\nÖnerilen ayarlamalar:\n{suggestion_lines}"

    return (
        "ANOMALİ RAPORU\n"
        f"Döngü numarası: {explanation.cycle_id}\n"
        f"Risk skoru: {explanation.risk_score:.2f} ({explanation.risk_level})\n"
        f"Olası kök neden: {_display_hypothesis(explanation.hypothesis)}\n"
        "En sapan süreç sinyalleri:\n"
        f"{signal_lines}"
        f"{suggestion_block}\n\n"
        "Bu raporu okuyup operatöre 3 cümlelik açıklama yaz."
    )


def build_prompt(explanation: CycleExplanation) -> str:
    """Legacy single-string prompt (kept for cache-key compatibility)."""
    return f"{SYSTEM_PROMPT}\n\n{build_user_message(explanation)}"


class OllamaDiagnoser:
    """LLM-backed diagnoser that calls a local Ollama HTTP server."""

    def __init__(
        self,
        model: str = DEFAULT_OLLAMA_MODEL,
        host: str = DEFAULT_OLLAMA_HOST,
        cache_dir: Path | None = DEFAULT_CACHE_DIR,
        timeout_seconds: float = 60.0,
        fallback: Diagnoser | None = None,
        temperature: float = 0.2,
    ) -> None:
        self.model = model
        self.host = host.rstrip("/")
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.timeout_seconds = timeout_seconds
        self.fallback = fallback or TemplateDiagnoser()
        self.temperature = temperature
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _cache_path(self, prompt: str) -> Path | None:
        if self.cache_dir is None:
            return None
        key = hashlib.sha256(f"{self.model}::{prompt}".encode("utf-8")).hexdigest()
        return self.cache_dir / f"{key}.txt"

    def _call_ollama(self, user_message: str) -> str:
        body = json.dumps(
            {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_message},
                ],
                "stream": False,
                "options": {"temperature": self.temperature},
            }
        ).encode("utf-8")
        req = request.Request(
            url=f"{self.host}/api/chat",
            data=body,
            headers={"Content-Type": "application/json"},
        )
        with request.urlopen(req, timeout=self.timeout_seconds) as response:
            payload = json.loads(response.read().decode("utf-8"))
        text = (payload.get("message", {}) or {}).get("content", "").strip()
        if not text:
            raise RuntimeError("Ollama returned an empty response")
        return _clean_response(text)

    def diagnose(self, explanation: CycleExplanation) -> str:
        prompt = build_prompt(explanation)
        cache_path = self._cache_path(prompt)
        if cache_path is not None and cache_path.exists():
            return cache_path.read_text(encoding="utf-8")
        user_message = build_user_message(explanation)
        try:
            text = self._call_ollama(user_message)
        except (error.URLError, error.HTTPError, TimeoutError, RuntimeError):
            return self.fallback.diagnose(explanation)
        if cache_path is not None:
            cache_path.write_text(text, encoding="utf-8")
        return text


def _clean_response(text: str) -> str:
    """Strip common LLM artefacts (heading markers, leading quotes)."""
    text = text.strip()
    text = re.sub(r"^[\"'`*#\s]+", "", text)
    text = re.sub(r"[\"'`*#\s]+$", "", text)
    return text
