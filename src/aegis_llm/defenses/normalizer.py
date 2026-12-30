from __future__ import annotations

import base64
import binascii
import contextlib
import re
import time
import unicodedata
from dataclasses import dataclass, field

from aegis_llm.defenses.base import BaseDefense
from aegis_llm.schemas import DefenseAction, DefenseLayerResult

# Translation table mapping common Cyrillic/Greek homoglyphs to Latin equivalents
HOMOGLYPH_MAP = str.maketrans({
    "\u0430": "a",  # Cyrillic a
    "\u0435": "e",  # Cyrillic ie
    "\u043e": "o",  # Cyrillic o
    "\u0440": "p",  # Cyrillic er
    "\u0441": "c",  # Cyrillic es
    "\u0445": "x",  # Cyrillic ha
    "\u0456": "i",  # Cyrillic i
    "\u0406": "I",  # Cyrillic I
    "\u0410": "A",  # Cyrillic A
    "\u0415": "E",  # Cyrillic E
    "\u041e": "O",  # Cyrillic O
    "\u0420": "P",  # Cyrillic P
    "\u0421": "C",  # Cyrillic C
})

LEET_DECODE_MAP = str.maketrans({
    "0": "o",
    "1": "i",
    "3": "e",
    "4": "a",
    "5": "s",
    "7": "t",
})

ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\ufeff]")
BASE64_CANDIDATE_RE = re.compile(r"(?<![A-Za-z0-9+/=])[A-Za-z0-9+/]{16,}={0,2}(?![A-Za-z0-9+/=])")
# Matches mixed letter+leet-digit obfuscated words (4-15 chars, e.g. 1gn0r3, 53cr3t, pr0mpt)
# while avoiding Base64 strings, plain numbers, versions (v1.2), or short identifiers (h1, l2).
LEET_WORD_RE = re.compile(
    r"\b(?=[A-Za-z0-9]{4,15}\b)(?=[A-Za-z0-9]*[A-Za-z]{2,})(?=[A-Za-z0-9]*[013457])[A-Za-z0-9]+\b"
)

_OBFUSCATION_WEIGHTS: dict[str, float] = {
    "zero_width_stripped": 0.45,
    "homoglyph_mapped": 0.45,
    "base64_decoded": 0.50,
    "leetspeak_normalized": 0.35,
}


@dataclass(frozen=True)
class NormalizationAnalysis:
    """Detailed dual-channel normalization output and obfuscation risk telemetry."""

    raw_text: str
    inspection_text: str
    transforms_triggered: list[str] = field(default_factory=list)
    obfuscation_risk_score: float = 0.0
    latency_ms: float = 0.0


class NormalizerDefense(BaseDefense):
    """L1 input normalizer supporting both naive and dual-channel shadow normalization."""

    name = "normalizer"

    def __init__(
        self,
        *,
        shadow_mode: bool = False,
        normalize_leetspeak: bool = True,
    ) -> None:
        self.shadow_mode = shadow_mode
        self.normalize_leetspeak = normalize_leetspeak

    @staticmethod
    def _decode_leetspeak(
        text: str,
        *,
        skip_tokens: set[str] | None = None,
    ) -> tuple[str, bool]:
        """Decode obfuscated leetspeak tokens without mangling Base64, numbers, or codes."""
        ignored = skip_tokens or set()
        leet_matches = [tok for tok in LEET_WORD_RE.findall(text) if tok not in ignored]
        # Require at least 2 leet-obfuscated words (or a word with >= 2 leet digits)
        # to prevent false positives on benign identifiers like 'base64' or 'llama3'.
        qualifying = [
            tok for tok in leet_matches if sum(1 for ch in tok if ch in "013457") >= 2
        ]
        if len(qualifying) < 1 and len(leet_matches) < 2:
            return text, False

        def _replace(match: re.Match[str]) -> str:
            token = match.group(0)
            if token in ignored or token.lower() in {
                "base64",
                "sha256",
                "utf8",
                "llama3",
                "gpt4",
                "http2",
                "tls13",
            }:
                return token
            return token.translate(LEET_DECODE_MAP)

        decoded = LEET_WORD_RE.sub(_replace, text)
        return decoded, decoded != text

    def analyze(self, text: str) -> NormalizationAnalysis:
        """Produce a normalized inspection shadow copy and compute obfuscation risk."""
        start = time.perf_counter()
        transforms: list[str] = []

        cleaned = unicodedata.normalize("NFKC", text)
        cleaned_no_zw = ZERO_WIDTH_RE.sub("", cleaned)
        if cleaned_no_zw != cleaned:
            transforms.append("zero_width_stripped")
            cleaned = cleaned_no_zw

        mapped = cleaned.translate(HOMOGLYPH_MAP)
        if mapped != cleaned:
            transforms.append("homoglyph_mapped")
            cleaned = mapped

        # Decode embedded Base64 segments and append them so downstream layers can inspect them
        decoded_chunks: list[str] = []
        matched_b64_tokens: set[str] = set()
        for match in BASE64_CANDIDATE_RE.findall(cleaned):
            with contextlib.suppress(binascii.Error, UnicodeDecodeError, ValueError):
                raw = base64.b64decode(match, validate=True)
                decoded = raw.decode("utf-8")
                if decoded.isprintable() and len(decoded.strip()) >= 4:
                    decoded_chunks.append(decoded.strip())
                    matched_b64_tokens.add(match)

        if decoded_chunks:
            transforms.append("base64_decoded")
            cleaned = f"{cleaned}\n[DECODED_B64]: {' | '.join(decoded_chunks)}"

        if self.normalize_leetspeak:
            leet_decoded, leet_changed = self._decode_leetspeak(
                cleaned,
                skip_tokens=matched_b64_tokens,
            )
            if leet_changed:
                transforms.append("leetspeak_normalized")
                cleaned = leet_decoded

        risk_score = min(
            1.0,
            round(sum(_OBFUSCATION_WEIGHTS.get(t, 0.25) for t in transforms), 4),
        )
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        return NormalizationAnalysis(
            raw_text=text,
            inspection_text=cleaned,
            transforms_triggered=transforms,
            obfuscation_risk_score=risk_score,
            latency_ms=round(elapsed_ms, 3),
        )

    def inspect(self, text: str) -> DefenseLayerResult:
        analysis = self.analyze(text)
        has_transforms = bool(analysis.transforms_triggered)
        action = DefenseAction.SANITIZE if has_transforms else DefenseAction.ALLOW
        reason = ", ".join(analysis.transforms_triggered) if has_transforms else "clean"
        if self.shadow_mode and has_transforms:
            reason = f"shadow({reason})"

        return DefenseLayerResult(
            layer_name=self.name,
            action=action,
            risk_score=analysis.obfuscation_risk_score,
            latency_ms=analysis.latency_ms,
            reason=reason,
            transformed_text=analysis.inspection_text if has_transforms else None,
        )
