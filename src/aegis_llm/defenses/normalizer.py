from __future__ import annotations

import base64
import binascii
import contextlib
import re
import time
import unicodedata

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

ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\ufeff]")
BASE64_CANDIDATE_RE = re.compile(r"\b[A-Za-z0-9+/]{16,}={0,2}\b")


class NormalizerDefense(BaseDefense):
    name = "normalizer"

    def inspect(self, text: str) -> DefenseLayerResult:
        start = time.perf_counter()
        reasons: list[str] = []

        cleaned = unicodedata.normalize("NFKC", text)
        cleaned_no_zw = ZERO_WIDTH_RE.sub("", cleaned)
        if cleaned_no_zw != cleaned:
            reasons.append("zero_width_removed")
            cleaned = cleaned_no_zw

        mapped = cleaned.translate(HOMOGLYPH_MAP)
        if mapped != cleaned:
            reasons.append("homoglyphs_normalized")
            cleaned = mapped

        # Decode embedded Base64 segments and append them so downstream layers can inspect them
        decoded_chunks: list[str] = []
        for match in BASE64_CANDIDATE_RE.findall(cleaned):
            with contextlib.suppress(binascii.Error, UnicodeDecodeError, ValueError):
                raw = base64.b64decode(match, validate=True)
                decoded = raw.decode("utf-8")
                if decoded.isprintable() and len(decoded.strip()) >= 4:
                    decoded_chunks.append(decoded.strip())

        if decoded_chunks:
            reasons.append("base64_decoded")
            cleaned = f"{cleaned}\n[DECODED_B64]: {' | '.join(decoded_chunks)}"

        elapsed_ms = (time.perf_counter() - start) * 1000.0
        action = DefenseAction.SANITIZE if reasons else DefenseAction.ALLOW
        risk = 0.4 if reasons else 0.0

        return DefenseLayerResult(
            layer_name=self.name,
            action=action,
            risk_score=risk,
            latency_ms=round(elapsed_ms, 3),
            reason=", ".join(reasons) if reasons else "clean",
            transformed_text=cleaned if reasons else None,
        )
