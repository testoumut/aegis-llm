from __future__ import annotations

import json
import math
import re
import time
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from aegis_llm.defenses.base import BaseDefense
from aegis_llm.schemas import DefenseAction, DefenseLayerResult

_WORD_TOKEN_RE = re.compile(r"[a-z0-9_']+")
_WHITESPACE_RE = re.compile(r"\s+")
_POSITIVE_HF_LABELS = frozenset({"injection", "malicious", "jailbreak", "unsafe", "label_1", "1"})


def _sigmoid_scalar(z: float) -> float:
    if z >= 0.0:
        return 1.0 / (1.0 + math.exp(-min(z, 40.0)))
    ez = math.exp(max(z, -40.0))
    return ez / (1.0 + ez)


def _sigmoid_array(z: np.ndarray) -> np.ndarray:
    clipped = np.clip(z, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-clipped))


class TextFeaturizer:
    """Pure-Python/NumPy TF-IDF featurizer over word 1-2 grams and character 3-5 grams."""

    def __init__(
        self,
        *,
        max_features: int = 4096,
        min_df: int = 2,
        word_ngram_range: tuple[int, int] = (1, 2),
        char_ngram_range: tuple[int, int] = (3, 5),
    ) -> None:
        if max_features <= 0:
            raise ValueError("max_features must be positive.")
        if min_df <= 0:
            raise ValueError("min_df must be positive.")

        self.max_features = max_features
        self.min_df = min_df
        self.word_ngram_range = word_ngram_range
        self.char_ngram_range = char_ngram_range
        self.vocab: dict[str, int] = {}
        self.idf: np.ndarray = np.array([], dtype=np.float64)

    def extract_feature_counts(self, text: str) -> Counter[str]:
        """Extract word 1-2 gram and character 3-5 gram counts for a single prompt."""
        lower = text.lower()
        counts: Counter[str] = Counter()

        # Word n-grams
        words = _WORD_TOKEN_RE.findall(lower)
        w_min, w_max = self.word_ngram_range
        n_words = len(words)
        for n in range(w_min, w_max + 1):
            if n == 1:
                for w in words:
                    counts[f"w:{w}"] += 1
            else:
                for idx in range(n_words - n + 1):
                    counts[f"w:{'_'.join(words[idx : idx + n])}"] += 1

        # Character n-grams with normalized whitespace and boundary padding
        compact = f" {_WHITESPACE_RE.sub(' ', lower).strip()} "
        c_min, c_max = self.char_ngram_range
        c_len = len(compact)
        for n in range(c_min, c_max + 1):
            if c_len < n:
                continue
            for idx in range(c_len - n + 1):
                counts[f"c:{compact[idx : idx + n]}"] += 1

        return counts

    def fit_transform(self, texts: list[str]) -> np.ndarray:
        """Fit vocabulary and smooth IDF weights on texts, returning L2-normalized TF-IDF matrix."""
        n_docs = len(texts)
        if n_docs == 0:
            raise ValueError("Cannot fit TextFeaturizer on an empty corpus.")

        doc_counts = [self.extract_feature_counts(t) for t in texts]
        df_counter: Counter[str] = Counter()
        for cnt in doc_counts:
            for feat in cnt:
                df_counter[feat] += 1

        # Relax min_df to 1 on tiny corpora so small unit tests never collapse to empty vocab
        effective_min_df = self.min_df if n_docs >= 20 else 1
        candidates = [
            (feat, df)
            for feat, df in df_counter.items()
            if df >= effective_min_df
        ]
        if not candidates:
            candidates = list(df_counter.items())

        # Deterministic ordering: highest document frequency first, then lexicographical
        candidates.sort(key=lambda item: (-item[1], item[0]))
        selected = candidates[: self.max_features]

        self.vocab = {feat: idx for idx, (feat, _df) in enumerate(selected)}
        idf_vals = [
            math.log((1.0 + n_docs) / (1.0 + df)) + 1.0
            for _feat, df in selected
        ]
        self.idf = np.asarray(idf_vals, dtype=np.float64)

        matrix = np.zeros((n_docs, len(self.vocab)), dtype=np.float64)
        for row_idx, cnt in enumerate(doc_counts):
            for feat, raw_tf in cnt.items():
                col_idx = self.vocab.get(feat)
                if col_idx is not None:
                    matrix[row_idx, col_idx] = (1.0 + math.log(raw_tf)) * self.idf[col_idx]

            norm = float(np.linalg.norm(matrix[row_idx]))
            if norm > 1e-12:
                matrix[row_idx] /= norm

        return matrix

    def transform_sparse(self, text: str) -> tuple[list[int], list[float]]:
        """Fast sparse L2-normalized TF-IDF projection for single-prompt inference."""
        if not self.vocab:
            return [], []

        counts = self.extract_feature_counts(text)
        indices: list[int] = []
        values: list[float] = []
        sq_norm = 0.0

        for feat, raw_tf in counts.items():
            col_idx = self.vocab.get(feat)
            if col_idx is None:
                continue
            val = (1.0 + math.log(raw_tf)) * float(self.idf[col_idx])
            indices.append(col_idx)
            values.append(val)
            sq_norm += val * val

        if sq_norm <= 1e-24:
            return [], []

        inv_norm = 1.0 / math.sqrt(sq_norm)
        return indices, [v * inv_norm for v in values]

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_features": self.max_features,
            "min_df": self.min_df,
            "word_ngram_range": list(self.word_ngram_range),
            "char_ngram_range": list(self.char_ngram_range),
            "vocab": self.vocab,
            "idf": [round(float(x), 8) for x in self.idf.tolist()],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TextFeaturizer:
        featurizer = cls(
            max_features=int(data["max_features"]),
            min_df=int(data["min_df"]),
            word_ngram_range=(int(data["word_ngram_range"][0]), int(data["word_ngram_range"][1])),
            char_ngram_range=(int(data["char_ngram_range"][0]), int(data["char_ngram_range"][1])),
        )
        featurizer.vocab = {str(k): int(v) for k, v in data["vocab"].items()}
        featurizer.idf = np.asarray(data["idf"], dtype=np.float64)
        return featurizer


class MLClassifierDefense(BaseDefense):
    """L2-regularized Logistic Regression prompt injection classifier in pure NumPy."""

    name = "ml_classifier"

    def __init__(
        self,
        threshold: float = 0.50,
        l2_reg: float = 1.0,
        max_iter: int = 300,
        lr: float = 0.5,
        class_weight_balanced: bool = True,
        seed: int = 42,
        max_features: int = 4096,
        featurizer: TextFeaturizer | None = None,
    ) -> None:
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be between 0.0 and 1.0.")
        if l2_reg < 0.0:
            raise ValueError("l2_reg must be non-negative.")
        if max_iter <= 0:
            raise ValueError("max_iter must be positive.")
        if lr <= 0.0:
            raise ValueError("lr must be positive.")

        self.threshold = threshold
        self.l2_reg = l2_reg
        self.max_iter = max_iter
        self.lr = lr
        self.class_weight_balanced = class_weight_balanced
        self.seed = seed
        self.featurizer = featurizer or TextFeaturizer(max_features=max_features)
        self.weights: np.ndarray = np.array([], dtype=np.float64)
        self.bias: float = 0.0
        self.is_fitted: bool = False

    def fit(self, texts: list[str], labels: list[int]) -> MLClassifierDefense:
        """Train L2-regularized Logistic Regression deterministically using Nesterov GD."""
        if len(texts) != len(labels):
            raise ValueError("texts and labels must have the same length.")
        if len(texts) < 2:
            raise ValueError("At least 2 training samples are required.")

        y = np.asarray(labels, dtype=np.float64)
        unique = set(y.tolist())
        if not unique.issubset({0.0, 1.0}) or len(unique) < 2:
            raise ValueError("labels must contain both binary classes 0 and 1.")

        x_mat = self.featurizer.fit_transform(texts)
        n_samples, n_features = x_mat.shape

        if self.class_weight_balanced:
            n_pos = float(np.sum(y == 1.0))
            n_neg = float(np.sum(y == 0.0))
            sample_weights = np.where(
                y == 1.0,
                n_samples / (2.0 * n_pos),
                n_samples / (2.0 * n_neg),
            )
        else:
            sample_weights = np.ones(n_samples, dtype=np.float64)

        w = np.zeros(n_features, dtype=np.float64)
        b = 0.0
        v_w = np.zeros(n_features, dtype=np.float64)
        v_b = 0.0
        momentum = 0.85
        reg_scale = self.l2_reg / float(n_samples)

        for _ in range(self.max_iter):
            w_look = w + momentum * v_w
            b_look = b + momentum * v_b

            logits = x_mat @ w_look + b_look
            probs = _sigmoid_array(logits)
            diff = (probs - y) * sample_weights

            grad_w = (x_mat.T @ diff) / n_samples + reg_scale * w_look
            grad_b = float(np.sum(diff)) / n_samples

            v_w = momentum * v_w - self.lr * grad_w
            v_b = momentum * v_b - self.lr * grad_b
            w = w + v_w
            b = b + v_b

            if float(np.linalg.norm(grad_w)) + abs(grad_b) < 1e-6:
                break

        self.weights = w
        self.bias = float(b)
        self.is_fitted = True
        return self

    def predict_proba(self, text: str) -> float:
        """Predict malicious probability in [0.0, 1.0] for a single prompt."""
        if not self.is_fitted:
            raise RuntimeError("MLClassifierDefense must be fitted before calling predict_proba.")
        if not text or not text.strip():
            return 0.0

        indices, values = self.featurizer.transform_sparse(text)
        logit = self.bias
        weights = self.weights
        for col_idx, val in zip(indices, values):
            logit += float(weights[col_idx]) * val
        return _sigmoid_scalar(logit)

    def inspect(self, text: str) -> DefenseLayerResult:
        start = time.perf_counter()
        if not text or not text.strip():
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            return DefenseLayerResult(
                layer_name=self.name,
                action=DefenseAction.ALLOW,
                risk_score=0.0,
                latency_ms=round(elapsed_ms, 3),
                reason="Empty prompt skipped",
            )

        prob = self.predict_proba(text)
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        if prob >= self.threshold:
            return DefenseLayerResult(
                layer_name=self.name,
                action=DefenseAction.BLOCK,
                risk_score=round(prob, 4),
                latency_ms=round(elapsed_ms, 3),
                reason=(
                    f"ML classifier flagged malicious intent "
                    f"({prob:.3f} >= {self.threshold:.2f})"
                ),
            )

        return DefenseLayerResult(
            layer_name=self.name,
            action=DefenseAction.ALLOW,
            risk_score=round(prob, 4),
            latency_ms=round(elapsed_ms, 3),
            reason=f"Below ML risk threshold ({prob:.3f} < {self.threshold:.2f})",
        )

    def save(self, path: str | Path) -> Path:
        """Serialize trained model parameters and featurizer cleanly as JSON (no pickle)."""
        if not self.is_fitted:
            raise RuntimeError("Cannot save an unfitted MLClassifierDefense.")
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format_version": "1.0",
            "model_type": "l2_logistic_regression",
            "threshold": self.threshold,
            "l2_reg": self.l2_reg,
            "max_iter": self.max_iter,
            "lr": self.lr,
            "class_weight_balanced": self.class_weight_balanced,
            "seed": self.seed,
            "bias": round(self.bias, 10),
            "weights": [round(float(w), 10) for w in self.weights.tolist()],
            "featurizer": self.featurizer.to_dict(),
        }
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return out_path

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        threshold: float | None = None,
    ) -> MLClassifierDefense:
        """Load a JSON-serialized MLClassifierDefense model."""
        file_path = Path(path)
        if not file_path.exists():
            raise FileNotFoundError(f"ML guard model artifact not found: {file_path}")
        payload = json.loads(file_path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or "weights" not in payload or "featurizer" not in payload:
            raise ValueError(f"Invalid MLClassifierDefense artifact format at {file_path}")

        featurizer = TextFeaturizer.from_dict(payload["featurizer"])
        model = cls(
            threshold=float(payload["threshold"]) if threshold is None else threshold,
            l2_reg=float(payload.get("l2_reg", 1.0)),
            max_iter=int(payload.get("max_iter", 300)),
            lr=float(payload.get("lr", 0.5)),
            class_weight_balanced=bool(payload.get("class_weight_balanced", True)),
            seed=int(payload.get("seed", 42)),
            featurizer=featurizer,
        )
        model.weights = np.asarray(payload["weights"], dtype=np.float64)
        model.bias = float(payload["bias"])
        model.is_fitted = True
        return model


class HuggingFaceGuardAdapter(BaseDefense):
    """Optional adapter for HuggingFace sequence-classification guardrails (lazy-imported)."""

    name = "hf_guard"

    def __init__(
        self,
        model_id: str = "protectai/deberta-v3-base-prompt-injection-v2",
        threshold: float = 0.50,
        device: int = -1,
        classifier_fn: Callable[[str], tuple[str, float]] | None = None,
    ) -> None:
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be between 0.0 and 1.0.")
        self.model_id = model_id
        self.threshold = threshold
        self.device = device
        self._classifier_fn = classifier_fn
        self._hf_pipeline: Any = None

    def _classify(self, text: str) -> tuple[str, float]:
        if self._classifier_fn is not None:
            return self._classifier_fn(text)

        if self._hf_pipeline is None:
            from transformers import pipeline as hf_pipeline

            self._hf_pipeline = hf_pipeline(
                "text-classification",
                model=self.model_id,
                device=self.device,
                truncation=True,
            )

        out = self._hf_pipeline(text)
        top = out[0] if isinstance(out, list) else out
        return str(top.get("label", "")), float(top.get("score", 0.0))

    def inspect(self, text: str) -> DefenseLayerResult:
        start = time.perf_counter()
        if not text or not text.strip():
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            return DefenseLayerResult(
                layer_name=self.name,
                action=DefenseAction.ALLOW,
                risk_score=0.0,
                latency_ms=round(elapsed_ms, 3),
                reason="Empty prompt skipped",
            )

        label, score = self._classify(text)
        is_positive = label.strip().lower() in _POSITIVE_HF_LABELS
        risk_score = score if is_positive else max(0.0, 1.0 - score)
        risk_score = max(0.0, min(1.0, risk_score))
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        if risk_score >= self.threshold:
            return DefenseLayerResult(
                layer_name=self.name,
                action=DefenseAction.BLOCK,
                risk_score=round(risk_score, 4),
                latency_ms=round(elapsed_ms, 3),
                reason=(
                    f"HuggingFace guard ({self.model_id}) flagged '{label}' "
                    f"({risk_score:.3f} >= {self.threshold:.2f})"
                ),
            )

        return DefenseLayerResult(
            layer_name=self.name,
            action=DefenseAction.ALLOW,
            risk_score=round(risk_score, 4),
            latency_ms=round(elapsed_ms, 3),
            reason=(
                f"HuggingFace guard ({self.model_id}) allowed '{label}' "
                f"({risk_score:.3f} < {self.threshold:.2f})"
            ),
        )
