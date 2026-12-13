"""Load the exported model and predict with the standard library only."""

from __future__ import annotations

import gzip
import json
import math
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path

from .text import tokens

LABEL_NAMES = {
    "world": "World",
    "sports": "Sports",
    "business": "Business",
    "scitech": "Science/Tech",
    "unknown": "Unknown",
}


@dataclass
class Prediction:
    text: str
    label: str
    probs: dict[str, float]
    known_terms: int
    contributions: list[tuple[str, float]] = field(default_factory=list)

    @property
    def confidence(self) -> float:
        return self.probs.get(self.label, 0.0)

    @property
    def name(self) -> str:
        return LABEL_NAMES.get(self.label, self.label)

    def to_dict(self) -> dict:
        d = {
            "text": self.text,
            "label": self.label,
            "confidence": round(self.confidence, 4),
            "probs": {k: round(v, 4) for k, v in self.probs.items()},
            "known_terms": self.known_terms,
        }
        if self.contributions:
            d["top_terms"] = [{"term": t, "weight": round(w, 4)} for t, w in self.contributions]
        return d


class Model:
    def __init__(self, data: dict):
        if data.get("format") != 1:
            raise ValueError(f"unsupported model format {data.get('format')!r}")
        self.labels: list[str] = data["labels"]
        self.intercept: list[float] = data["intercept"]
        self.sublinear = bool(data.get("sublinear_tf", True))
        self.ngram = int(data.get("ngram", 2))
        # term -> [idf, w_label0, w_label1, ...]
        self.features: dict[str, list[float]] = data["features"]

    @classmethod
    def load(cls, path: str | Path | None = None) -> "Model":
        if path is None:
            ref = resources.files("headline_classifier").joinpath("models/headlines.json.gz")
            raw = ref.read_bytes()
        else:
            raw = Path(path).read_bytes()
        if raw[:2] == b"\x1f\x8b":
            raw = gzip.decompress(raw)
        return cls(json.loads(raw.decode("utf-8")))

    def _terms(self, text: str) -> list[str]:
        toks = tokens(text)
        out = list(toks)
        if self.ngram >= 2:
            out += [f"{a} {b}" for a, b in zip(toks, toks[1:])]
        return out

    def vector(self, text: str) -> dict[str, float]:
        """TF-IDF vector with l2 norm, same as the training vectorizer."""
        counts: dict[str, int] = {}
        for t in self._terms(text):
            if t in self.features:
                counts[t] = counts.get(t, 0) + 1
        vec = {}
        for t, c in counts.items():
            tf = 1.0 + math.log(c) if self.sublinear else float(c)
            vec[t] = tf * self.features[t][0]
        norm = math.sqrt(sum(v * v for v in vec.values()))
        if norm:
            vec = {t: v / norm for t, v in vec.items()}
        return vec

    def predict(self, text: str, explain: int = 0) -> Prediction:
        vec = self.vector(text)
        scores = list(self.intercept)
        for t, v in vec.items():
            w = self.features[t]
            for i in range(len(scores)):
                scores[i] += v * w[i + 1]
        top = max(scores)
        exps = [math.exp(s - top) for s in scores]
        total = sum(exps)
        probs = {lbl: e / total for lbl, e in zip(self.labels, exps)}
        best = max(range(len(scores)), key=scores.__getitem__)
        label = self.labels[best] if vec else "unknown"
        contributions: list[tuple[str, float]] = []
        if explain and vec:
            # how much each term pushed the winning class up
            contributions = sorted(
                ((t, v * self.features[t][best + 1]) for t, v in vec.items()),
                key=lambda p: p[1], reverse=True,
            )[:explain]
        return Prediction(text, label, probs, len(vec), contributions)
