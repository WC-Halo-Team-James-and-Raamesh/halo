"""Shared RULER scoring for the Halo smoke test.

Scoring rule (documented, deliberately simple, auditable):
  - Normalise both prediction and expected answer: strip leading/trailing
    whitespace, collapse internal whitespace, strip a trailing period.
  - Score 1 if the normalised expected answer equals the normalised
    prediction, OR if it appears as a substring of the normalised prediction.
    RULER needle answers are short values (a number, a word, a short phrase);
    a model that answers correctly but adds a short preamble must not be
    marked wrong by a parser. The raw prediction is always saved, so any
    score can be re-checked by hand.
  - For niah_multiquery the expected answer is a list of values; score is
    the fraction of expected values found (that is the "all" match_type
    in NeMo-Skills prepare.py, applied per value).

BLOCKER / CROSS-CHECK: this is NOT copied from the official scorer.
Before the full baseline is trusted, cross-check these scores against
NeMo-Skills nemo_skills/dataset/ruler/ruler_score.py on the same raw
predictions and record any disagreement in the run manifest. If the two
scorers disagree on >5% of examples, stop and fix the scorer first.
"""

from __future__ import annotations

import re


def normalise(text: str) -> str:
    text = (text or "").strip()
    text = re.sub(r"\s+", " ", text)
    text = text.rstrip(".").strip()
    return text


def score_one(prediction: str, expected) -> float:
    """expected is a str, or a list of str (multiquery). Returns 0..1."""
    pred = normalise(prediction)
    if isinstance(expected, list):
        if not expected:
            return 0.0
        hits = [1.0 if normalise(e) and normalise(e) in pred else 0.0 for e in expected]
        return sum(hits) / len(hits)
    exp = normalise(str(expected))
    if not exp:
        return 0.0
    if exp == pred:
        return 1.0
    return 1.0 if exp in pred else 0.0


def score_examples(examples: list[dict]) -> dict:
    """Each example: {"prediction": str, "expected_answer": str | list}."""
    if not examples:
        return {"n": 0, "mean": None}
    scores = [score_one(e.get("prediction", ""), e.get("expected_answer", "")) for e in examples]
    return {"n": len(examples), "mean": sum(scores) / len(scores)}
