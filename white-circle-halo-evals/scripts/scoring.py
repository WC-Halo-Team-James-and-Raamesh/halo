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


def _single_expected(expected):
    """The one expected value, or None when there is not exactly one
    (a multiquery list has several; an empty one has none)."""
    if isinstance(expected, list):
        return expected[0] if len(expected) == 1 else None
    return expected


def is_ambiguous(prediction: str, early_color, expected) -> bool:
    """True when the prediction contains BOTH the early color and the
    expected color (normalised substring, case-sensitive like
    score_one). Only meaningful when the two colors differ: for
    preservation examples early == expected, so a correct answer is
    not ambiguous -- containing the one color once is not hedging.
    Catches answers like "blue, now green", which the substring
    scorer awards 1 even though the model stated both values."""
    early = normalise(str(early_color)) if early_color else ""
    single = _single_expected(expected)
    exp = normalise(str(single)) if single else ""
    if not early or not exp or early == exp:
        return False
    pred = normalise(prediction)
    return early in pred and exp in pred


def score_one_strict(prediction: str, early_color, expected) -> float:
    """Strict overwrite score (v2). Same substring rule as score_one,
    plus the early (old) color must be ABSENT from the prediction.
    Only meaningful when the two colors differ (overwrite subtype):
    "blue, now green" scores 1 under score_one but 0 here, because
    the model hedged instead of committing to the new value. When
    early == expected (preservation) or there is no early color, this
    is exactly score_one. Returns 0..1."""
    early = normalise(str(early_color)) if early_color else ""
    single = _single_expected(expected)
    exp = normalise(str(single)) if single else ""
    if not exp:
        return 0.0
    pred = normalise(prediction)
    if exp not in pred:
        return 0.0
    if early and early != exp and early in pred:
        return 0.0
    return 1.0


def subtype_report(records: list[dict]) -> dict:
    """Subtype-level metrics for tasks with subtype metadata (the
    overwrite task: records carry "subtype", "score", "early_color",
    "expected_answer", "actual_answer"). Returns the overwrite mean
    (lenient substring rule, comparable with v1 runs), the strict
    overwrite mean (v2: new color present AND old color absent --
    the discriminating metric, since v1 showed both models at 1.0
    lenient with ambiguous_count 13/13), the preservation mean,
    per-subtype counts, and the ambiguous count. When no record
    carries a subtype (the 9 RULER tasks) all means are None and
    the ambiguous count is None -- not applicable, not zero."""
    by_subtype: dict[str, list[float]] = {}
    strict_scores: list[float] = []
    ambiguous = 0
    has_subtype = False
    for r in records:
        subtype = r.get("subtype")
        if not subtype:
            continue
        has_subtype = True
        by_subtype.setdefault(subtype, []).append(r["score"])
        if subtype == "overwrite":
            strict_scores.append(score_one_strict(
                r.get("actual_answer", ""), r.get("early_color"),
                r.get("expected_answer")))
        if is_ambiguous(r.get("actual_answer", ""), r.get("early_color"),
                        r.get("expected_answer")):
            ambiguous += 1

    def mean(subtype: str):
        scores = by_subtype.get(subtype)
        return sum(scores) / len(scores) if scores else None

    return {
        "overwrite_mean": mean("overwrite"),
        "overwrite_strict_mean": (
            sum(strict_scores) / len(strict_scores) if strict_scores else None),
        "preservation_mean": mean("preservation"),
        "overwrite_n": len(by_subtype.get("overwrite", [])),
        "preservation_n": len(by_subtype.get("preservation", [])),
        "ambiguous_count": ambiguous if has_subtype else None,
    }
