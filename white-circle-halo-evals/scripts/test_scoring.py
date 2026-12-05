"""Scoring self-test. CPU only, no model, no GPU, no network.

Run: python3 scripts/test_scoring.py
Checks the scoring rule in scoring.py against hand-written cases:
exact match, correct answer with preamble, wrong answer, empty prediction,
multiquery partial credit, and whitespace/case handling.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from scoring import (is_ambiguous, normalise, score_examples, score_one,
                      score_one_strict, subtype_report)

CASES = [
    # (prediction, expected, want)
    ("42", "42", 1.0),                       # exact
    ("The answer is 42.", "42", 1.0),        # correct + preamble (substring)
    ("The answer is 43.", "42", 0.0),        # wrong value
    ("", "42", 0.0),                         # empty generation
    ("  blue  ", "blue", 1.0),               # whitespace
    ("Blue", "blue", 0.0),                   # case-sensitive: RULER values are case-sensitive
    ("green", ["blue", "green"], 0.5),       # multiquery: 1 of 2
    ("blue and green", ["blue", "green"], 1.0),
    ("red", ["blue", "green"], 0.0),
]


def main() -> int:
    failures = 0
    for pred, exp, want in CASES:
        got = score_one(pred, exp)
        status = "ok" if got == want else "FAIL"
        if got != want:
            failures += 1
        print(f"{status}: score_one({pred!r}, {exp!r}) = {got}, want {want}")
    batch = score_examples([
        {"prediction": "42", "expected_answer": "42"},
        {"prediction": "43", "expected_answer": "42"},
    ])
    assert batch == {"n": 2, "mean": 0.5}, batch
    print("ok: score_examples batch mean = 0.5")
    assert normalise("  a   b. ") == "a b", normalise("  a   b. ")
    print("ok: normalise collapses whitespace and strips trailing period")
    # Ambiguous answers: both the early and the expected color present.
    assert is_ambiguous("blue, now green", "blue", ["green"]) is True
    assert is_ambiguous("green", "blue", ["green"]) is False
    assert is_ambiguous("blue", "blue", ["green"]) is False
    assert is_ambiguous("white", "white", ["white"]) is False  # preservation: early == expected
    assert is_ambiguous("white and black", "white", ["white"]) is False
    assert is_ambiguous("", "blue", ["green"]) is False
    assert is_ambiguous("blue, now green", "blue", ["blue", "green"]) is False  # multi-value: undefined
    print("ok: is_ambiguous flags both-colors answers only when the colors differ")
    # Strict overwrite score (v2): new color present AND old color absent.
    assert score_one_strict("green", "blue", ["green"]) == 1.0
    assert score_one_strict("blue, now green", "blue", ["green"]) == 0.0  # hedged
    assert score_one_strict("blue", "blue", ["green"]) == 0.0  # cannot erase
    assert score_one_strict("red", "blue", ["green"]) == 0.0  # neither color
    assert score_one_strict("white", "white", ["white"]) == 1.0  # preservation: same as score_one
    assert score_one_strict("", "blue", ["green"]) == 0.0
    assert score_one_strict("green", None, ["green"]) == 1.0  # no early color: same as score_one
    print("ok: score_one_strict awards 1 only when the new color is present and the old color is absent")
    # Subtype report: split means + ambiguous count; None when no subtype.
    # The third overwrite record ("blue, now green") is lenient 1.0 but
    # strict 0.0, so overwrite_strict_mean is 1/3 while overwrite_mean is 2/3.
    report = subtype_report([
        {"subtype": "overwrite", "score": 1.0, "early_color": "blue",
         "expected_answer": ["green"], "actual_answer": "green"},
        {"subtype": "overwrite", "score": 0.0, "early_color": "red",
         "expected_answer": ["yellow"], "actual_answer": "red"},
        {"subtype": "overwrite", "score": 1.0, "early_color": "blue",
         "expected_answer": ["green"], "actual_answer": "blue, now green"},
        {"subtype": "preservation", "score": 1.0, "early_color": "white",
         "expected_answer": ["white"], "actual_answer": "white"},
    ])
    assert report == {"overwrite_mean": 2 / 3, "overwrite_strict_mean": 1 / 3,
                      "preservation_mean": 1.0,
                      "overwrite_n": 3, "preservation_n": 1,
                      "ambiguous_count": 1}, report
    print("ok: subtype_report splits overwrite/preservation means, adds the strict overwrite mean, and counts ambiguous answers")
    plain = subtype_report([{"score": 1.0, "expected_answer": "42",
                             "actual_answer": "42"}])
    assert plain == {"overwrite_mean": None, "overwrite_strict_mean": None,
                     "preservation_mean": None,
                     "overwrite_n": 0, "preservation_n": 0,
                     "ambiguous_count": None}, plain
    print("ok: subtype_report is all-None for tasks without subtype metadata")
    if failures:
        print(f"{failures} scoring case(s) failed")
        return 1
    print("All scoring self-tests passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
