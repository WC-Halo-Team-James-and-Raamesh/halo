"""Scoring self-test. CPU only, no model, no GPU, no network.

Run: python3 scripts/test_scoring.py
Checks the scoring rule in scoring.py against hand-written cases:
exact match, correct answer with preamble, wrong answer, empty prediction,
multiquery partial credit, and whitespace/case handling.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from scoring import normalise, score_one, score_examples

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
    if failures:
        print(f"{failures} scoring case(s) failed")
        return 1
    print("All scoring self-tests passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
