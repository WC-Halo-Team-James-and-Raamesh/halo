# Overwrite / interference task — design note

## What it is

`overwrite_1`: 25 examples, 8K, seed 42, same RULER record format as the
9 baseline tasks (`index`, `input`, `outputs`, `length`,
`length_w_model_temp`, `answer_prefix`, `token_position_answer`, plus
`subtype` / `project` / `early_color` / `later_color` metadata the
scorer ignores). Haystack filler is Paul Graham essays, the same source
RULER uses. Prompt lengths 7999–8061 tokens (input + answer_prefix),
so prompt + 128 generation tokens fits `max_model_len` 8192.

## Why it exists

GDN-2 decouples the erase gate (`b_t`, key side) from the write gate
(`w_t`, value side). Standard RULER needle tasks only test "remember
X" — they cannot tell whether the model can FORGET an old value and
WRITE a new one for the same key. This task is the direct test of that
decoupling, which is the whole point of the swap (ChatGPT critique #1).

## Structure of one example

1. Header: a project status log, "remember the details".
2. Filler (~30% of the prompt).
3. Early fact: "The color assigned to Project X is {early}."
4. Filler (~35%).
5. Later update — depends on subtype — then distractor sentences
   assigning other colors to other projects, then filler to ~8000 tokens.
6. Question: "What is the current color assigned to Project X
   mentioned in the provided text?" + answer_prefix.

## The two subtypes (13 overwrite / 12 preservation)

- **overwrite** (13): the update is "the color assigned to Project X
  has been changed to {new}." Expected answer = the NEW color. A model
  that cannot erase answers the old color.
- **preservation** (12): the update is unrelated and about a different
  project ("the deadline for Project Y has been moved to next Friday").
  Expected answer = the ORIGINAL color. A model that overwrites too
  eagerly, or treats any later sentence as an update to the queried
  key, answers a wrong color.

Distractor colors are always distinct from both the early and the new
color, so the answer is never identifiable by "the only color in the
prompt" — the model must bind the right color to the right project
AND respect recency.

## How to read the score

Scoring is the shared `scripts/scoring.py` substring rule (expected
color word in the normalised prediction). Reference points, computed
from the data itself (no model needed):

- A model that **cannot erase** — always answers the early color —
  scores **0.48** (12/25: preservation only, overwrite 0/13).
- A model that **answers the most recent assignment to the queried
  project** scores **1.0**.
- A model that answers the **last color word in the prompt**
  (recency heuristic, ignoring which project it belongs to) scores
  **0.0** — the last color in the prompt is always a distractor color,
  by construction. So a high score cannot be faked by recency alone.

Report the two subtype means separately, not just the overall mean:
a model can be perfect on overwrite and broken on preservation (or
vice versa), and the split is the diagnosis. The interesting
comparison is baseline-vs-swapped per subtype, and (later)
equivalence-init vs Astra-init vs trained.

## Known limits

- Single color word answers: a model that outputs both colors
  ("blue, now green") scores 1 by the substring rule — same leniency
  as the RULER needle tasks. Raw predictions are saved, so any such
  case can be re-checked by hand.
- 8K only, 25 examples. If the signal is real, extend to 32K with the
  same generator (change `MAX_PROMPT_TOKENS` / target and `LENGTH`).
- The task is custom, not part of official RULER — say so in any
  writeup. It is a diagnostic, not a leaderboard number.

## How to run it (after ChatGPT review)

Needs its own ChatGPT approval before any Job (standing rule). The
runners and entrypoints already accept a task subset:

- Baseline (original Qwen): `MODE=baseline LENGTH=8192
  LABEL_OVERRIDE=overwrite-8k-baseline DATA_LABEL_OVERRIDE=overwrite-8k
  TASKS=overwrite_1` — via the baseline submit path.
- Swapped (GDN-2 GGUF): `MODE=gdn2 LENGTH=8192
  LABEL_OVERRIDE=overwrite-8k-gdn2 DATA_LABEL_OVERRIDE=overwrite-8k
  TASKS=overwrite_1` — via `scripts/submit_gdn2_smoke.sh` with those
  env vars, or the equivalent `hf jobs run` command from the Mac.
- Results land under `overwrite-8k-baseline/` and
  `overwrite-8k-gdn2/` in the dataset repo, never under `baseline-8k/`
  or `gdn2-8k/`, so the 9-task comparisons are untouched.
