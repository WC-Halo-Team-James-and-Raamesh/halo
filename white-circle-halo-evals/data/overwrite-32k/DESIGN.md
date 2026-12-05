# Overwrite / interference task, 32K — design note

Same task as `data/overwrite-8k/DESIGN.md`, extended to 32K. Read
that note first; this one records only what differs at 32K.

## What differs

- `overwrite_1`: 25 examples, 32K, seed 42, same generator
  (`scripts/generate_overwrite_data.py --length 32768`), same 13
  overwrite / 12 preservation split, same projects, same color
  assignment logic. Prompt tokens 32,542–32,629 (input +
  answer_prefix); worst prompt + 128 generation tokens is 32,757,
  inside `max_model_len` 32768 with slack 11. Inspection clean
  (`data/overwrite-32k/inspection_report.json`, "No problems
  found").
- Filler reuse: the Paul Graham pool holds ~700K tokens, so 25
  examples at 32K (~800K tokens) cannot draw without replacement.
  Each 32K example draws from a freshly shuffled copy of the pool
  (same seed 42, deterministic). Filler sentences therefore repeat
  across examples, but each example's filler order and content
  differ, and the facts (project, colors) are unique per example.
  The 8K data is untouched — regenerating it reproduces the
  committed files byte-for-byte.
- Scoring is the v2 rule from the start: report
  `overwrite_strict_mean` (new color present AND old color absent)
  alongside the lenient `overwrite_mean`, plus
  `preservation_mean` and `ambiguous_count`.

## Reference points (verified on the real 32K data, no model needed)

- A model that **cannot erase** — always answers the early color —
  scores overwrite_mean 0.0 and overwrite_strict_mean 0.0
  (overall 0.48 lenient: preservation only, 12/25).
- A model that **hedges** — answers both colors — scores
  overwrite_mean 1.0 but overwrite_strict_mean **0.0** (this is
  what both models did in the 8K v1 runs).
- A model that **answers the most recent assignment to the queried
  project, stating only the new color**, scores 1.0 on both.
- A model that answers the **last color word in the prompt**
  scores **0.0** — verified on the 32K data: the last color in the
  prompt is always a distractor color, by construction.

## Why 32K matters

The 8K v1 runs saturated (both models 1.0 lenient, ambiguous
13/13). If the v2 strict scorer still cannot separate the models
at 8K, the longer context is the next discriminator: the overwrite
fact sits ~10K tokens before the question instead of ~2.5K, so
tracking the recency binding is harder and hedging is more likely
to show up as a strict-score gap.

## How to run it (after ChatGPT review)

Needs its own ChatGPT approval before any Job (standing rule).
The runners and entrypoints already accept a task subset and the
v2 scorer is in the branch (commit ff963b8):

- Baseline (original Qwen): `MODE=baseline LENGTH=32768
  LABEL_OVERRIDE=overwrite-32k-v2-baseline
  DATA_LABEL_OVERRIDE=overwrite-32k TASKS=overwrite_1
  MAX_NUM_SEQS=1` — via the baseline submit path.
- Swapped (GDN-2 GGUF): `MODE=gdn2 LENGTH=32768
  LABEL_OVERRIDE=overwrite-32k-v2-gdn2
  DATA_LABEL_OVERRIDE=overwrite-32k TASKS=overwrite_1` — via
  `scripts/submit_gdn2_smoke.sh` with those env vars, or the
  equivalent `hf jobs run` command from the Mac.
- Results land under `overwrite-32k-v2-baseline/` and
  `overwrite-32k-v2-gdn2/` in the dataset repo, never under the
  8K labels or the 9-task comparisons.
- Hardware: a100-large (the 4 GiB fixed KV floor already proved
  at 32K in the RULER run: 59,439 tokens capacity). Timeout 2h
  each is ample (25 prompts; the 450-prompt 32K RULER run took
  2h14m including init).

## Known limits

- Same as the 8K note: strict containment is conservative — it
  can reject an otherwise correct answer if the old color appears
  incidentally. It is a diagnostic, not a universal measure of
  overwrite reasoning; inspect the raw predictions alongside it.
- 25 examples. The task is custom, not part of official RULER —
  say so in any writeup.
