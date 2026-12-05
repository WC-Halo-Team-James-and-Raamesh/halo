"""Generate the custom overwrite / interference task (8K default, 32K via --length).

Why this task exists (ChatGPT critique #1): GDN-2 decouples the erase gate
(b_t, key side) from the write gate (w_t, value side). The standard RULER
needle tasks only test "remember X"; they cannot tell whether the model
can FORGET an old value and WRITE a new one for the same key. This task
does exactly that:

  - overwrite subtype (13 examples): an early fact ("The color assigned
    to Project X is blue") is later OVERWRITTEN ("...has been changed to
    green"). The model must answer with the NEW color. A model that
    cannot erase returns the old color (or hedges with both).
  - preservation subtype (12 examples): an early fact is followed by an
    UNRELATED update about a different project. The model must answer
    with the ORIGINAL color. A model that overwrites too eagerly (or
    that treats any later sentence as an update to the queried key)
    returns a wrong color.

Distractor sentences assign other colors to other projects, so the
answer color is never the only color in the prompt -- the model must
bind the right color to the right project AND respect recency.

Format matches the RULER records the runners already read:
index, input, outputs (list with one color word), length,
length_w_model_temp, answer_prefix, token_position_answer, plus extra
metadata keys (subtype, project, early_color, later_color) that the
scorer ignores. Scoring is the shared scripts/scoring.py rule (v2:
overwrite_strict_mean -- expected color present AND early color
absent -- reported alongside the lenient overwrite_mean).

Haystack filler is Paul Graham essays (the same source RULER uses),
so the task reads like the other tasks at the same length. Target
prompt length is ~length-192 tokens (input + answer_prefix), so
prompt + 128 generation tokens fits max_model_len with slack.

Deterministic: seed 42, one RNG stream. CPU only, tokenizer only.
Run:  venv/bin/python scripts/generate_overwrite_data.py [--length 32768]
Output: data/overwrite-{8k,32k}/overwrite_1/test.jsonl + data_manifest.json

Filler reuse: the essay pool holds ~700K tokens, so 25 examples at
32K (~800K tokens) cannot draw without replacement. At --length
32768 each example draws from a freshly shuffled copy of the pool
(same seed, deterministic); at 8K the original single-shuffle,
sequential draw is kept, so regenerating 8K reproduces the committed
data byte-for-byte.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

SEED = 42
NUM_SAMPLES = 25
TOKENIZER_PATH = "Qwen/Qwen3.8-27B"
ESSAYS_PATH = ROOT / "work" / "ruler-src" / "RULER" / "scripts" / "data" / "synthetic" / "json" / "PaulGrahamEssays.json"

COLORS = [
    "red", "blue", "green", "yellow", "orange", "purple",
    "pink", "brown", "black", "white", "gray", "teal",
]

PROJECTS = [
    "Project Aurora", "Project Beacon", "Project Cascade", "Project Delta",
    "Project Ember", "Project Falcon", "Project Glacier", "Project Harbor",
    "Project Iris", "Project Juniper", "Project Kite", "Project Lantern",
    "Project Meadow", "Project Nimbus", "Project Onyx", "Project Pioneer",
    "Project Quartz", "Project Ridge", "Project Summit", "Project Timber",
    "Project Umbra", "Project Vortex", "Project Willow", "Project Zephyr",
    "Project Atlas",
]


def split_sentences(text: str) -> list[str]:
    # Split on sentence-ending punctuation followed by whitespace.
    parts = re.split(r"(?<=[.!?])\s+", text)
    out = []
    for p in parts:
        p = " ".join(p.split())
        if len(p) >= 40:  # skip fragments / headings
            out.append(p)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--length", type=int, default=8192,
                        choices=[8192, 32768],
                        help="max_model_len for the task (default 8192)")
    args = parser.parse_args()
    length = args.length
    target_prompt_tokens = length - 192
    max_prompt_tokens = length - 128  # max + 128 gen = max_model_len
    out_dir = ROOT / "data" / f"overwrite-{length // 1024}k" / "overwrite_1"
    # The essay pool holds ~700K tokens: 25 examples at 32K need ~800K,
    # so 32K draws each example's filler from a freshly shuffled copy.
    # At 8K the original single-shuffle draw is kept, so regenerating
    # 8K reproduces the committed data byte-for-byte.
    reuse_filler = length > 8192

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(TOKENIZER_PATH)
    essays = json.loads(ESSAYS_PATH.read_text())
    sentences = split_sentences(essays["text"])
    print(f"filler sentences available: {len(sentences)}")
    # Pre-tokenize filler sentences once (token length only).
    sent_tokens = [len(tok.encode(s)) for s in sentences]
    usable = [(s, n) for s, n in zip(sentences, sent_tokens) if 5 <= n <= 80]
    print(f"usable filler sentences (5-80 tokens): {len(usable)}")

    rng = random.Random(SEED)

    def make_taker(pool):
        idx = [0]

        def take(budget_tokens: int) -> tuple[str, int]:
            """Take filler sentences until budget_tokens is reached/exceeded."""
            chunks, total = [], 0
            while total < budget_tokens and idx[0] < len(pool):
                s, n = pool[idx[0]]
                idx[0] += 1
                chunks.append(s)
                total += n
            return " ".join(chunks), total

        return take

    if not reuse_filler:
        rng.shuffle(usable)  # one shuffled pool; examples draw in order
        take_filler = make_taker(usable)

    records = []
    for i in range(NUM_SAMPLES):
        if reuse_filler:
            pool = usable[:]
            rng.shuffle(pool)
            take_filler = make_taker(pool)
        subtype = "overwrite" if i % 2 == 0 else "preservation"
        project = PROJECTS[i]
        others = [p for p in PROJECTS if p != project]
        rng.shuffle(others)
        distractor_projects = others[:3]

        colors = COLORS[:]
        rng.shuffle(colors)
        early_color = colors[0]
        new_color = colors[1]
        distractor_colors = colors[2:5]

        header = (
            "The following is a project status log compiled from team updates. "
            "Read it carefully and remember the details. "
            "I will quiz you about it afterwards.\n"
        )
        early_fact = f"The color assigned to {project} is {early_color}."
        if subtype == "overwrite":
            later = (
                f"Update: the color assigned to {project} has been "
                f"changed to {new_color}."
            )
            expected = [new_color]
        else:
            later = (
                f"Update: the deadline for {distractor_projects[0]} has been "
                f"moved to next Friday."
            )
            expected = [early_color]
        distractors = " ".join(
            f"The color assigned to {p} is {c}."
            for p, c in zip(distractor_projects, distractor_colors)
        )
        question = (
            f"\nWhat is the current color assigned to {project} "
            f"mentioned in the provided text?"
        )
        answer_prefix = (
            f" The current color assigned to {project} mentioned in the "
            f"provided text is"
        )

        # Assemble with a token budget: header + facts are fixed; filler
        # fills the rest. Fixed part first, then filler in three blocks.
        fixed_text = header + early_fact + " " + later + " " + distractors + question
        fixed_tokens = len(tok.encode(fixed_text)) + len(tok.encode(answer_prefix))
        filler_budget = target_prompt_tokens - fixed_tokens
        # Split filler into three blocks: before the fact, between fact
        # and update, after the update (so the facts are genuinely buried).
        b1 = int(filler_budget * 0.30)
        b2 = int(filler_budget * 0.35)
        b3 = filler_budget - b1 - b2
        f1, n1 = take_filler(b1)
        f2, n2 = take_filler(b2)
        f3, n3 = take_filler(b3)
        body = (
            header + f1 + " " + early_fact + " " + f2 + " " + later + " "
            + distractors + " " + f3
        )
        input_text = body + question
        prompt_tokens = len(tok.encode(input_text)) + len(tok.encode(answer_prefix))
        # Trim trailing filler sentences if we overshot the hard cap.
        while prompt_tokens > max_prompt_tokens:
            # Drop the last filler sentence of block 3 (re-tokenize cheaply
            # because blocks are small relative to the whole prompt).
            f3_sents = re.split(r"(?<=[.!?])\s+", f3)
            if len(f3_sents) <= 1:
                raise RuntimeError(f"example {i}: cannot trim to fit {length}")
            f3 = " ".join(f3_sents[:-1])
            body = (
                header + f1 + " " + early_fact + " " + f2 + " " + later + " "
                + distractors + " " + f3
            )
            input_text = body + question
            prompt_tokens = len(tok.encode(input_text)) + len(tok.encode(answer_prefix))
        if prompt_tokens < target_prompt_tokens - 100:
            raise RuntimeError(f"example {i}: prompt too short ({prompt_tokens})")

        token_position_answer = len(tok.encode(body))
        records.append({
            "index": i,
            "input": input_text,
            "outputs": expected,
            "length": len(tok.encode(input_text)),
            "length_w_model_temp": prompt_tokens,
            "answer_prefix": answer_prefix,
            "token_position_answer": token_position_answer,
            "subtype": subtype,
            "project": project,
            "early_color": early_color,
            "later_color": new_color if subtype == "overwrite" else None,
        })
        print(
            f"[{i:2d}] {subtype:12s} {project:16s} early={early_color:6s} "
            f"expected={expected[0]:6s} prompt_tokens={prompt_tokens}"
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "test.jsonl", "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    manifest = {
        "task": "overwrite_1",
        "description": (
            "Custom overwrite/interference task: early color fact, later "
            "overwrite (or unrelated update for preservation), distractors. "
            "Tests GDN-2 decoupled erase/write gates."
        ),
        "tokenizer_path": TOKENIZER_PATH,
        "model_template_type": "base",
        "num_samples": NUM_SAMPLES,
        "max_seq_length": length,
        "seed": SEED,
        "subtypes": {
            "overwrite": sum(1 for r in records if r["subtype"] == "overwrite"),
            "preservation": sum(1 for r in records if r["subtype"] == "preservation"),
        },
    }
    with open(out_dir.parent / "data_manifest.json", "w") as f:
        json.dump(manifest, f, indent=1)
    print(f"wrote {len(records)} records to {out_dir / 'test.jsonl'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
