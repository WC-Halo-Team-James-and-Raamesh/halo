"""Inspect generated RULER data BEFORE any GPU run. CPU only, no model.

Reads <data-dir>/<task>/test.jsonl for every task, checks:
  - example counts (must equal --num-samples per task)
  - prompt token lengths, using the tokenizer if available (falls back to
    character/4 as a rough estimate, clearly labelled as an estimate)
  - that prompts actually reach near the target length (a prompt that is
    far short of 8K means the length padding failed and the eval would
    silently measure the wrong thing)
  - prints 2 full examples per task (input truncated to 600 chars in the
    terminal, full input saved to the inspection report) with expected answer

Writes <data-dir>/inspection_report.json with counts, length stats and the
sample examples. A human must read it and confirm the prompts look like
real RULER needle tasks before submitting a GPU job.

Usage:
  python3 scripts/inspect_data.py --data-dir data/smoke-8k --num-samples 5
  python3 scripts/inspect_data.py --data-dir data/smoke-8k --tokenizer-path Qwen/Qwen3.8-27B
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

TASKS = [
    "niah_single_1", "niah_single_2", "niah_single_3",
    "niah_multikey_1", "niah_multikey_2", "niah_multikey_3",
    "niah_multivalue", "niah_multiquery", "vt",
]
# Generation headroom (ChatGPT full-baseline review): the prompt the
# model actually sees is input + answer_prefix, and vLLM then generates
# up to MAX_TOKENS[family] more tokens inside max_model_len. Must hold:
#   prompt_tokens + MAX_TOKENS[family(task)] <= max_seq_length
# for every example, otherwise generation is silently truncated at
# 32K/64K. Values mirror run_ruler_vllm.py MAX_TOKENS.
MAX_TOKENS = {"niah": 128, "vt": 30}


def family(task: str) -> str:
    return "vt" if task == "vt" else "niah"


def load_tokenizer(path: str):
    try:
        from transformers import AutoTokenizer
        return AutoTokenizer.from_pretrained(path)
    except Exception as exc:  # noqa: BLE001 - tokenizer is optional here
        print(f"WARNING: could not load tokenizer {path}: {exc}")
        print("Falling back to chars/4 length estimates (labelled as estimates).")
        return None


def prompt_text(entry: dict) -> str:
    # Mirror run_ruler_vllm.py prompt_text(): the model sees input +
    # answer_prefix. Counting input only understates the prompt by the
    # prefix and hides a headroom overflow at 32K/64K.
    base = entry.get("input") or entry.get("question") or ""
    return base + entry.get("answer_prefix", "")


def has_answer_prefix(entry: dict) -> bool:
    return bool(entry.get("answer_prefix"))


def expected(entry: dict):
    return entry.get("outputs") or entry.get("expected_answer") or ""


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", default="data/smoke-8k")
    ap.add_argument("--num-samples", type=int, default=5)
    ap.add_argument("--max-seq-length", type=int, default=8192)
    ap.add_argument("--tokenizer-path", default="Qwen/Qwen3.8-27B")
    ap.add_argument("--samples-to-print", type=int, default=2)
    ap.add_argument("--tasks", default=None,
                    help="Comma-separated task subset (default: all 9 RULER "
                         "tasks). A name outside TASKS is allowed only if "
                         "its test.jsonl exists under --data-dir -- used for "
                         "the custom overwrite_1 task.")
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    if args.tasks:
        tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
        unknown = [t for t in tasks
                   if t not in TASKS and not (data_dir / t / "test.jsonl").exists()]
        if unknown:
            print(f"ERROR: unknown task(s): {unknown}", file=sys.stderr)
            return 2
    else:
        tasks = list(TASKS)
    tok = load_tokenizer(args.tokenizer_path)
    # Length shortfalls are warnings, not fatal problems, when the task is
    # still long-context (>= 5000 tokens). Known case: niah_multikey_3
    # tops out at ~6198 tokens vs the 8192 target because the upstream
    # RULER generator's UUID-dense needle haystack does not pad to full
    # length. ~6.2K tokens is still long-context and fine for a smoke
    # test. Still fatal: missing files, wrong example counts, empty
    # prompts, or a longest prompt under 5000 tokens.
    report: dict = {"tasks": {}, "problems": [], "warnings": []}
    ok = True

    for task in tasks:
        path = data_dir / task / "test.jsonl"
        if not path.exists():
            report["problems"].append(f"{task}: missing {path}")
            ok = False
            continue
        entries = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        if len(entries) != args.num_samples:
            report["problems"].append(
                f"{task}: expected {args.num_samples} examples, found {len(entries)}")
            ok = False
        lengths = []
        missing_prefix = 0
        for e in entries:
            text = prompt_text(e)
            if not has_answer_prefix(e):
                missing_prefix += 1
            if tok is not None:
                lengths.append(len(tok(text)["input_ids"]))
            else:
                lengths.append(len(text) // 4)
        lengths.sort()
        gen_tokens = MAX_TOKENS[family(task)]
        task_report = {
            "n": len(entries),
            "length_min": lengths[0] if lengths else None,
            "length_median": int(statistics.median(lengths)) if lengths else None,
            "length_max": lengths[-1] if lengths else None,
            "length_source": "tokenizer" if tok is not None else "chars/4 estimate",
            "length_includes": "input + answer_prefix (full prompt as sent to vLLM)",
            "max_tokens_generation": gen_tokens,
            "headroom_max_prompt_plus_gen": (lengths[-1] + gen_tokens) if lengths else None,
            "headroom_limit": args.max_seq_length,
            "missing_answer_prefix": missing_prefix,
            "target_length": args.max_seq_length,
            "examples": [],
        }
        if missing_prefix:
            report["problems"].append(
                f"{task}: {missing_prefix}/{len(entries)} records missing "
                f"answer_prefix -- the runner raises on these, so the Job would fail")
            ok = False
        if lengths and lengths[-1] + gen_tokens > args.max_seq_length:
            report["problems"].append(
                f"{task}: longest prompt {lengths[-1]} tokens + {gen_tokens} "
                f"generation tokens = {lengths[-1] + gen_tokens} exceeds "
                f"max_seq_length {args.max_seq_length} -- generation would be "
                f"silently truncated")
            ok = False
        if lengths and lengths[-1] < 5000:
            report["problems"].append(
                f"{task}: longest prompt is {lengths[-1]} tokens, "
                f"well short of target {args.max_seq_length} -- length padding may have failed")
            ok = False
        elif lengths and lengths[-1] < args.max_seq_length * 0.7:
            # Catches the Dec 3 bug: 32K files reused as 64K data (longest
            # ~32.6K = 50% of 65,536). A genuine shortfall like multikey_3
            # at 8K (longest 6198 = 76% of target) still passes as a warning.
            report["problems"].append(
                f"{task}: longest prompt is {lengths[-1]} tokens, "
                f"only {lengths[-1] / args.max_seq_length:.0%} of target "
                f"{args.max_seq_length} -- wrong-length data was probably "
                f"reused (e.g. 32K files copied into a 64K run)")
            ok = False
        elif lengths and lengths[-1] < args.max_seq_length * 0.8:
            report["warnings"].append(
                f"{task}: longest prompt is {lengths[-1]} tokens, "
                f"short of target {args.max_seq_length} but still long-context "
                f"(>= 5000 tokens) -- known upstream-generator quirk, not fatal")
        for e in entries[: args.samples_to_print]:
            task_report["examples"].append({
                "input_full": prompt_text(e),
                "input_preview_600": prompt_text(e)[:600],
                "expected_answer": expected(e),
            })
        report["tasks"][task] = task_report
        print(f"{task}: n={len(entries)} len median={task_report['length_median']} "
              f"max={task_report['length_max']} (target {args.max_seq_length})")

    (data_dir / "inspection_report.json").write_text(json.dumps(report, indent=2))
    print(f"\nReport written to {data_dir / 'inspection_report.json'}")
    if report.get("warnings"):
        print("WARNINGS (non-fatal):")
        for w in report["warnings"]:
            print(" -", w)
    if report["problems"]:
        print("PROBLEMS:")
        for p in report["problems"]:
            print(" -", p)
        print("Do NOT submit a GPU job until these are fixed.")
        return 1
    print("No problems found. Read the sample examples in the report, "
          "confirm they look like real RULER needle tasks, then submit the GPU job.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
