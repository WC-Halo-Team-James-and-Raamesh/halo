"""Run RULER on Qwen/Qwen3.8-27B with vLLM. GPU ONLY. Run inside the HF Job.

Design (see configs/smoke_config.json for the pinned values):
  - Base/completion template: the prompt from test.jsonl is sent to vLLM
    as a raw completion prompt. No chat template, no system prompt, no
    <think> tokens. Thinking OFF is inherent to this template; the runner
    saves one raw prompt + raw output per task for manual inspection.
  - Sampling: temperature 0.0, top_p 1.0, top_k -1 (disabled), max_tokens
    per task family (niah 128, vt 30), repetition_penalty 1.0, stop at EOS only.
  - Seed 42. Same script, same seed, same examples for baseline and swapped.
  - Incremental output: after EACH task finishes, the runner writes
    <out>/<task>/predictions.jsonl, <out>/<task>/results.json and updates
    <out>/manifest.json, flushing to disk. A crash in a later task cannot
    destroy earlier tasks. The upload step (upload_results.py) is run
    separately after each task in job_entrypoint.sh, so results also leave
    the ephemeral Job filesystem as they are produced.

Manifest: written per run, one JSON file. Fields: model, revision (exact
commit SHA, resolved at run time -- the run FAILS if it cannot be resolved),
precision, thinking, temperature, top_p, top_k, max_tokens, repetition
penalty, seed, dataset_revision (data_manifest.json content hash / path),
context_length, task, num_samples, transformers version, vllm version,
chat template, MTP enabled, gpu, vllm settings. The model config is read
to record MTP; do not assume it.

Usage (inside the job; model weights are downloaded by vLLM/HF, ~55GB):
  python3 scripts/run_ruler_vllm.py --data-dir data/smoke-8k \\
      --out-dir results/smoke-8k --model Qwen/Qwen3.8-27B \\
      --max-seq-length 8192 --num-samples 5
  # For the full baseline later: --max-seq-length 32768/65536 --num-samples 25/50
  # and --max-num-seqs 1 (set automatically for >=32768).

Pass/fail (see README): a task scoring ~0, a crash, or a raw output that
contains thinking tokens / an empty generation means STOP -- do not run
the 32K/64K lengths on the same checkpoint until the cause is found.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from scoring import score_one, subtype_report  # noqa: E402

TASKS = [
    "niah_single_1", "niah_single_2", "niah_single_3",
    "niah_multikey_1", "niah_multikey_2", "niah_multikey_3",
    "niah_multivalue", "niah_multiquery", "vt",
]
MAX_TOKENS = {"niah": 128, "vt": 30, "cwe": 120, "fwe": 50, "qa": 32}


def family(task: str) -> str:
    return "vt" if task == "vt" else "niah"


def prompt_text(entry: dict) -> str:
    base = entry.get("input") or entry.get("question") or ""
    answer_prefix = entry.get("answer_prefix", "")
    if not answer_prefix:
        raise ValueError(f"Missing answer_prefix in entry index={entry.get('index')}")
    return base + answer_prefix


def expected(entry: dict):
    return entry.get("outputs") or entry.get("expected_answer") or ""


def resolve_revision(model: str, revision: str | None) -> str:
    """Resolve the exact commit SHA for the model repo. Fails loudly."""
    from huggingface_hub import HfApi
    api = HfApi()
    info = api.model_info(model, revision=revision)
    sha = getattr(info, "sha", None)
    if not sha:
        raise RuntimeError(f"could not resolve revision SHA for {model}@{revision}")
    return sha


def preflight_headroom(data_dir: Path, num_samples: int,
                       max_seq_length: int, tokenizer,
                       tasks: list | None = None) -> dict:
    """Authoritative headroom gate (ChatGPT review #22; mirrors the
    GDN-2 runner's preflight_headroom).

    Tokenizes EVERY prompt this run will send -- input + answer_prefix,
    exactly as prompt_text() builds it -- with the tokenizer from the
    EXACT resolved model revision (not the default Qwen tokenizer
    path, which may resolve to a different revision than the pinned
    model revision), and checks prompt tokens + task max_tokens <=
    max_seq_length. Runs BEFORE the LLM engine is constructed, so a
    too-long prompt fails fast with no GPU time spent. Returns the
    measured worst case; raises SystemExit(2) on any overflow (no
    silent truncation, no lowering of max_tokens).
    """
    worst = None
    per_task = {}
    total = 0
    for task in (tasks or TASKS):
        path = data_dir / task / "test.jsonl"
        entries = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        entries = entries[:num_samples]
        task_worst = None
        for entry in entries:
            prompt = prompt_text(entry)
            # tokenizer.encode default (add_special_tokens=True) matches
            # vLLM's prompt tokenization path for this tokenizer (Qwen
            # adds no BOS/EOS on encode). len() is the prompt token count
            # vLLM will see, before generation.
            n = len(tokenizer.encode(prompt))
            need = n + MAX_TOKENS[family(task)]
            total += 1
            if task_worst is None or need > task_worst["prompt_plus_gen"]:
                task_worst = {"task": task, "index": entry.get("index"),
                              "prompt_tokens": n, "max_tokens": MAX_TOKENS[family(task)],
                              "prompt_plus_gen": need}
            if worst is None or need > worst["prompt_plus_gen"]:
                worst = dict(task_worst)
        per_task[task] = task_worst
    headroom = max_seq_length - worst["prompt_plus_gen"]
    result = {
        "tokenizer": "snapshot tokenizer from resolved model revision (AutoTokenizer)",
        "max_model_len": max_seq_length,
        "num_prompts_checked": total,
        "longest_prompt_tokens": worst["prompt_tokens"],
        "longest_prompt_task": worst["task"],
        "longest_prompt_index": worst["index"],
        "worst_prompt_plus_gen": worst["prompt_plus_gen"],
        "headroom_tokens": headroom,
        "per_task_worst": per_task,
    }
    print("HEADROOM PREFLIGHT:", json.dumps(result, indent=2), flush=True)
    if headroom < 0:
        print(f"ERROR: headroom preflight FAILED: worst prompt "
              f"({worst['task']} index={worst['index']}) is "
              f"{worst['prompt_tokens']} tokens + "
              f"{worst['max_tokens']} generation = "
              f"{worst['prompt_plus_gen']}, which exceeds "
              f"max_model_len={max_seq_length} by {-headroom} tokens. "
              f"Refusing to start inference -- do NOT truncate or lower "
              f"max_tokens silently.", file=sys.stderr)
        raise SystemExit(2)
    return result


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3.8-27B")
    ap.add_argument("--revision", default=None,
                    help="Exact commit SHA if known; otherwise resolved at run time and recorded.")
    ap.add_argument("--max-seq-length", type=int, default=8192)
    ap.add_argument("--num-samples", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    ap.add_argument("--max-num-seqs", type=int, default=None,
                    help="Defaults to 4 at 8K, 1 at >=32K.")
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
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # --- manifest inputs, resolved before any GPU work ---
    import transformers
    import vllm
    revision = resolve_revision(args.model, args.revision)
    max_num_seqs = args.max_num_seqs if args.max_num_seqs is not None else (
        1 if args.max_seq_length >= 32768 else 4)
    data_manifest = {}
    dm_path = data_dir / "data_manifest.json"
    if dm_path.exists():
        data_manifest = json.loads(dm_path.read_text())
    dataset_revision = hashlib.sha256(
        json.dumps(data_manifest, sort_keys=True).encode()).hexdigest()[:16]

    manifest: dict = {
        "model": args.model,
        "revision": revision,
        "precision": "bfloat16",
        "thinking": False,
        "temperature": 0.0,
        "top_p": 1.0,
        "top_k": -1,
        "max_tokens": MAX_TOKENS,
        "repetition_penalty": 1.0,
        "stop": "EOS only",
        "seed": args.seed,
        "dataset_revision": dataset_revision,
        "data_manifest": data_manifest,
        "context_length": args.max_seq_length,
        "num_samples": args.num_samples,
        "transformers_version": transformers.__version__,
        "vllm_version": vllm.__version__,
        "chat_template": "none - base/completion template",
        "mtp_enabled": None,  # filled from model config below
        "vllm": {
            "dtype": "bfloat16",
            "max_model_len": args.max_seq_length,
            "gpu_memory_utilization": args.gpu_memory_utilization,
            "max_num_seqs": max_num_seqs,
        },
        "tasks": {},
    }

    # --- headroom preflight (ChatGPT review #22) ---
    # Tokenize every prompt with the tokenizer from the EXACT resolved
    # model revision, BEFORE the LLM engine is constructed. Fails
    # (exit 2) if any prompt + generation exceeds max_model_len. This
    # is the authoritative gate: inspect_data.py in the entrypoint
    # uses the default Qwen tokenizer path, which may resolve to a
    # different revision than the pinned model revision -- do not rely
    # on it for the 11-token 32K margin. Only tokenizer files are
    # downloaded here (a few MB); the weights still come via vLLM.
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer
    try:
        tok_dir = snapshot_download(
            repo_id=args.model, revision=revision,
            allow_patterns=["tokenizer.json", "tokenizer_config.json",
                            "vocab.json", "merges.txt",
                            "special_tokens_map.json", "added_tokens.json"])
        snapshot_tokenizer = AutoTokenizer.from_pretrained(tok_dir)
    except Exception as exc:  # noqa: BLE001
        print(f"ERROR: cannot load tokenizer for {args.model}@{revision}: "
              f"{exc}", file=sys.stderr)
        return 2
    manifest["preflight_headroom"] = preflight_headroom(
        data_dir, args.num_samples, args.max_seq_length, snapshot_tokenizer,
        tasks=tasks)
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))

    # --- load model (this downloads ~55GB of weights on first run) ---
    from vllm import LLM, SamplingParams
    llm = LLM(model=args.model, revision=revision, dtype="bfloat16",
              max_model_len=args.max_seq_length,
              gpu_memory_utilization=args.gpu_memory_utilization,
              max_num_seqs=max_num_seqs, seed=args.seed)
    try:
        cfg = llm.get_default_sampling_params()
    except Exception:
        cfg = None
    # MTP: read from the loaded model's config if present; never assume.
    try:
        model_cfg = llm.llm_engine.model_config.hf_config
        manifest["mtp_enabled"] = bool(getattr(model_cfg, "mtp_enabled", False)) \
            if hasattr(model_cfg, "mtp_enabled") else "not present in config"
    except Exception as exc:  # noqa: BLE001
        manifest["mtp_enabled"] = f"unknown ({exc})"
    manifest["gpu"] = "see job logs (nvidia-smi)"
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))

    # --- run task by task, writing + flushing after each one ---
    for task in tasks:
        t0 = time.time()
        path = data_dir / task / "test.jsonl"
        entries = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        entries = entries[: args.num_samples]
        prompts = [prompt_text(e) for e in entries]
        params = SamplingParams(
            temperature=0.0, top_p=1.0, top_k=-1,
            max_tokens=MAX_TOKENS[family(task)],
            repetition_penalty=1.0, seed=args.seed,
        )
        outputs = llm.generate(prompts, params)
        task_dir = out_dir / task
        task_dir.mkdir(parents=True, exist_ok=True)
        scored = []
        with open(task_dir / "predictions.jsonl", "w") as f:
            for entry, out in zip(entries, outputs):
                text = out.outputs[0].text if out.outputs else ""
                record = {
                    "index": entry.get("index"),
                    "input": prompt_text(entry),
                    "expected_answer": expected(entry),
                    "actual_answer": text,
                    "parsed_answer": text.strip(),
                    "score": score_one(text, expected(entry)),
                    "finish_reason": out.outputs[0].finish_reason if out.outputs else None,
                    "num_tokens_generated": len(out.outputs[0].token_ids) if out.outputs else 0,
                }
                # Subtype metadata (overwrite task only -- ChatGPT
                # overwrite re-review): kept in the record so the
                # subtype split is reproducible from predictions.jsonl
                # alone. RULER entries have no subtype key, so their
                # records are unchanged.
                if "subtype" in entry:
                    record["subtype"] = entry.get("subtype")
                    record["early_color"] = entry.get("early_color")
                    record["later_color"] = entry.get("later_color")
                scored.append(record)
                f.write(json.dumps(record) + "\n")
                f.flush()
        mean = sum(r["score"] for r in scored) / len(scored) if scored else None
        # Subtype-level reporting (ChatGPT overwrite re-review): the
        # overwrite mean and preservation mean separately, plus the
        # count of ambiguous answers stating both colors. All None
        # for tasks without subtype metadata (the 9 RULER tasks).
        sub_report = subtype_report(scored)
        result = {
            "task": task, "context_length": args.max_seq_length,
            "num_samples": len(scored), "mean_score": mean,
            "overwrite_mean": sub_report["overwrite_mean"],
            "overwrite_strict_mean": sub_report["overwrite_strict_mean"],
            "preservation_mean": sub_report["preservation_mean"],
            "ambiguous_count": sub_report["ambiguous_count"],
            "seconds": round(time.time() - t0, 1),
            "raw_prompt_saved": True,
            "warning": ("SCORE ~0 -- stop and investigate before running longer lengths"
                        if mean is not None and mean < 0.05 else None),
        }
        (task_dir / "results.json").write_text(json.dumps(result, indent=2))
        manifest["tasks"][task] = result
        (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
        print(f"{task}: n={len(scored)} mean={mean} in {result['seconds']}s", flush=True)
        # LOG-RECOVERY: the subtype means and ambiguous count are
        # printed here, not only in results.json/manifest, so they
        # survive in the Job logs when uploads fail.
        if sub_report["ambiguous_count"] is not None:
            print(f"SUBTYPE REPORT {task}: {json.dumps(sub_report)}", flush=True)
        if mean is not None and mean < 0.05:
            print(f"WARNING: {task} scored ~0. See README pass/fail -- do not "
                  f"proceed to longer lengths on this checkpoint.", flush=True)

    print(f"\nDone. Results in {out_dir} (manifest.json updated after every task).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
