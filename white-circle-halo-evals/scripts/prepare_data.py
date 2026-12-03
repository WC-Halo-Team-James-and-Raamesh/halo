"""Generate the RULER smoke-test datasets locally. NO GPU, NO model weights.

What it does:
  1. Clones NVIDIA/RULER (main) into <work_dir>/RULER -- ONLY for its
     data-generation scripts (scripts/data/prepare.py and the synthetic JSON
     sources). This is the same source NeMo-Skills rulerv1-ns prepare.py
     clones internally. Main is deprecated as an *evaluation harness*;
     the data generator is what rulerv1-ns itself invokes.
  2. Runs prepare.py once per task, with the model tokenizer, base template,
     --num_samples N, --max_seq_length 8192.
  3. Writes one test.jsonl per task under <out_dir>/<task>/test.jsonl.

Tokenizer: prepare.py needs a HF tokenizer. That downloads ONLY the
tokenizer files for Qwen/Qwen3.8-27B (a few MB), NOT the 27B weights.
If you already have the tokenizer cached, pass --tokenizer-path to reuse it.

Tasks (exact RULER ids, from NeMo-Skills prepare.py):
  niah_single_1/2/3  (single-needle control)
  niah_multikey_1/2/3 (mk_niah), niah_multivalue (mv_niah),
  niah_multiquery (mq_niah), vt (variable_tracking)

Usage (local, CPU only):
  python3 scripts/prepare_data.py --out-dir data/smoke-8k --num-samples 5
  python3 scripts/prepare_data.py --out-dir data/smoke-8k --num-samples 5 \\
      --tokenizer-path Qwen/Qwen3.8-27B --max-seq-length 8192

Inspect the output next with scripts/inspect_data.py BEFORE any GPU run.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

TASKS = [
    "niah_single_1", "niah_single_2", "niah_single_3",
    "niah_multikey_1", "niah_multikey_2", "niah_multikey_3",
    "niah_multivalue", "niah_multiquery", "vt",
]
RULER_REPO = "https://github.com/NVIDIA/RULER"


def run(cmd: list[str], cwd: Path | None = None) -> None:
    print("+", " ".join(str(c) for c in cmd), flush=True)
    subprocess.run(cmd, cwd=cwd, check=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", default="data/smoke-8k")
    ap.add_argument("--work-dir", default="work/ruler-src")
    ap.add_argument("--num-samples", type=int, default=5)
    ap.add_argument("--max-seq-length", type=int, default=8192)
    ap.add_argument("--tokenizer-path", default="Qwen/Qwen3.8-27B")
    ap.add_argument("--seed", type=int, default=42,
                    help="Recorded in the data manifest. Classic prepare.py "
                         "does not take a --seed flag in the invocation "
                         "NeMo-Skills uses; pass extra flags via --prepare-args.")
    ap.add_argument("--prepare-args", default="",
                    help="Extra args passed verbatim to prepare.py, e.g. '--seed 42' if supported.")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    work_dir = Path(args.work_dir)
    ruler_dir = work_dir / "RULER"
    out_dir.mkdir(parents=True, exist_ok=True)

    if not (ruler_dir / "scripts" / "data" / "prepare.py").exists():
        work_dir.mkdir(parents=True, exist_ok=True)
        run(["git", "clone", "--depth", "1", RULER_REPO, str(ruler_dir)])
    else:
        print(f"Reusing existing RULER checkout at {ruler_dir}")

    # Per-length work dir: the upstream generator SKIPS a task if its
    # test.jsonl already exists in save_dir, regardless of --max_seq_length.
    # Reusing one dir across lengths silently copied the 32K files into
    # the 64K run (identical md5, Dec 3). Separate dirs per length.
    data_dir = (work_dir / f"ruler_data-{args.max_seq_length}").resolve()
    for task in TASKS:
        cmd = [
            sys.executable, "prepare.py",
            "--save_dir", str(data_dir),
            "--benchmark", "synthetic",
            "--subset", "test",
            "--task", task,
            "--tokenizer_type", "hf",
            "--tokenizer_path", args.tokenizer_path,
            "--model_template_type", "base",
            "--num_samples", str(args.num_samples),
            "--max_seq_length", str(args.max_seq_length),
            "--random_seed", str(args.seed),
        ]
        if args.prepare_args:
            cmd += args.prepare_args.split()
        run(cmd, cwd=ruler_dir / "scripts" / "data")
        src = data_dir / task / "test.jsonl"
        if not src.exists():
            print(f"ERROR: expected {src} was not created", file=sys.stderr)
            return 1
        dest = out_dir / task
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "test.jsonl").write_bytes(src.read_bytes())
        print(f"wrote {dest / 'test.jsonl'}")

    manifest = {
        "ruler_repo": RULER_REPO,
        "ruler_branch_used_for_data": "main (data scripts only; rulerv1-ns is the eval branch, see configs/smoke_config.json)",
        "tokenizer_path": args.tokenizer_path,
        "model_template_type": "base",
        "tasks": TASKS,
        "num_samples_per_task": args.num_samples,
        "max_seq_length": args.max_seq_length,
        "seed": args.seed,
    }
    (out_dir / "data_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"\nDone. {len(TASKS)} tasks x {args.num_samples} = "
          f"{len(TASKS) * args.num_samples} prompts in {out_dir}")
    print("Next: python3 scripts/inspect_data.py --data-dir", out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
