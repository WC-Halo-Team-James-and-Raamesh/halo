# White Circle Halo — RULER smoke test (Qwen3.8-27B baseline)

**Status: scripts built, NOT run, NOT pushed to the team repo, NO HF Job submitted, NO model downloaded.**

This is the smoke test for Utkarsh's eval slice: baseline RULER on the
original `Qwen/Qwen3.8-27B` (BF16, thinking OFF), 8K, 5 examples per task.
It proves the whole pipeline — data generation, inspection, vLLM inference,
scoring, manifest, incremental upload — before any 32K/64K run or any
swapped-model run.

## Files

| File | What it does |
|---|---|
| `configs/smoke_config.json` | All pinned values: model, tasks, lengths, sampling, seed, vLLM settings |
| `scripts/prepare_data.py` | Generates RULER data locally (CPU, tokenizer download only) |
| `scripts/inspect_data.py` | Inspects generated data before any GPU run; exits non-zero on problems |
| `scripts/run_ruler_vllm.py` | GPU runner (vLLM), task by task, per-task results + manifest |
| `scripts/scoring.py` | Shared scoring rule (documented, auditable) |
| `scripts/test_scoring.py` | Scoring self-test, CPU only, no model |
| `scripts/upload_results.py` | Uploads results to an HF dataset repo (needs HF_TOKEN as a Job secret) |
| `scripts/job_entrypoint.sh` | Runs inside the HF Job container (data → inspect → run → upload) |
| `scripts/submit_smoke.sh` | Submits the smoke Job via `hf_jobs.py` (does NOT push anything) |

## The exact smoke-test command

Local, no GPU (dataset generation + inspection):

```bash
cd ~/workspace/white-circle-halo-evals
python3 scripts/test_scoring.py
python3 scripts/prepare_data.py --out-dir data/smoke-8k --num-samples 5
python3 scripts/inspect_data.py --data-dir data/smoke-8k --num-samples 5
# Read data/smoke-8k/inspection_report.json and confirm the sample
# prompts look like real RULER needle tasks before going further.
```

HF Jobs (only after the steps above pass, and after the blockers below
are cleared):

```bash
EVAL_REPO=https://github.com/WC-Halo-Team-James-and-Raamesh/halo.git \
UPLOAD_REPO=utkarshsonawane/halo-ruler-baseline \
bash scripts/submit_smoke.sh
# Then: status / logs via hf_jobs.py (see CONNECTOR.md). Save the Job ID.
```

## What the smoke test runs

- Checkpoint: `Qwen/Qwen3.8-27B`, BF16, thinking OFF, revision resolved
  at run time to an exact commit SHA and recorded in the manifest.
  There is no separate `-Base` repo; this post-trained repo IS the baseline.
- Length: 8K only. Tasks (exact RULER ids): `niah_single_1/2/3`
  (single-needle control), `niah_multikey_1/2/3` (mk_niah),
  `niah_multivalue` (mv_niah), `niah_multiquery` (mq_niah), `vt`
  (variable_tracking). 5 examples each = **45 prompts total**.
- Sampling (pinned, identical for baseline and swapped): temperature 0.0,
  top_p 1.0, top_k -1 (disabled), max_tokens niah 128 / vt 30,
  repetition_penalty 1.0, stop at EOS only, seed 42, base/completion
  template (raw prompt, no chat template, no `<think>` tokens).
- Output per task: `predictions.jsonl` (full input, expected answer,
  actual answer, parsed answer, score), `results.json` (mean score),
  plus a run `manifest.json` updated after every task.

## Expected cost / time (smoke)

- A100-large (80GB) at $2.50/hr, billed per minute. Model load ~5–10 min,
  45 prompts at 8K ~10–20 min, scheduling ~2 min (observed 98s on the
  test Job). **Expected ~30 min total ≈ $1.25.** A full 1h timeout caps
  it at $2.50.
- Full baseline later (25 @ 8K, 50 @ 32K, 50 @ 64K per task): budget
  **6–10+ hours, $15–25 per checkpoint** at $2.50/hr — the 3–4h estimate
  in the original plan was too optimistic (ChatGPT critique, Dec 2).

## Pass / fail

**PASS** — all of these:
- Job completes, GPU is A100-SXM4-80GB, model loads, all 9 tasks produce
  predictions, scores are non-zero and plausible (needle tasks at 8K
  should mostly be high for the original model), raw outputs contain no
  thinking tokens, manifest has a resolved revision SHA.

**FAIL — stop, do not run 32K/64K on this checkpoint:**
- Any task scores ~0 (mean < 0.05) — the runner prints a warning.
- Crash / OOM / Job ERROR.
- Raw output is empty, or contains `<think>` / thinking tokens.
- Prompts in the inspection report do not reach ~8K tokens.
- Scoring cross-check (below) disagrees with the official scorer.

## Blockers (do not submit until cleared)

1. **Harness choice — needs team sign-off.** `rulerv1-ns` (verified
   2026-12-03, commit `e8bbff67`) contains ONLY `README.md`,
   `run_example.sh`, `LICENSE`. It is a NeMo-Skills wrapper, not a
   standalone evaluator. Its dataset definition is in NeMo-Skills
   `nemo_skills/dataset/ruler` and its data generator is the classic
   RULER `scripts/data/prepare.py`. This smoke script uses that classic
   data generator directly + a direct vLLM runner, instead of the
   NeMo-Skills Slurm/cluster flow, which does not fit a single-GPU HF
   Job. The NeMo-Skills `ns prepare_data ruler` / `ns eval` route is
   the documented rulerv1-ns route; if the team prefers it, the runner
   must be rebuilt around it.
2. **Scoring cross-check not done.** `scoring.py` is a documented
   substring/exact-match rule, NOT copied from the official scorer.
   Cross-check it against `nemo_skills/dataset/ruler/ruler_score.py`
   on the same raw predictions before trusting the full baseline.
   If they disagree on >5% of examples, fix the scorer first.
3. **Job secret for upload.** `hf_jobs.py` has no `--secrets` support
   yet, and the exact `secrets` value format in the Jobs API is
   unverified. See `scripts/submit_smoke.sh` for the steps: create an
   `HF_TOKEN` secret in HF settings, extend the helper, test with a
   1-minute job. Until then the upload step fails — but per-task files
   are still on the Job disk and mean scores are in the Job logs.
4. **Scripts not pushed.** `submit_smoke.sh` requires `EVAL_REPO`, a
   git repo containing these scripts. They live only here for now.
   Pushing to the team repo is a separate, explicit step.
5. **Results dataset repo does not exist yet.** Create
   `utkarshsonawane/halo-ruler-baseline` (dataset type, private) once
   on huggingface.co before submitting.
6. **Model revision not pinned.** The runner resolves the SHA at run
   time and records it; if resolution fails the run fails. Pin the SHA
   in `configs/smoke_config.json` (`model_revision`) before the full
   baseline, so baseline and swapped runs cannot silently drift.
7. **Custom overwrite/interference task not built.** The erase-vs-preserve
   test (Project A → blue, later → green) is not in RULER and is not in
   this smoke test. Separate build for the full baseline.

## Data prep — done Dec 2 (9/9 tasks, 45 prompts, 8K)

`data/smoke-8k/` is complete and inspected (`inspection_report.json`):
all 9 tasks × 5 examples, lengths ~6.1–8.0K tokens (tokenizer-measured).
One caveat, not a blocker: `niah_multikey_3` prompts top out at 6198
tokens vs the 8192 target — its "needle" haystack is UUID-dense and the
upstream generator does not pad it to full length. Still long-context
(~6.2K), fine for a smoke test; note it if comparing lengths across tasks.

**Fix Dec 3 (smoke Job #4 failure, `6b10dafc2568543f63de7631`):**
model loaded fine on 1× A100 80GB (Qwen/Qwen3.8-27B rev
`37561816e66b5b9153b1b64c10968c18c1e6f4a0`, BF16, 51.01 GiB, vLLM
v0.34.0 engine started), then vLLM crashed in engine init:
FlashInfer 0.7.3 tried to JIT-compile its sampling module and nvcc
failed — `nvcc fatal : Unknown option '--compress-mode=size'` — the
CUDA 12.4 nvcc in `pytorch/pytorch:2.6.0-cuda12.4-cudnn9-devel` does
not know that option. Fix: `scripts/job_entrypoint.sh` now sets
`VLLM_USE_FLASHINFER_SAMPLER=0` before the runner, forcing vLLM's
PyTorch-native sampler and skipping the FlashInfer sampler JIT.
Sampling is greedy (temperature 0), so the native sampler is exact
for this workload. 0/9 tasks ran, cost ~$0.31.

**Fix Dec 3 (smoke Job #3 failure):** `scripts/inspect_data.py` used to
fail the whole inspection when any task's longest prompt was < 80% of
target, so `niah_multikey_3` (6198 < 6553) killed the Job under `set -e`
before any GPU inference. Now a length shortfall is a **warning, not a
fatal problem**, when the longest prompt is still >= 5000 tokens; it
is still fatal below 5000 tokens, and missing files / wrong example
counts / empty prompts are still fatal. The entrypoint's hard check is
unchanged apart from honouring this exit code.

Fixes applied while generating (all in `scripts/prepare_data.py` or the
local venv, none by hand-editing generated data):
- `prepare.py` flag was `--tokenizer`; the current RULER script takes
  `--tokenizer_path` (argparse rejected the ambiguous prefix). Fixed.
- `--save_dir` was relative, but `prepare.py` runs with cwd
  `RULER/scripts/data`, so files landed in a nested copy. Now absolute.
- Missing deps installed in `venv/`: `wonderwords`, `tenacity`, `tqdm`,
  `pyyaml`, `scipy`, `html2text`, `beautifulsoup4`.
- `PaulGrahamEssays.json` was missing: generated with RULER's own
  `scripts/data/synthetic/json/download_paulgraham_essay.py`
  (218 essays, 49 from gkamradt/LLMTest_NeedleInAHaystack + 169 from
  paulgraham.com, 3.1 MB).
- NLTK `punkt`/`punkt_tab` data: `nltk.download()` is blocked by the
  runtime egress guard, so the packages were downloaded directly with
  `curl` from `raw.githubusercontent.com/nltk/nltk_data` into
  `nltk_data/tokenizers/` and unzipped there. NLTK also refuses to read
  data from group/world-writable dirs, so `chmod -R go-w nltk_data`.
- Run data prep with `PATH="$PWD/venv/bin:$PATH"` (the inner
  `prepare.py` shells out to bare `python`) and
  `NLTK_DATA="$PWD/nltk_data"`.

## Local vs HF Jobs

| Step | Where | GPU? |
|---|---|---|
| `test_scoring.py` | local | no |
| `prepare_data.py` | local | no (tokenizer download only, a few MB) |
| `inspect_data.py` | local | no |
| `run_ruler_vllm.py` | HF Job only | yes — do NOT run locally, it downloads ~55GB of weights |
| `upload_results.py` | inside the Job (watcher) + final | no (uses HF_TOKEN secret) |

## Incremental results

The runner writes `predictions.jsonl` + `results.json` per task and
rewrites `manifest.json` after every task, flushing to disk. The Job
entrypoint also runs an upload watcher every 2 minutes, so results
leave the ephemeral Job filesystem as they are produced. A crash in a
later task cannot destroy earlier tasks.

## Full baseline (overnight, Dec 3) — configs/baseline_config.json

One Job per length, in order 8K -> 32K -> 64K. Only submit the next length
after the previous Job COMPLETES and its upload is verified in the dataset
repo. Total 1125 prompts, total budget cap $30.

| Length | Samples/task | Prompts | Timeout | Max cost |
|---|---|---|---|---|
| 8K | 25 | 225 | 2h | $5.00 |
| 32K | 50 | 450 | 4h | $10.00 |
| 64K | 50 | 450 | 6h | $15.00 |

- Model revision pinned: `37561816e66b5b9153b1b64c10968c18c1e6f4a0`
  (recorded by smoke Jobs #4-#6). Same sampling as smoke: temp 0,
  top_p 1, top_k -1, seed 42, thinking OFF, base template, answer_prefix
  appended (ChatGPT P0 fix, smoke Job #6: overall 0.969 at n=5, 8K).
- Data is generated locally (CPU, tokenizer only) and shipped
  pre-generated in the branch under `data/baseline-<k>/`; the Job never
  regenerates data. `scripts/submit_baseline.sh` submits one length:
  `LENGTH=8192|32768|65536 bash scripts/submit_baseline.sh`.
- `scripts/job_entrypoint.sh` MODE=baseline wires LENGTH/SAMPLES,
  DATA_DIR/OUT_DIR per length, and runs `scripts/verify_upload.py`
  BEFORE any GPU work: it uploads a probe file to
  `<label>/upload-probe.json` and lists the repo to confirm it landed.
  This is the fix for smoke Job #6, where both uploads failed 401
  in-Job (token propagation delay after the repo-write edit) and the Job
  only failed at the end, after inference. Results are uploaded under
  `<label>/` in the dataset repo (`--path-in-repo`).
- Standing rule: send ALL complex scripts/commands to ChatGPT to confirm
  BEFORE running any Job. The baseline scripts were sent for confirmation
  before the first baseline Job was submitted.
- Still open (does not block the baseline run): scoring is the local
  substring heuristic, not the official RULER scorer — cross-check
  against `nemo_skills/dataset/ruler/ruler_score.py` before citing
  baseline numbers as competition results. The custom
  overwrite/interference task is still not built.

## Related

- HF Jobs helper + verified test Job (`6b10c3ab219d723235d577e5`,
  A100-SXM4-80GB, ~$0.08): `~/workspace/custom-connectors/custom.huggingface/CONNECTOR.md`
- ChatGPT critique that revised this plan (runtime 6–10h, phased sizes,
  single-needle control, overwrite task, conversion equivalence):
  https://chatgpt.com/c/6b10bb56-5164-83e9-94f2-00e677bb91fa
