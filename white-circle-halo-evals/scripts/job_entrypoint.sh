#!/usr/bin/env bash
# Job entrypoint -- runs INSIDE an HF Job container. Do not run locally
# (it downloads ~55GB of model weights via vLLM on first run).
#
# What it does, in order:
#   1. Prints GPU info (nvidia-smi) so the logs prove which GPU ran.
#   2. pip-installs vllm, transformers, huggingface_hub (the base image
#      pytorch/pytorch:2.6.0-cuda12.4-cudnn9-devel does not include them).
#   3. Clones the eval scripts repo (EVAL_REPO, set by submit_smoke.sh;
#      the scripts are NOT in this container otherwise).
#   4. Generates RULER data if not already present in the repo, inspects it,
#      and STOPS if inspection fails (no GPU time burned on bad data).
#   5. Runs the vLLM runner task by task. After EACH task it uploads that
#      task's results to the HF dataset repo (UPLOAD_REPO), so a crash in a
#      later task cannot destroy earlier results.
#   6. Uploads the final manifest at the end.
#
# Env (set by submit_smoke.sh / HF Job secrets):
#   EVAL_REPO   - git URL of the repo containing these scripts (required)
#   UPLOAD_REPO - HF dataset repo id for results, e.g. utkarshsonawane/halo-ruler-baseline
#   HF_TOKEN    - Job secret IF supplied (optional; see the upload note
#                 below -- a surrogate-passed token is NOT valid in-Job).
#   MODE        - "smoke" (8K, 5/task) or "baseline" (LENGTH=8192/32768/65536,
#                 SAMPLES 25 at 8K, 50 at 32K/64K; see configs/baseline_config.json)
#   LABEL_OVERRIDE / DATA_LABEL_OVERRIDE / TASKS - overwrite-task runs
#                 (see the LABEL comment in baseline mode below)
#   MAX_NUM_SEQS - batch concurrency for the runner (default: runner
#                 default, 4 at 8K / 1 at >=32K); overwrite runs set 1
#   MODEL_REVISION - exact commit SHA; defaults to the pinned smoke SHA
#                 37561816e66b5b9153b1b64c10968c18c1e6f4a0.
set -euo pipefail

# Upload availability: HF_TOKEN is OPTIONAL here. Background (Dec 3):
# in-Job uploads have ALWAYS 401'd (smoke #5/#6, baseline 8K) because
# hf_jobs.py --secrets passes the dynamic-credential SURROGATE as the
# inline secret value, and the egress layer only swaps surrogates in
# the Authorization header -- never in a JSON body. The Job therefore
# receives the literal "hsurr:..." string, which is not a valid HF
# token. The HF Jobs API takes secrets as inline string values only;
# there is no stored-secret reference format. So a valid in-Job token
# cannot be supplied from this machine. The probe below detects this:
# if it fails, uploads are skipped and the run continues in
# LOG-RECOVERY mode -- per-task scores + the full manifest are printed
# to stdout and recovered from the Job logs. Raw per-task prediction
# files are lost in that mode. Fixing uploads for real needs the user
# (or the HF web UI, which inlines a stored secret's value) -- see
# CONNECTOR.md.
UPLOAD_OK=0
if [ -z "${HF_TOKEN:-}" ]; then
  echo "WARNING: HF_TOKEN is not set -- uploads disabled, LOG-RECOVERY mode (scores + manifest will be printed to stdout)"
else
  echo "HF_TOKEN is set -- will probe upload access before GPU work"
fi

MODE="${MODE:-smoke}"
MODEL_REVISION="${MODEL_REVISION:-37561816e66b5b9153b1b64c10968c18c1e6f4a0}"
EVAL_DIR="/workspace/evals"
if [ "$MODE" = "baseline" ]; then
  LENGTH="${LENGTH:?LENGTH must be set for baseline mode (8192, 32768, or 65536)}"
  case "$LENGTH" in
    8192)  LABEL="baseline-8k";  SAMPLES=25;;
    32768) LABEL="baseline-32k"; SAMPLES=50;;
    65536) LABEL="baseline-64k"; SAMPLES=50;;
    *) echo "ERROR: unsupported LENGTH=$LENGTH for baseline mode"; exit 1;;
  esac
  # SAMPLES is FIXED per length (ChatGPT full-baseline review): no
  # ${SAMPLES:-...} env override, so a stray SAMPLES in the environment
  # cannot silently change the number of examples per task.
  # Overwrite-task runs (see FUTURE_WORK.md): LABEL_OVERRIDE /
  # DATA_LABEL_OVERRIDE / TASKS let one Job run a single custom task
  # (e.g. LENGTH=8192 LABEL_OVERRIDE=overwrite-8k-baseline
  # DATA_LABEL_OVERRIDE=overwrite-8k TASKS=overwrite_1). Defaults keep
  # the 9-task RULER runs unchanged.
  LABEL="${LABEL_OVERRIDE:-$LABEL}"
  DATA_LABEL="${DATA_LABEL_OVERRIDE:-$LABEL}"
  DATA_DIR="/workspace/data/$DATA_LABEL"
  OUT_DIR="/workspace/results/$LABEL"
else
  LABEL="smoke-8k"
  DATA_LABEL="smoke-8k"
  DATA_DIR="/workspace/data/smoke-8k"
  OUT_DIR="/workspace/results/smoke-8k"
fi

nvidia-smi
python3 -c "import torch; print('cuda:', torch.cuda.is_available(), torch.cuda.get_device_name(0))"

pip install -q "vllm==0.34.0" "transformers==5.22.2" "huggingface_hub>=2.0.0" "jinja2>=3.1.6" "wonderwords" "html2text" "tenacity" "nltk" "datasets" "scipy" "pyyaml" "tqdm" "beautifulsoup4"
# Version pins (ChatGPT full-baseline review, commit fa055af): vllm==0.34.0
# and transformers==5.22.2 are the EXACT versions recorded in the
# successful 8K baseline manifest (Job 6b10fa0f, Dec 3). jinja2>=3.1.6
# fixes the smoke warning (base image ships 3.1.5, which vLLM's
# chat-template warmup rejects).

if [ ! -d "$EVAL_DIR" ]; then
  git clone --depth 1 "$EVAL_REPO" "$EVAL_DIR"
fi
cd "$EVAL_DIR"
# The eval scripts live in white-circle-halo-evals/ inside the repo; adjust if the repo layout differs.
EVALS="$EVAL_DIR/white-circle-halo-evals"
[ -d "$EVALS" ] || EVALS="$EVAL_DIR"
# 0. Early upload probe: prove HF_TOKEN can WRITE to UPLOAD_REPO before
#    spending any GPU time. If the probe fails (expected while the in-Job
#    token is the unswapped surrogate -- see header note), do NOT fail
#    the Job: set UPLOAD_OK=0 and continue in LOG-RECOVERY mode.
if [ -n "${HF_TOKEN:-}" ]; then
  if LABEL="$LABEL" python3 "$EVALS/scripts/verify_upload.py" --probe-dir /workspace/probe; then
    UPLOAD_OK=1
    echo "Upload probe passed -- uploads enabled"
  else
    UPLOAD_OK=0
    echo "WARNING: upload probe FAILED -- uploads disabled, LOG-RECOVERY mode: scores + manifest will be printed to stdout and recovered from Job logs; raw prediction files will be lost with the container"
  fi
else
  echo "WARNING: no HF_TOKEN -- uploads disabled, LOG-RECOVERY mode"
fi

if [ "$MODE" = "smoke" ]; then
  MAXLEN=8192; SAMPLES=5
elif [ "$MODE" = "baseline" ]; then
  MAXLEN="$LENGTH"
  # SAMPLES already set above from LENGTH (25 at 8K, 50 at 32K/64K)
else
  echo "ERROR: unknown MODE=$MODE (expected smoke or baseline)"
  exit 1
fi

# 1. Data generation + inspection (CPU only, tokenizer download only -- no weights yet)
# Prefer the pre-generated, locally validated data shipped in the repo:
# it avoids re-running RULER prepare.py (and its NLTK punkt download) in the Job.
if [ -n "$(find "$EVALS/data/$DATA_LABEL" -name test.jsonl -print -quit 2>/dev/null)" ]; then
  echo "Using pre-generated data from $EVALS/data/$DATA_LABEL"
  mkdir -p "$DATA_DIR"
  cp -r "$EVALS/data/$DATA_LABEL/." "$DATA_DIR/"
else
  python3 "$EVALS/scripts/prepare_data.py" --out-dir "$DATA_DIR" --num-samples "$SAMPLES" --max-seq-length "$MAXLEN"
fi
# Custom-task sample count (ChatGPT review #22): the 9 RULER tasks ship
# 25 examples at 8K and 50 at 32K/64K, but a custom task (overwrite_1)
# has exactly 25 at every length. When TASKS names a single task whose
# test.jsonl exists in the data dir, SAMPLES comes from its record
# count -- otherwise inspect_data.py --num-samples would demand 50
# records that do not exist and fail the Job before any inference.
# The LENGTH default stays untouched for the 9-task runs, and the
# override is logged loudly. Used consistently afterwards for
# inspection, the runner invocation, and (via --num-samples) the
# runner's own headroom preflight.
case "${TASKS:-}" in
  ""|*,*) ;;
  *)
    if [ -f "$DATA_DIR/$TASKS/test.jsonl" ]; then
      CUSTOM_SAMPLES="$(wc -l < "$DATA_DIR/$TASKS/test.jsonl" | tr -d ' ')"
      if [ "$CUSTOM_SAMPLES" -gt 0 ] 2>/dev/null; then
        echo "Custom task $TASKS: SAMPLES overridden $SAMPLES -> $CUSTOM_SAMPLES (records in test.jsonl)"
        SAMPLES="$CUSTOM_SAMPLES"
      fi
    fi
    ;;
esac
python3 "$EVALS/scripts/inspect_data.py" --data-dir "$DATA_DIR" --num-samples "$SAMPLES" --max-seq-length "$MAXLEN" ${TASKS:+--tasks "$TASKS"}
# inspect_data.py exits non-zero on problems; set -e stops the job here, before any GPU inference.

# FlashInfer sampler fix (smoke Job #4, 6b10dafc2568543f63de7631):
# vLLM v0.34.0 + FlashInfer 0.7.3 tried to JIT-compile its sampling module
# at engine init and nvcc failed ("nvcc fatal : Unknown option
# '--compress-mode=size'") — the CUDA 12.4 nvcc in
# pytorch/pytorch:2.6.0-cuda12.4-cudnn9-devel does not know that option.
# VLLM_USE_FLASHINFER_SAMPLER=0 forces vLLM's PyTorch-native sampler and
# skips the FlashInfer sampler JIT entirely. Sampling is greedy
# (temperature 0) here, so the native sampler is exact for this workload.
export VLLM_USE_FLASHINFER_SAMPLER=0

# 2. GPU inference, with an upload watcher running alongside it.
#    The runner writes per-task results to disk as it goes; the watcher
#    uploads the whole output dir every 2 minutes, so a crash in a later
#    task cannot destroy earlier tasks' results (they are already in the
#    HF dataset repo). The final upload below catches the last files.
# MAX_NUM_SEQS (ChatGPT overwrite re-review): the baseline runner
# defaults to 4 at 8K while the GDN-2 runner hardcodes 1 -- overwrite
# runs set MAX_NUM_SEQS=1 so both models run one sequence at a time
# (same batch concurrency, not just same sampling). Unset = the runner
# default (4 at 8K, 1 at >=32K); the 9-task RULER runs are unchanged.
MAX_NUM_SEQS="${MAX_NUM_SEQS:-}"
python3 "$EVALS/scripts/run_ruler_vllm.py" \
  --data-dir "$DATA_DIR" --out-dir "$OUT_DIR" \
  --max-seq-length "$MAXLEN" --num-samples "$SAMPLES" \
  ${MODEL_REVISION:+--revision "$MODEL_REVISION"} \
  ${MAX_NUM_SEQS:+--max-num-seqs "$MAX_NUM_SEQS"} \
  ${TASKS:+--tasks "$TASKS"} &
RUNNER_PID=$!
RUNNER_STATUS=0
while kill -0 "$RUNNER_PID" 2>/dev/null; do
  sleep 120
  if [ "$UPLOAD_OK" = "1" ]; then
    python3 "$EVALS/scripts/upload_results.py" --repo "$UPLOAD_REPO" --local-dir "$OUT_DIR" --path-in-repo "$LABEL" || echo "WARNING: intermediate upload failed"
  fi
done
wait "$RUNNER_PID" || RUNNER_STATUS=$?

if [ "$UPLOAD_OK" = "1" ]; then
  python3 "$EVALS/scripts/upload_results.py" --repo "$UPLOAD_REPO" --local-dir "$OUT_DIR" --path-in-repo "$LABEL"
else
  echo "=== LOG-RECOVERY: uploads disabled, full manifest follows (save the Job logs) ==="
  cat "$OUT_DIR/manifest.json"
  echo "=== END MANIFEST ==="
fi
if [ "$RUNNER_STATUS" -ne 0 ]; then
  echo "Runner exited with status $RUNNER_STATUS; results uploaded so far are in $UPLOAD_REPO"
  exit "$RUNNER_STATUS"
fi
if [ "$UPLOAD_OK" = "1" ]; then
  echo "DONE ($LABEL). Results uploaded to $UPLOAD_REPO:$LABEL"
else
  echo "DONE ($LABEL). LOG-RECOVERY mode: results are in the Job logs only, NOT in $UPLOAD_REPO"
fi
