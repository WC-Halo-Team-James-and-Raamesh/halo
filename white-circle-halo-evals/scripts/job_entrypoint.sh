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
#   HF_TOKEN    - Job secret, passed by HF Jobs --secrets. Never in chat/logs.
#   MODE        - "smoke" (8K, 5/task) or "baseline" (LENGTH=8192/32768/65536,
#                 SAMPLES 25 at 8K, 50 at 32K/64K; see configs/baseline_config.json)
#   MODEL_REVISION - exact commit SHA; defaults to the pinned smoke SHA
#                 37561816e66b5b9153b1b64c10968c18c1e6f4a0.
set -euo pipefail

# Fail fast if the Job was submitted without the upload target / token:
# a missing UPLOAD_REPO or HF_TOKEN would otherwise only surface as a
# failed upload after GPU time has been spent.
: "${UPLOAD_REPO:?UPLOAD_REPO must be set}"
: "${HF_TOKEN:?HF_TOKEN must be set}"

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
  DATA_DIR="/workspace/data/$LABEL"
  OUT_DIR="/workspace/results/$LABEL"
else
  LABEL="smoke-8k"
  DATA_DIR="/workspace/data/smoke-8k"
  OUT_DIR="/workspace/results/smoke-8k"
fi

nvidia-smi
python3 -c "import torch; print('cuda:', torch.cuda.is_available(), torch.cuda.get_device_name(0))"

pip install -q "vllm==0.34.0" "transformers>=5.16.1,<5.23.0" "huggingface_hub>=2.0.0" "jinja2>=3.1.6" "wonderwords" "html2text" "tenacity" "nltk" "datasets" "scipy" "pyyaml" "tqdm" "beautifulsoup4"
# Version pins (ChatGPT full-baseline review, commit fa055af): vllm==0.34.0
# is the exact version that ran smoke Job #6 successfully. The smoke
# manifest (which would have recorded the exact transformers version) was
# lost when the Job #6 upload failed, so transformers is pinned to the
# range vllm 0.34.0 itself requires (>=5.16.1,<5.23.0) -- the range the
# smoke run necessarily resolved to on Dec 3 -- not an arbitrary version.
# jinja2>=3.1.6 fixes the smoke warning (base image ships 3.1.5, which
# vLLM's chat-template warmup rejects).

if [ ! -d "$EVAL_DIR" ]; then
  git clone --depth 1 "$EVAL_REPO" "$EVAL_DIR"
fi
cd "$EVAL_DIR"
# The eval scripts live in white-circle-halo-evals/ inside the repo; adjust if the repo layout differs.
EVALS="$EVAL_DIR/white-circle-halo-evals"
[ -d "$EVALS" ] || EVALS="$EVAL_DIR"
# 0. Early upload probe (fix for smoke Job #6): prove HF_TOKEN can WRITE
#    to UPLOAD_REPO before spending any GPU time. verify_upload.py uploads
#    a probe file and lists the repo to confirm it landed; it exits
#    non-zero on failure, and set -e stops the Job here.
LABEL="$LABEL" python3 "$EVALS/scripts/verify_upload.py" --probe-dir /workspace/probe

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
if [ -d "$EVALS/data/$LABEL/niah_single_1" ]; then
  echo "Using pre-generated data from $EVALS/data/$LABEL"
  mkdir -p "$DATA_DIR"
  cp -r "$EVALS/data/$LABEL/." "$DATA_DIR/"
else
  python3 "$EVALS/scripts/prepare_data.py" --out-dir "$DATA_DIR" --num-samples "$SAMPLES" --max-seq-length "$MAXLEN"
fi
python3 "$EVALS/scripts/inspect_data.py" --data-dir "$DATA_DIR" --num-samples "$SAMPLES" --max-seq-length "$MAXLEN"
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
python3 "$EVALS/scripts/run_ruler_vllm.py" \
  --data-dir "$DATA_DIR" --out-dir "$OUT_DIR" \
  --max-seq-length "$MAXLEN" --num-samples "$SAMPLES" \
  ${MODEL_REVISION:+--revision "$MODEL_REVISION"} &
RUNNER_PID=$!
RUNNER_STATUS=0
while kill -0 "$RUNNER_PID" 2>/dev/null; do
  sleep 120
  python3 "$EVALS/scripts/upload_results.py" --repo "$UPLOAD_REPO" --local-dir "$OUT_DIR" --path-in-repo "$LABEL" || echo "WARNING: intermediate upload failed"
done
wait "$RUNNER_PID" || RUNNER_STATUS=$?

python3 "$EVALS/scripts/upload_results.py" --repo "$UPLOAD_REPO" --local-dir "$OUT_DIR" --path-in-repo "$LABEL"
if [ "$RUNNER_STATUS" -ne 0 ]; then
  echo "Runner exited with status $RUNNER_STATUS; results uploaded so far are in $UPLOAD_REPO"
  exit "$RUNNER_STATUS"
fi
echo "DONE ($LABEL). Results uploaded to $UPLOAD_REPO:$LABEL"
