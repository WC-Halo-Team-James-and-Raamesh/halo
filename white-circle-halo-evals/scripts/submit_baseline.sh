#!/usr/bin/env bash
# Submit one full-baseline RULER Job to HF Jobs. DOES NOT RUN ANYTHING
# LOCALLY except the hf_jobs.py API call. Do NOT run until:
#   1. The scripts in this folder have been pushed to the team repo branch
#      (EVAL_BRANCH below) AND ChatGPT has confirmed the scripts (standing
#      rule: send ALL complex scripts/commands to ChatGPT before any Job).
#   2. The baseline data for this LENGTH has been generated locally,
#      inspected, and shipped in the branch under data/baseline-<k>/.
#   3. The HF dataset repo for results exists (UPLOAD_REPO below).
#
# Usage (one Job per length, in order 8K -> 32K -> 64K):
#   EVAL_REPO=https://github.com/WC-Halo-Team-James-and-Raamesh/halo.git \
#   UPLOAD_REPO=utkarshsonawane/halo-ruler-baseline \
#   LENGTH=8192 bash scripts/submit_baseline.sh
#   LENGTH=32768 bash scripts/submit_baseline.sh
#   LENGTH=65536 bash scripts/submit_baseline.sh
#
# Timeouts / costs (a100-large $2.50/hr, billed per minute):
#   8K  25/task, 225 prompts, timeout 2h, max $5.00
#   32K 50/task, 450 prompts, timeout 4h, max $10.00
#   64K 50/task, 450 prompts, timeout 6h, max $15.00
#   Total cap for the night: $30. Never more than the timeout allows.
set -euo pipefail

EVAL_REPO="${EVAL_REPO:?set EVAL_REPO to the git URL containing these scripts}"
EVAL_BRANCH="${EVAL_BRANCH:-evals/utkarsh-ruler-baseline}"
UPLOAD_REPO="${UPLOAD_REPO:?set UPLOAD_REPO to the HF dataset repo id for results}"
NAMESPACE="${NAMESPACE:-utkarshsonawane}"
LENGTH="${LENGTH:?set LENGTH to 8192, 32768, or 65536}"
MODEL_REVISION="${MODEL_REVISION:-37561816e66b5b9153b1b64c10968c18c1e6f4a0}"
HF_JOBS="$HOME/workspace/custom-connectors/custom.huggingface/bin/hf_jobs.py"

case "$LENGTH" in
  8192)  LABEL="baseline-8k";  TIMEOUT="2h";;
  32768) LABEL="baseline-32k"; TIMEOUT="4h";;
  65536) LABEL="baseline-64k"; TIMEOUT="6h";;
  *) echo "ERROR: unsupported LENGTH=$LENGTH (8192, 32768, or 65536)"; exit 1;;
esac
# TIMEOUT is FIXED per length (ChatGPT full-baseline review): no
# ${TIMEOUT:-...} env override, so a stray TIMEOUT cannot silently
# change the Job cap for a length.

[ -f "$HF_JOBS" ] || { echo "ERROR: hf_jobs.py not found: $HF_JOBS"; exit 1; }

echo "Submitting baseline: length=$LENGTH label=$LABEL timeout=$TIMEOUT"
echo "  eval repo:   $EVAL_REPO (branch $EVAL_BRANCH)"
echo "  upload repo: $UPLOAD_REPO"
echo "  model rev:   $MODEL_REVISION"
echo "  namespace:   $NAMESPACE"
echo "This spends HF credits (a100-large, \$2.50/hr, billed per minute)."

# NOTE (Dec 3): --secrets is NOT passed here. hf_jobs.py --secrets used to
# send the dynamic-credential SURROGATE as the inline secret value, but
# the egress layer only swaps surrogates in the Authorization header,
# never in a JSON body -- the Job received the literal "hsurr:..." string
# and every in-Job upload 401'd (smoke #5/#6, baseline 8K). The Jobs API
# takes inline string values only; there is no stored-secret reference.
# So no valid in-Job token can be supplied from this machine, and the
# entrypoint runs in LOG-RECOVERY mode (probe fails fast, scores +
# manifest are printed to stdout and recovered from Job logs).
python3 "$HF_JOBS" run \
  --namespace "$NAMESPACE" \
  --image pytorch/pytorch:2.6.0-cuda12.4-cudnn9-devel \
  --flavor a100-large \
  --timeout "$TIMEOUT" \
  --name "halo-ruler-$LABEL" \
  -- bash -c "apt-get update -qq && apt-get install -y -qq git; \
    export EVAL_REPO='$EVAL_REPO' EVAL_BRANCH='$EVAL_BRANCH' UPLOAD_REPO='$UPLOAD_REPO' MODE='baseline' LENGTH='$LENGTH' MODEL_REVISION='$MODEL_REVISION'; \
    git clone --depth 1 --branch \"\$EVAL_BRANCH\" \"\$EVAL_REPO\" /workspace/evals && \
    bash /workspace/evals/white-circle-halo-evals/scripts/job_entrypoint.sh"

echo ""
echo "Job submitted. Save the Job ID from the JSON above."
echo "Check status with: python3 $HF_JOBS status --namespace $NAMESPACE --job-id <ID>"
echo "Fetch logs with:   python3 $HF_JOBS logs --namespace $NAMESPACE --job-id <ID> --timeout 60"
echo "Results land in HF dataset repo $UPLOAD_REPO under $LABEL/ as they are produced -- IF the upload probe passes."
echo "If the probe fails (expected while the in-Job token cannot be supplied -- see job_entrypoint.sh), the Job runs in LOG-RECOVERY mode: scores + manifest are printed to stdout, recover them from the Job logs."
