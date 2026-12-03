#!/usr/bin/env bash
# Submit the RULER smoke test to HF Jobs. DOES NOT RUN ANYTHING LOCALLY
# except the hf_jobs.py API call. Do NOT run this until:
#   1. The scripts in this folder have been pushed to a git repo
#      (EVAL_REPO below -- the Job container clones them; they are NOT
#      in the container otherwise). The team repo is the intended home;
#      pushing is a separate, explicit step -- this script never pushes.
#   2. The HF dataset repo for results exists (UPLOAD_REPO below,
#      create once on huggingface.co, dataset type, private).
#   3. The data inspection step has been run locally and read by a human
#      (scripts/prepare_data.py + scripts/inspect_data.py).
#
# Usage:
#   EVAL_REPO=https://github.com/WC-Halo-Team-James-and-Raamesh/halo.git \
#   UPLOAD_REPO=utkarshsonawane/halo-ruler-baseline \
#   bash scripts/submit_smoke.sh
#   # Full baseline later: TIMEOUT=8h bash scripts/submit_smoke.sh --baseline
#   # (baseline mode is not wired into job_entrypoint.sh yet -- see README)
#
# Cost: smoke, 1h timeout, a100-large $2.50/hr billed per minute.
#   Expected actual: ~30 min total (incl ~2 min scheduling, ~5-10 min model
#   load) = ~$1.25. If it runs the full hour, $2.50. Never more than the
#   timeout allows.
set -euo pipefail

EVAL_REPO="${EVAL_REPO:?set EVAL_REPO to the git URL containing these scripts}"
EVAL_BRANCH="${EVAL_BRANCH:-evals/utkarsh-ruler-baseline}"
UPLOAD_REPO="${UPLOAD_REPO:?set UPLOAD_REPO to the HF dataset repo id for results}"
NAMESPACE="${NAMESPACE:-utkarshsonawane}"
TIMEOUT="${TIMEOUT:-1h}"   # smoke: 1h. Full baseline later: 6-8h.
MODE="${MODE:-smoke}"
HF_JOBS="$HOME/workspace/custom-connectors/custom.huggingface/bin/hf_jobs.py"

echo "Submitting smoke test: flavor=a100-large timeout=$TIMEOUT mode=$MODE"
echo "  eval repo:   $EVAL_REPO"
echo "  upload repo: $UPLOAD_REPO"
echo "  namespace:   $NAMESPACE"
echo "This spends HF credits (a100-large, \$2.50/hr, billed per minute)."

# The Job command runs job_entrypoint.sh from the cloned eval repo.
#
# Job secret for upload: upload_results.py needs HF_TOKEN inside the Job.
# hf_jobs.py now supports --secrets (verified Dec 3, 2026 with a cpu-basic
# test Job that printed HF_TOKEN_SET: True). The secret value is resolved
# from the registered custom.huggingface credential via a surrogate and
# is never put in chat, a script, or a command argument. The user must
# have created a secret named HF_TOKEN in HF account settings
# (https://huggingface.co/settings/secrets) — or, equivalently, the
# registered credential is used as the secret value. NOTE: the registered
# token has repo.content.read only, no repo write, so the upload may be
# rejected unless the HF_TOKEN secret holds a token with repo write access
# to UPLOAD_REPO.
python3 "$HF_JOBS" run \
  --namespace "$NAMESPACE" \
  --image pytorch/pytorch:2.6.0-cuda12.4-cudnn9-devel \
  --flavor a100-large \
  --timeout "$TIMEOUT" \
  --name halo-ruler-smoke-8k \
  --secrets HF_TOKEN \
  -- bash -c "apt-get update -qq && apt-get install -y -qq git; \
    export EVAL_REPO='$EVAL_REPO' EVAL_BRANCH='$EVAL_BRANCH' UPLOAD_REPO='$UPLOAD_REPO' MODE='$MODE'; \
    git clone --depth 1 --branch \"\$EVAL_BRANCH\" \"\$EVAL_REPO\" /workspace/evals && \
    bash /workspace/evals/white-circle-halo-evals/scripts/job_entrypoint.sh"

echo ""
echo "Job submitted. Save the Job ID from the JSON above."
echo "Check status with: python3 $HF_JOBS status --namespace $NAMESPACE --job-id <ID>"
echo "Fetch logs with:   python3 $HF_JOBS logs --namespace $NAMESPACE --job-id <ID> --timeout 60"
echo "Results also land in HF dataset repo $UPLOAD_REPO as they are produced."
