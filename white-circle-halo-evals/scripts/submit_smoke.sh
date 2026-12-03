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
# BLOCKER -- Job secret for upload: upload_results.py needs HF_TOKEN inside
# the Job. hf_jobs.py currently has NO --secrets option, and the exact
# "secrets" value format in the Jobs API (huggingface_hub calls it
# "Secret environment variables of the Job (encrypted)") is UNVERIFIED.
# Before submitting:
#   1. Create a secret named HF_TOKEN in HF account settings
#      (https://huggingface.co/settings/secrets) holding a token with
#      repo write access to UPLOAD_REPO. Never put its value in chat,
#      a script, or a command argument.
#   2. Extend hf_jobs.py run_job() to accept secrets and pass them in
#      the job spec (job_spec["secrets"] = secrets, verified in
#      huggingface_hub 2.5.0 _jobs_api.py), and extend submit_smoke.sh
#      to pass --secrets HF_TOKEN.
#   3. Test with a 1-minute job that only prints whether HF_TOKEN is set
#      (never print the value) before running the smoke test.
# Until then the upload step will fail (HF_TOKEN unset) -- but the
# per-task result files are still written to the Job disk and the
# runner prints each task's mean score to the Job logs, which persist
# via the logs API. Do NOT work around this by pasting the token into
# the job command.
python3 "$HF_JOBS" run \
  --namespace "$NAMESPACE" \
  --image pytorch/pytorch:2.6.0-cuda12.4-cudnn9-devel \
  --flavor a100-large \
  --timeout "$TIMEOUT" \
  --name halo-ruler-smoke-8k \
  -- bash -c "export EVAL_REPO='$EVAL_REPO' UPLOAD_REPO='$UPLOAD_REPO' MODE='$MODE'; \
    git clone --depth 1 \"\$EVAL_REPO\" /workspace/evals && \
    bash /workspace/evals/white-circle-halo-evals/scripts/job_entrypoint.sh"

echo ""
echo "Job submitted. Save the Job ID from the JSON above."
echo "Check status with: python3 $HF_JOBS status --namespace $NAMESPACE --job-id <ID>"
echo "Fetch logs with:   python3 $HF_JOBS logs --namespace $NAMESPACE --job-id <ID> --timeout 60"
echo "Results also land in HF dataset repo $UPLOAD_REPO as they are produced."
