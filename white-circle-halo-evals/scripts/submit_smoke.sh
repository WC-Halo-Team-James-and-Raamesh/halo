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
# NOTE: full baseline Jobs are submitted with scripts/submit_baseline.sh
# (MODE=baseline, LENGTH, EXPECTED_SHA guard); this script is the
# 8K smoke path only (MODE=smoke, 5 samples/task). The SHA guard and
# custom-task exports below apply here too, so a smoke Job also runs
# exactly the reviewed commit -- TASKS works in smoke mode; the smoke
# entrypoint branch ignores LABEL_OVERRIDE/DATA_LABEL_OVERRIDE.
# EXPECTED_SHA is REQUIRED (same fail-closed SHA guard as the GDN-2
# submit script, ChatGPT reviews #12/#13).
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
# Custom-task settings (ChatGPT overwrite re-review): empty by default.
# TASKS flows through in smoke mode (inspect + runner accept --tasks);
# the smoke entrypoint branch ignores LABEL_OVERRIDE/DATA_LABEL_OVERRIDE.
LABEL_OVERRIDE="${LABEL_OVERRIDE:-}"
DATA_LABEL_OVERRIDE="${DATA_LABEL_OVERRIDE:-}"
TASKS="${TASKS:-}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-}"
HF_JOBS="$HOME/workspace/custom-connectors/custom.huggingface/bin/hf_jobs.py"

# SHA guard (ChatGPT reviews #12/#13): EXPECTED_SHA is REQUIRED --
# the Job must run exactly the reviewed commit, never whatever the
# branch HEAD happens to be at submit time. Deliberately NOT defaulted
# from git ls-remote (see submit_gdn2_smoke.sh for why).
: "${EXPECTED_SHA:?EXPECTED_SHA is required: pass EXPECTED_SHA=<pushed, ChatGPT-reviewed commit hash> -- the Job must run exactly that commit}"

echo "Submitting smoke test: flavor=a100-large timeout=$TIMEOUT mode=$MODE"
echo "  expected SHA: $EXPECTED_SHA"
echo "  eval repo:   $EVAL_REPO"
echo "  upload repo: $UPLOAD_REPO"
echo "  namespace:   $NAMESPACE"
[ -n "$TASKS" ] && echo "  tasks: $TASKS"
[ -n "$MAX_NUM_SEQS" ] && echo "  max_num_seqs: $MAX_NUM_SEQS"
echo "This spends HF credits (a100-large, \$2.50/hr, billed per minute)."

# Remote command payload -- same quoting pattern as
# submit_gdn2_smoke.sh: $EVAL_BRANCH / $EVAL_REPO are referenced
# REMOTELY (backslash-dollar), the SHA check runs right after cloning.
CMD="apt-get update -qq && apt-get install -y -qq git; \
export EVAL_REPO='$EVAL_REPO' EVAL_BRANCH='$EVAL_BRANCH' UPLOAD_REPO='$UPLOAD_REPO' MODE='$MODE' LABEL_OVERRIDE='$LABEL_OVERRIDE' DATA_LABEL_OVERRIDE='$DATA_LABEL_OVERRIDE' TASKS='$TASKS' MAX_NUM_SEQS='$MAX_NUM_SEQS'; \
git clone --depth 1 --branch \"\$EVAL_BRANCH\" \"\$EVAL_REPO\" /workspace/evals && \
HEAD_SHA=\$(git -C /workspace/evals rev-parse HEAD); echo \"CHECKOUT SHA: \$HEAD_SHA\"; [ \"\$HEAD_SHA\" = '$EXPECTED_SHA' ] || { echo \"WRONG CHECKOUT, STOPPING (expected $EXPECTED_SHA)\"; exit 1; }; \
bash /workspace/evals/white-circle-halo-evals/scripts/job_entrypoint.sh"
case "$CMD" in
  *'$EVAL_BRANCH'*'$EVAL_REPO'*)
    echo "Quoting check passed: remote \$EVAL_BRANCH / \$EVAL_REPO references preserved in payload" ;;
  *)
    echo "ERROR: submit payload lost remote variable references (quoting bug) -- aborting before spending credits"
    echo "Payload was: $CMD"
    exit 1 ;;
esac
case "$CMD" in
  *'rev-parse HEAD'*"$EXPECTED_SHA"*)
    echo "SHA guard check passed: checkout verification embedded in payload (expected $EXPECTED_SHA)" ;;
  *)
    echo "ERROR: submit payload lost the SHA guard -- aborting before spending credits"
    echo "Payload was: $CMD"
    exit 1 ;;
esac
echo "Payload: $CMD"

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
  -- bash -c "$CMD"

echo ""
echo "Job submitted. Save the Job ID from the JSON above."
echo "Check status with: python3 $HF_JOBS status --namespace $NAMESPACE --job-id <ID>"
echo "Fetch logs with:   python3 $HF_JOBS logs --namespace $NAMESPACE --job-id <ID> --timeout 60"
echo "Results also land in HF dataset repo $UPLOAD_REPO as they are produced."
