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
# Overwrite-task run (ChatGPT overwrite re-review): the same script,
# with the custom-task settings exported -- the entrypoint reads them:
#   EXPECTED_SHA=<pushed, ChatGPT-reviewed commit hash> \
#   LENGTH=8192 LABEL_OVERRIDE=overwrite-8k-baseline \
#   DATA_LABEL_OVERRIDE=overwrite-8k TASKS=overwrite_1 MAX_NUM_SEQS=1 \
#   bash scripts/submit_baseline.sh
# EXPECTED_SHA is REQUIRED (same fail-closed SHA guard as the GDN-2
# submit script): the Job must run exactly the reviewed commit, never
# whatever the branch HEAD happens to be at submit time.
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
# Custom-task settings (ChatGPT overwrite re-review): empty by default,
# so the 9-task RULER runs are unchanged. When set, the entrypoint
# runs one custom task under the override label (see usage above).
LABEL_OVERRIDE="${LABEL_OVERRIDE:-}"
DATA_LABEL_OVERRIDE="${DATA_LABEL_OVERRIDE:-}"
TASKS="${TASKS:-}"
# Batch concurrency (ChatGPT overwrite re-review): the baseline runner
# defaults to 4 at 8K while the GDN-2 runner hardcodes 1. Overwrite
# runs set MAX_NUM_SEQS=1 so both models run one sequence at a time.
MAX_NUM_SEQS="${MAX_NUM_SEQS:-}"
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

# SHA guard (same fail-closed pattern as submit_gdn2_smoke.sh, ChatGPT
# reviews #12/#13): EXPECTED_SHA is REQUIRED at submit time -- the
# submitter names the pushed, ChatGPT-reviewed commit explicitly. It
# is printed here, embedded in the remote command, and verified inside
# the Job immediately after cloning; a mismatch stops the Job before
# the entrypoint and before any GPU time is spent. Deliberately NOT
# defaulted from git ls-remote: silently resolving the branch HEAD
# would let an unreviewed push slip into a Job.
: "${EXPECTED_SHA:?EXPECTED_SHA is required: pass EXPECTED_SHA=<pushed, ChatGPT-reviewed commit hash> -- the Job must run exactly that commit}"

# The Job name follows the override label when one is set, so an
# overwrite Job is distinguishable from a 9-task RULER Job.
JOB_LABEL="${LABEL_OVERRIDE:-$LABEL}"

echo "Submitting baseline: length=$LENGTH label=$LABEL timeout=$TIMEOUT"
echo "  expected SHA: $EXPECTED_SHA"
echo "  eval repo:   $EVAL_REPO (branch $EVAL_BRANCH)"
echo "  upload repo: $UPLOAD_REPO"
echo "  model rev:   $MODEL_REVISION"
echo "  namespace:   $NAMESPACE"
[ -n "$LABEL_OVERRIDE" ] && echo "  label override: $LABEL_OVERRIDE"
[ -n "$DATA_LABEL_OVERRIDE" ] && echo "  data label override: $DATA_LABEL_OVERRIDE"
[ -n "$TASKS" ] && echo "  tasks: $TASKS"
[ -n "$MAX_NUM_SEQS" ] && echo "  max_num_seqs: $MAX_NUM_SEQS"
echo "This spends HF credits (a100-large, \$2.50/hr, billed per minute)."

# Remote command payload. The EVAL_*/UPLOAD_REPO/MODE/LENGTH values are
# expanded LOCALLY here (they are set by this script), but the git clone
# line must reference $EVAL_BRANCH / $EVAL_REPO REMOTELY, after the
# export line in the same remote command sets them -- so those two
# references are written as \$EVAL_BRANCH / \$EVAL_REPO (backslash-dollar
# survives the local double quotes and becomes a literal $ for the
# remote shell). Same pattern as submit_gdn2_smoke.sh.
CMD="apt-get update -qq && apt-get install -y -qq git; \
export EVAL_REPO='$EVAL_REPO' EVAL_BRANCH='$EVAL_BRANCH' UPLOAD_REPO='$UPLOAD_REPO' MODE='baseline' LENGTH='$LENGTH' MODEL_REVISION='$MODEL_REVISION' LABEL_OVERRIDE='$LABEL_OVERRIDE' DATA_LABEL_OVERRIDE='$DATA_LABEL_OVERRIDE' TASKS='$TASKS' MAX_NUM_SEQS='$MAX_NUM_SEQS'; \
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
  --name "halo-ruler-$JOB_LABEL" \
  -- bash -c "$CMD"

echo ""
echo "Job submitted. Save the Job ID from the JSON above."
echo "Check status with: python3 $HF_JOBS status --namespace $NAMESPACE --job-id <ID>"
echo "Fetch logs with:   python3 $HF_JOBS logs --namespace $NAMESPACE --job-id <ID> --timeout 60"
echo "Results land in HF dataset repo $UPLOAD_REPO under $LABEL/ as they are produced -- IF the upload probe passes."
echo "If the probe fails (expected while the in-Job token cannot be supplied -- see job_entrypoint.sh), the Job runs in LOG-RECOVERY mode: scores + manifest are printed to stdout, recover them from the Job logs."
