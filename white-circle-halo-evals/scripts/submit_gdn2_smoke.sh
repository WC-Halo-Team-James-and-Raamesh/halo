#!/usr/bin/env bash
# Submit the 8K GDN-2 RULER smoke Job to HF Jobs. DOES NOT RUN ANYTHING
# LOCALLY except the hf_jobs.py API call. Do NOT run until:
#   1. The scripts in this folder have been pushed to the team repo branch
#      (EVAL_BRANCH below) AND ChatGPT has confirmed the scripts (standing
#      rule: send ALL complex scripts/commands to ChatGPT before any Job).
#   2. The baseline data for 8K has been generated locally, inspected,
#      and shipped in the branch under data/baseline-8k/.
#   3. The HF dataset repo for results exists (UPLOAD_REPO below).
#
# NOTE (Dec 3): --secrets is NOT passed here. hf_jobs.py --secrets sends
# the dynamic-credential SURROGATE as the inline secret value, and the
# egress layer only swaps surrogates in the Authorization header, never
# in a JSON body -- the Job receives the literal "hsurr:..." string and
# every in-Job upload 401s. So the entrypoint runs in LOG-RECOVERY mode
# (probe fails fast, scores + manifest printed to stdout and recovered
# from Job logs). The parent runs the Job via the hf CLI with a real
# token instead when that is available (see the hf CLI command in
# chatgpt-gdn2-review.md) -- then uploads work and raw predictions land
# in the dataset repo under gdn2-8k/.
#
# Usage (8K smoke only -- 32K/64K are separate, later, after 8K passes):
#   EVAL_REPO=https://github.com/WC-Halo-Team-James-and-Raamesh/halo.git \
#   UPLOAD_REPO=utkarshsonawane/halo-ruler-baseline \
#   EXPECTED_SHA=<pushed, ChatGPT-reviewed commit hash> \
#   LENGTH=8192 bash scripts/submit_gdn2_smoke.sh
# EXPECTED_SHA is REQUIRED (ChatGPT review #13): the Job must run
# exactly the reviewed commit, never whatever the branch HEAD
# happens to be at submit time.
#
# Timeout / cost (a100-large $2.50/hr, h200 $5.00/hr, billed per minute):
#   8K  25/task, 225 prompts, timeout 2h, max $5.00
#   Expected: ~8 min bootstrap (pip + patch + 64.6 GB GGUF download +
#   load, cf. smoke Job 6b11f354: 465s total for 1 prompt) + ~15-20 min
#   inference (baseline 8K took 18 min) = ~30 min, ~$1.25.
#   64K runs on h200 (see LENGTH case below): expected ~4-4.5h
#   inference (baseline 64K took 2h45m on A100; GDN-2 32K took 2h14m
#   and 64K is ~2.08x the 32K time) + bootstrap = ~$22-25, max $30
#   at the 6h timeout.
set -euo pipefail

EVAL_REPO="${EVAL_REPO:?set EVAL_REPO to the git URL containing these scripts}"
EVAL_BRANCH="${EVAL_BRANCH:-evals/utkarsh-ruler-baseline}"
UPLOAD_REPO="${UPLOAD_REPO:?set UPLOAD_REPO to the HF dataset repo id for results}"
NAMESPACE="${NAMESPACE:-utkarshsonawane}"
LENGTH="${LENGTH:-8192}"
HF_JOBS="$HOME/workspace/custom-connectors/custom.huggingface/bin/hf_jobs.py"

case "$LENGTH" in
  8192)  LABEL="gdn2-8k";  TIMEOUT="2h"; FLAVOR="a100-large";;
  32768) LABEL="gdn2-32k"; TIMEOUT="4h"; FLAVOR="a100-large";;
  65536) LABEL="gdn2-64k"; TIMEOUT="6h"; FLAVOR="h200";;
  *) echo "ERROR: unsupported LENGTH=$LENGTH (8192, 32768, or 65536)"; exit 1;;
esac
# Custom-task settings (ChatGPT overwrite re-review): empty by default,
# so the 9-task RULER runs are unchanged. When set, the entrypoint
# runs one custom task under the override label (e.g. overwrite-8k-gdn2
# / overwrite-8k / overwrite_1). Defaults keep the 9-task runs unchanged.
LABEL_OVERRIDE="${LABEL_OVERRIDE:-}"
DATA_LABEL_OVERRIDE="${DATA_LABEL_OVERRIDE:-}"
TASKS="${TASKS:-}"
LABEL="${LABEL_OVERRIDE:-$LABEL}"
# TIMEOUT and FLAVOR are FIXED per length: no ${TIMEOUT:-...} /
# ${FLAVOR:-...} env override. 64K runs on h200 (1x H200 141 GB,
# $5.00/hr, verified via `hf_jobs.py hardware`): 64K cannot fit on
# 1x A100 80GB -- the warmup transient alone extrapolates to ~27 GiB
# reservation growth, 59.76 + 27 = ~87 GiB > 79.25 GiB device. The
# 4 GiB fixed KV that worked at 32K gives only 78 blocks, below the
# 82 one 64K request needs; the runner defaults to 8 GiB at 65536
# (see run_ruler_vllm_gdn2.py --kv-cache-memory-bytes).

[ -f "$HF_JOBS" ] || { echo "ERROR: hf_jobs.py not found: $HF_JOBS"; exit 1; }

# SHA guard (ChatGPT reviews #12, #13): the Job must run exactly the
# reviewed commit. EXPECTED_SHA is REQUIRED at submit time -- the
# submitter passes EXPECTED_SHA=<the pushed, ChatGPT-reviewed commit
# hash>. It is deliberately NOT defaulted from git ls-remote: silently
# resolving the branch HEAD would let an unreviewed push slip into a
# Job, which is exactly what the guard exists to prevent. (A literal
# hash inside this script can never work either: the script's own hash
# changes with every commit, so a literal could never equal the commit
# that contains it. The mandatory env pin is the mechanism that
# achieves the same guarantee: the submitter names the reviewed commit
# explicitly, it is printed here, embedded in the remote command, and
# verified inside the Job immediately after cloning; a mismatch stops
# the Job before the entrypoint and before any GPU time is spent. The
# Mac-side hf CLI command embeds the literal reviewed SHA instead --
# see chatgpt-gdn2-review-10.md.)
: "${EXPECTED_SHA:?EXPECTED_SHA is required: pass EXPECTED_SHA=<pushed, ChatGPT-reviewed commit hash> -- the Job must run exactly that commit}"

echo "Submitting GDN-2 RULER: length=$LENGTH label=$LABEL timeout=$TIMEOUT flavor=$FLAVOR"
echo "  expected SHA: $EXPECTED_SHA"
echo "  eval repo:   $EVAL_REPO (branch $EVAL_BRANCH)"
echo "  upload repo: $UPLOAD_REPO"
echo "  model:       RaameshB/qwen38-27b-gdn2-bf16-gguf (GGUF, patched vLLM)"
echo "  namespace:   $NAMESPACE"
[ -n "$LABEL_OVERRIDE" ] && echo "  label override: $LABEL_OVERRIDE"
[ -n "$DATA_LABEL_OVERRIDE" ] && echo "  data label override: $DATA_LABEL_OVERRIDE"
[ -n "$TASKS" ] && echo "  tasks: $TASKS"

# Remote command payload. The EVAL_*/UPLOAD_REPO/MODE/LENGTH values are
# expanded LOCALLY here (they are set by this script), but the git clone
# line must reference $EVAL_BRANCH / $EVAL_REPO REMOTELY, after the
# export line in the same remote command sets them -- so those two
# references are written as \$EVAL_BRANCH / \$EVAL_REPO (backslash-dollar
# survives the local double quotes and becomes a literal $ for the
# remote shell). ChatGPT review #5 caught the hf-CLI variant of this
# command expanding them locally (empty, since they were unset there);
# that variant now uses a single-quoted payload instead (see
# chatgpt-gdn2-review-2.md). Verify the references survived before
# submitting: if they were expanded locally to empty, abort.
CMD="apt-get update -qq && apt-get install -y -qq git; \
export EVAL_REPO='$EVAL_REPO' EVAL_BRANCH='$EVAL_BRANCH' UPLOAD_REPO='$UPLOAD_REPO' MODE='gdn2' LENGTH='$LENGTH' LABEL_OVERRIDE='$LABEL_OVERRIDE' DATA_LABEL_OVERRIDE='$DATA_LABEL_OVERRIDE' TASKS='$TASKS'; \
git clone --depth 1 --branch \"\$EVAL_BRANCH\" \"\$EVAL_REPO\" /workspace/evals && \
HEAD_SHA=\$(git -C /workspace/evals rev-parse HEAD); echo \"CHECKOUT SHA: \$HEAD_SHA\"; [ \"\$HEAD_SHA\" = '$EXPECTED_SHA' ] || { echo \"WRONG CHECKOUT, STOPPING (expected $EXPECTED_SHA)\"; exit 1; }; \
bash /workspace/evals/white-circle-halo-evals/scripts/job_entrypoint_gdn2.sh"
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

# Price for the SELECTED flavor (ChatGPT 64K re-review): the cost line
# must print the flavor this Job actually runs on, not a fixed
# a100-large $2.50/hr -- a 64K Job runs on h200 at $5.00/hr.
case "$FLAVOR" in
  a100-large) FLAVOR_PRICE="2.50";;
  h200)       FLAVOR_PRICE="5.00";;
  *) echo "ERROR: no price known for flavor $FLAVOR"; exit 1;;
esac
echo "This spends HF credits ($FLAVOR, \$$FLAVOR_PRICE/hr, billed per minute)."

python3 "$HF_JOBS" run \
  --namespace "$NAMESPACE" \
  --image pytorch/pytorch:2.14.0-cuda13.0-cudnn9-devel \
  --flavor "$FLAVOR" \
  --timeout "$TIMEOUT" \
  --name "halo-ruler-$LABEL" \
  -- bash -c "$CMD"

echo ""
echo "Job submitted. Save the Job ID from the JSON above."
echo "Check status with: python3 $HF_JOBS status --namespace $NAMESPACE --job-id <ID>"
echo "Fetch logs with:   python3 $HF_JOBS logs --namespace $NAMESPACE --job-id <ID> --timeout 60"
echo "Results land in HF dataset repo $UPLOAD_REPO under $LABEL/ as they are produced -- IF the upload probe passes."
echo "If the probe fails, the Job runs in LOG-RECOVERY mode: scores + manifest are printed to stdout, recover them from the Job logs."
