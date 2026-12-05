#!/usr/bin/env bash
# Job entrypoint (GDN-2) -- runs INSIDE an HF Job container. Do not run locally
# (it downloads a 64.6 GB GGUF and runs a 28.3B model on an A100).
#
# Adapted from scripts/job_entrypoint.sh (the Qwen/Qwen3.8-27B baseline).
# Same eval, same data, same sampling/seed/scoring -- only the MODEL
# LOADING differs. The swapped checkpoint is a GGUF that stock vLLM
# cannot load, so the Job first runs Raamesh's patched-vLLM bootstrap
# (see scripts/gdn2_setup.py, adapted from his hf_jobs_vllm.py) and
# then runs scripts/run_ruler_vllm_gdn2.py against the downloaded GGUF.
#
# What it does, in order:
#   1. Prints GPU info (nvidia-smi).
#   2. apt-get git; clones the eval scripts repo (EVAL_REPO).
#   3. Creates a CPU-only venv (/tmp/cpu-venv, WITH pip) and installs
#      the CPU deps (huggingface_hub, transformers, nltk, ...) there,
#      for data inspection + upload probe. The system python on this
#      image enforces PEP 668 -- a bare system `pip install` fails
#      (ChatGPT review #7 Job 6b1204df died in 17s on exactly that).
#      vLLM itself is installed LATER, inside /tmp/vllm-venv, exactly
#      as Raamesh's smoke Job did -- do not install it here.
#   4. Uses the pre-generated, locally validated RULER data shipped in
#      the repo (data/baseline-<k>/), inspects it, STOPS if inspection
#      fails (no GPU time burned on bad data).
#   5. Upload probe (non-fatal): if HF_TOKEN cannot write to
#      UPLOAD_REPO, continue in LOG-RECOVERY mode (scores + manifest
#      printed to stdout, recovered from Job logs). See job_entrypoint.sh
#      header for why in-Job uploads 401 with a surrogate token.
#   6. GDN-2 bootstrap in a venv (--system-site-packages, WITH pip --
#      ChatGPT review #5: --without-pip worked in Raamesh's smoke Job
#      only because the system interpreter happened to expose pip;
#      a normal venv pip is more reliable): pip install vllm==0.34.0
#      gguf==0.19.0 + FLA zip, download hf_jobs_vllm.py from the
#      COMMIT-PINNED URL resolve/eacf9eb/... (ChatGPT review #6, fix 1
#      -- NOT resolve/main/..., so main cannot move under us), run
#      gdn2_setup.py (NVIDIA overlay patch with hash check + loader
#      install + 64.6 GB GGUF download; it asserts the script's
#      MODEL_REV/CODE_REV equal the pinned revisions). Writes
#      /workspace/gdn2_model.json; this entrypoint then asserts its
#      model_rev/code_rev match the pinned revisions too, BEFORE any
#      inference. Both assertions must pass or the Job stops here.
#   7. Runs run_ruler_vllm_gdn2.py task by task, with an upload watcher
#      alongside it (same as the baseline entrypoint). The runner sets
#      HF_HUB_OFFLINE/TRANSFORMERS_OFFLINE ONLY inside its own process
#      (see run_ruler_vllm_gdn2.py) -- this entrypoint NEVER exports
#      them, and the watcher is launched with env -u so it always
#      keeps online Hub access (ChatGPT review #5).
#   8. Final upload (mandatory if the probe passed) or LOG-RECOVERY
#      manifest print.
#
# Differences from the baseline entrypoint -- read before editing:
#   - Image is pytorch/pytorch:2.14.0-cuda13.0-cudnn9-devel (CUDA 13.0,
#     required by Raamesh's setup), NOT 2.6.0-cuda12.4. Set in
#     submit_gdn2_smoke.sh, not here.
#   - NO VLLM_USE_FLASHINFER_SAMPLER=0. The baseline needed it because
#     CUDA 12.4's nvcc choked on FlashInfer 0.7.3's JIT. Raamesh's smoke
#     Job (6b11f354, COMPLETED) ran on the CUDA 13.0 image WITHOUT it
#     and succeeded -- do not re-add it without evidence.
#   - max_num_seqs is 1 at all lengths, enforce_eager, no prefix
#     caching, no chunked prefill (his smoke settings, via the runner).
#   - Labels are gdn2-8k / gdn2-32k / gdn2-64k (NOT baseline-<k>), so
#     swapped results never overwrite baseline results in the dataset
#     repo. Data dirs are still data/baseline-<k>/ (same prompts).
#   - TIMEOUTS: 2h (8K), 4h (32K), 6h (64K) -- fixed per length, same
#     as the baseline. The 8K smoke is the only run authorised now;
#     32K/64K need the 8K smoke to pass first (and 64K may not fit
#     in KV cache -- see run_ruler_vllm_gdn2.py header).
#
# Env (set by submit_gdn2_smoke.sh / HF Job secrets):
#   EVAL_REPO   - git URL of the repo containing these scripts (required)
#   EVAL_BRANCH - default evals/utkarsh-ruler-baseline
#   UPLOAD_REPO - HF dataset repo id, e.g. utkarshsonawane/halo-ruler-baseline
#   HF_TOKEN    - Job secret IF supplied (optional; LOG-RECOVERY if absent/invalid)
#   MODE        - must be "gdn2" (only mode this entrypoint supports)
#   LENGTH      - 8192, 32768, or 65536 (required)
set -euo pipefail

# Offline env vars must NEVER be set in this shell: the runner sets
# HF_HUB_OFFLINE/TRANSFORMERS_OFFLINE only inside its own process,
# and the upload watcher (launched below) needs online Hub access.
# Unset them here in case the Job environment set them, and the watcher
# is additionally launched with env -u as belt-and-braces.
unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE || true

UPLOAD_OK=0
if [ -z "${HF_TOKEN:-}" ]; then
  echo "WARNING: HF_TOKEN is not set -- uploads disabled, LOG-RECOVERY mode (scores + manifest will be printed to stdout)"
else
  echo "HF_TOKEN is set -- will probe upload access before GPU work"
fi

MODE="${MODE:-gdn2}"
if [ "$MODE" != "gdn2" ]; then
  echo "ERROR: this entrypoint only supports MODE=gdn2 (got MODE=$MODE); use job_entrypoint.sh for baseline/smoke"
  exit 1
fi
LENGTH="${LENGTH:?LENGTH must be set for gdn2 mode (8192, 32768, or 65536)}"
case "$LENGTH" in
  8192)  LABEL="gdn2-8k";  SAMPLES=25; TIMEOUT_NOTE="2h";;
  32768) LABEL="gdn2-32k"; SAMPLES=50; TIMEOUT_NOTE="4h";;
  65536) LABEL="gdn2-64k"; SAMPLES=50; TIMEOUT_NOTE="6h";;
  *) echo "ERROR: unsupported LENGTH=$LENGTH for gdn2 mode"; exit 1;;
esac
# SAMPLES is FIXED per length (same as the baseline): no env override.
DATA_LABEL="baseline-8k"
case "$LENGTH" in
  8192)  DATA_LABEL="baseline-8k";;
  32768) DATA_LABEL="baseline-32k";;
  65536) DATA_LABEL="baseline-64k";;
esac
# Overwrite-task runs (see FUTURE_WORK.md): LABEL_OVERRIDE /
# DATA_LABEL_OVERRIDE / TASKS let one Job run a single custom task
# (e.g. LENGTH=8192 LABEL_OVERRIDE=overwrite-8k-gdn2
# DATA_LABEL_OVERRIDE=overwrite-8k TASKS=overwrite_1) without touching
# the LENGTH case. Defaults keep the 9-task RULER runs unchanged.
LABEL="${LABEL_OVERRIDE:-$LABEL}"
DATA_LABEL="${DATA_LABEL_OVERRIDE:-$DATA_LABEL}"
EVAL_DIR="/workspace/evals"
DATA_DIR="/workspace/data/$DATA_LABEL"
OUT_DIR="/workspace/results/$LABEL"
GDN2_MODEL_JSON="/workspace/gdn2_model.json"

nvidia-smi
python3 -c "import torch; print('cuda:', torch.cuda.is_available(), torch.cuda.get_device_name(0))"

# CPU-only deps for data inspection + upload probe, in their own venv.
# ChatGPT review #7 / Job 6b1204df (FAILED in 17s, ~$0.01, before any
# eval ran): the old bare system `pip install` line here is blocked on
# this image -- PEP 668, externally-managed-environment (Python 3.12,
# pytorch/pytorch:2.14.0-cuda13.0-cudnn9-devel). The CUDA 12.4 baseline
# image did not enforce PEP 668, and Raamesh's smoke Job never did a
# system pip install (straight to venv). Fix: install the SAME
# packages into /tmp/cpu-venv (WITH pip) and use its python for
# inspect_data.py, prepare_data.py (fallback), verify_upload.py, and
# the upload watcher. Do NOT use --break-system-packages (overrides
# the OS guard on system Python).
# Fallback: if `python -m venv` WITH pip fails here (ensurepip not
# available in the image -- unproven either way; Raamesh's smoke Job
# used --without-pip), retry --without-pip with --system-site-packages,
# which exposes the system pip exactly as his smoke Job relied on.
# vLLM is installed later, inside /tmp/vllm-venv (step 6) -- do not
# install it here.
CPU_PY="/tmp/cpu-venv/bin/python"
if ! python3 -m venv --system-site-packages /tmp/cpu-venv 2>/dev/null; then
  echo "WARNING: venv WITH pip failed (ensurepip missing?) -- retrying --without-pip, system pip via --system-site-packages (as in Raamesh's smoke Job)"
  rm -rf /tmp/cpu-venv
  python3 -m venv --system-site-packages --without-pip /tmp/cpu-venv
fi
"$CPU_PY" -m pip install -q "transformers==5.22.2" "huggingface_hub>=2.0.0" "jinja2>=3.1.6" "wonderwords" "html2text" "tenacity" "nltk" "datasets" "scipy" "pyyaml" "tqdm" "beautifulsoup4"

if [ ! -d "$EVAL_DIR" ]; then
  git clone --depth 1 "$EVAL_REPO" "$EVAL_DIR"
fi
cd "$EVAL_DIR"
# Record the exact eval-scripts commit in the run manifest (ChatGPT
# review #12): the runner takes it as --eval-commit. Guarded so a
# missing .git never kills the Job under set -e.
EVAL_COMMIT="$(git -C "$EVAL_DIR" rev-parse HEAD 2>/dev/null || echo unknown)"
echo "Eval-scripts commit: $EVAL_COMMIT"
EVALS="$EVAL_DIR/white-circle-halo-evals"
[ -d "$EVALS" ] || EVALS="$EVAL_DIR"

# 0. Early upload probe (non-fatal -- LOG-RECOVERY if it fails).
if [ -n "${HF_TOKEN:-}" ]; then
  if LABEL="$LABEL" "$CPU_PY" "$EVALS/scripts/verify_upload.py" --probe-dir /workspace/probe; then
    UPLOAD_OK=1
    echo "Upload probe passed -- uploads enabled"
  else
    UPLOAD_OK=0
    echo "WARNING: upload probe FAILED -- uploads disabled, LOG-RECOVERY mode: scores + manifest will be printed to stdout and recovered from Job logs; raw prediction files will be lost with the container"
  fi
else
  echo "WARNING: no HF_TOKEN -- uploads disabled, LOG-RECOVERY mode"
fi

# 1. Data + inspection (CPU only, no weights yet). Same prompts as the
#    baseline: pre-generated data shipped in the repo.
if [ -n "$(find "$EVALS/data/$DATA_LABEL" -name test.jsonl -print -quit 2>/dev/null)" ]; then
  echo "Using pre-generated data from $EVALS/data/$DATA_LABEL"
  mkdir -p "$DATA_DIR"
  cp -r "$EVALS/data/$DATA_LABEL/." "$DATA_DIR/"
else
  "$CPU_PY" "$EVALS/scripts/prepare_data.py" --out-dir "$DATA_DIR" --num-samples "$SAMPLES" --max-seq-length "$LENGTH"
fi
# Custom-task sample count (ChatGPT review #22): the 9 RULER tasks ship
# 25 examples at 8K and 50 at 32K/64K, but a custom task (overwrite_1)
# has exactly 25 at every length. When TASKS names a single task whose
# test.jsonl exists in the data dir, SAMPLES comes from its record
# count -- otherwise inspect_data.py --num-samples would demand 50
# records that do not exist and fail the Job before any inference.
# The LENGTH default stays untouched for the 9-task runs, and the
# override is logged loudly. Used consistently afterwards for
# inspection, the runner invocation (--num-samples), and the runner's
# own headroom preflight.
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
"$CPU_PY" "$EVALS/scripts/inspect_data.py" --data-dir "$DATA_DIR" --num-samples "$SAMPLES" --max-seq-length "$LENGTH" ${TASKS:+--tasks "$TASKS"}
# inspect_data.py exits non-zero on problems; set -e stops the job here.

# 2. GDN-2 bootstrap -- Raamesh's smoke-Job commands, then
#    gdn2_setup.py (patch + loader + GGUF download).
#    The venv is --system-site-packages WITH pip (ChatGPT review #5:
#    --without-pip relied on the system interpreter exposing pip).
#    Same ensurepip fallback as the CPU venv above: if WITH-pip
#    creation fails, retry --without-pip (system pip via
#    --system-site-packages). This guards step 6 against the same
#    unproven-ensurepip risk that killed Job 6b1204df at step 3.
#    (Secondary hardening added with the PEP 668 fix -- flagging it
#    explicitly for ChatGPT review #8, not slipping it in silently.)
if ! python3 -m venv --system-site-packages /tmp/vllm-venv 2>/dev/null; then
  echo "WARNING: vllm venv WITH pip failed (ensurepip missing?) -- retrying --without-pip, system pip via --system-site-packages"
  rm -rf /tmp/vllm-venv
  python3 -m venv --system-site-packages --without-pip /tmp/vllm-venv
fi
export PATH="/tmp/vllm-venv/bin:$PATH"
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
python -m pip install "vllm==0.34.0" "gguf==0.19.0"
python -m pip install --no-deps "https://codeload.github.com/fla-org/flash-linear-attention/zip/cb596f052927829cc835413f7a825c7e742b9692"
# ChatGPT review #6, fix 1: commit-pinned download of hf_jobs_vllm.py.
# eacf9eb = the exact version reviewed (full SHA
# eacf9ebbe3f53b6d2e50aacdee360e9c3a6ac3e1; HEAD on this URL returns
# 200). NEVER resolve/main/... -- main is mutable and could change
# MODEL_REV/CODE_REV under us.
HF_JOBS_VLLM_COMMIT="eacf9eb"
python -c "from urllib.request import urlretrieve; urlretrieve(\"https://huggingface.co/RaameshB/qwen38-27b-gdn2-bf16-gguf/resolve/eacf9eb/hf_jobs_vllm.py\", \"/tmp/hf_jobs_vllm.py\")"
python3 "$EVALS/scripts/gdn2_setup.py" --hf-jobs-vllm /tmp/hf_jobs_vllm.py --out "$GDN2_MODEL_JSON"
# gdn2_setup.py prints the JSON too; extract the two paths we need.
MODEL_DIR=$(python3 -c "import json; print(json.load(open('$GDN2_MODEL_JSON'))['model_dir'])")
GGUF_PATH=$(python3 -c "import json; print(json.load(open('$GDN2_MODEL_JSON'))['gguf_path'])")
echo "GDN-2 model ready: MODEL_DIR=$MODEL_DIR GGUF_PATH=$GGUF_PATH"
[ -f "$GGUF_PATH" ] || { echo "ERROR: GGUF missing after setup: $GGUF_PATH"; exit 1; }
# ChatGPT review #6, fix 1 (second assertion, here in the entrypoint):
# gdn2_model.json's revisions must equal the pinned ones. gdn2_setup.py
# already asserted the script's constants; this catches a setup that
# somehow wrote different revisions. Fail BEFORE any inference.
python3 - "$GDN2_MODEL_JSON" <<'PY'
import json, sys
gj = json.load(open(sys.argv[1]))
expected = {"model_rev": "5bf45b9c0239d6a7ad470a304f09b9abb5d3fce7",
            "code_rev": "26e58d9a0d35e527f47298178fb8705d1d6beaf6"}
for key, want in expected.items():
    got = gj.get(key)
    if got != want:
        print(f"ERROR: gdn2_model.json {key} mismatch: expected {want}, "
              f"got {got} -- refusing to evaluate an unreviewed checkpoint",
              file=sys.stderr)
        sys.exit(1)
print(f"Revision assertion passed: model_rev={gj['model_rev']} "
      f"code_rev={gj['code_rev']} "
      f"hf_jobs_vllm_commit={gj.get('hf_jobs_vllm_commit')}")
PY

# 2b. Verify the venv can actually import everything the runner needs
# (ChatGPT review #5, question (e)): torch, transformers, vllm,
# huggingface_hub, and the custom loader package installed by
# gdn2_setup.py. Fail fast here, before any GPU inference time.
# pip check catches version conflicts (e.g. transformers vs vLLM).
# It is diagnostic ONLY, not a gate: pip check exits 1 on ANY
# conflict, and the CUDA 13.0 image's own dependency graph already
# contains one (spin 0.18 requires click<8.4, but vLLM's install
# pulls click 8.5.1 -- see Job 6b121170, which died here in 243s
# even though every import and the loader check had passed).
# That conflict is pre-existing and harmless for inference, so a
# failing pip check must warn and continue, never kill the run
# under set -e. Do NOT pin/downgrade click or spin to silence it.
# Loader module name (ChatGPT review #8 fix): the installed package
# is qwen-gdn2-gguf-vllm 0.1.0, whose importable package is
# vllm_gguf_gdn2 (code/pyproject.toml: packages=["vllm_gguf_gdn2"],
# entry point qwen_gdn2_gguf =
# "vllm_gguf_gdn2.vllm_loader:register"). There is NO top-level
# module named vllm_loader -- the earlier check imported that name
# and failed on Job 6b120893 even though the loader was installed
# correctly. Import the real module and verify vLLM can discover it
# through its vllm.general_plugins entry point, which is how LLM()
# finds the qwen-gdn2-gguf load format.
/tmp/vllm-venv/bin/python - <<'PY'
import sys
import torch, transformers, vllm, huggingface_hub
print("torch:", torch.__version__)
print("transformers:", transformers.__version__)
print("vllm:", vllm.__version__)
print("huggingface_hub:", huggingface_hub.__version__)
try:
    from vllm_gguf_gdn2 import vllm_loader
    print("vllm_gguf_gdn2.vllm_loader: OK", getattr(vllm_loader, "__file__", ""))
    assert callable(getattr(vllm_loader, "register", None)), "vllm_loader.register is not callable"
    from importlib.metadata import entry_points
    eps = entry_points(group="vllm.general_plugins")
    names = [ep.name for ep in eps]
    print("vllm.general_plugins entry points:", names)
    assert "qwen_gdn2_gguf" in names, "qwen_gdn2_gguf entry point not registered with vLLM"
    print("GDN-2 loader plugin: OK (qwen-gdn2-gguf registered)")
except Exception as exc:  # noqa: BLE001
    print(f"ERROR: custom GDN-2 loader (vllm_gguf_gdn2.vllm_loader) cannot be imported/registered: {exc}", file=sys.stderr)
    sys.exit(1)
PY
/tmp/vllm-venv/bin/python -m pip check || echo "WARNING: pip check found dependency conflicts (diagnostic only, continuing -- see comment above)"

# 3. GPU inference, with an upload watcher running alongside it.
#    The venv python (PATH) runs the runner; the watcher uses the
#    CPU venv python explicitly ("$CPU_PY" -- it has huggingface_hub
#    from step 3, and is independent of the vLLM venv). Same pattern
#    as the baseline entrypoint. The watcher is launched with
#    env -u HF_HUB_OFFLINE -u TRANSFORMERS_OFFLINE so it keeps online
#    Hub access even if anything set those vars (the runner sets them
#    only in-process).
python3 "$EVALS/scripts/run_ruler_vllm_gdn2.py" \
  --data-dir "$DATA_DIR" --out-dir "$OUT_DIR" \
  --model-dir "$MODEL_DIR" --gguf-path "$GGUF_PATH" \
  --gdn2-model-json "$GDN2_MODEL_JSON" \
  --hf-jobs-vllm-commit "$HF_JOBS_VLLM_COMMIT" \
  --eval-commit "$EVAL_COMMIT" \
  --max-seq-length "$LENGTH" --num-samples "$SAMPLES" \
  ${TASKS:+--tasks "$TASKS"} &
RUNNER_PID=$!
RUNNER_STATUS=0
while kill -0 "$RUNNER_PID" 2>/dev/null; do
  sleep 120
  if [ "$UPLOAD_OK" = "1" ]; then
    env -u HF_HUB_OFFLINE -u TRANSFORMERS_OFFLINE "$CPU_PY" "$EVALS/scripts/upload_results.py" --repo "$UPLOAD_REPO" --local-dir "$OUT_DIR" --path-in-repo "$LABEL" || echo "WARNING: intermediate upload failed"
  fi
done
wait "$RUNNER_PID" || RUNNER_STATUS=$?

if [ "$UPLOAD_OK" = "1" ]; then
  env -u HF_HUB_OFFLINE -u TRANSFORMERS_OFFLINE "$CPU_PY" "$EVALS/scripts/upload_results.py" --repo "$UPLOAD_REPO" --local-dir "$OUT_DIR" --path-in-repo "$LABEL"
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
