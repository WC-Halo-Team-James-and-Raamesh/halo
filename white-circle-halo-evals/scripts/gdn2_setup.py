"""Set up Raamesh's patched vLLM + GDN-2 GGUF loader inside an HF Job.

This is the setup half of Raamesh's hf_jobs_vllm.py
(https://huggingface.co/RaameshB/qwen38-27b-gdn2-bf16-gguf/raw/main/hf_jobs_vllm.py,
repo RaameshB/qwen38-27b-gdn2-bf16-gguf, commit eacf9eb, Dec 3 2026),
factored out so the RULER runner can use the same patched engine instead
of only his smoke prompt.

What it does, in order (verbatim logic from his script, constants
imported from his script where possible):
  1. Checks for a BF16-capable NVIDIA GPU with >= 75 GiB.
  2. Downloads validation-nvidia-code/ at CODE_REV and overwrites
     vLLM's models/qwen3_5/nvidia/model.py with qwen3_5_overlay.py,
     but ONLY if the vanilla file's SHA-256 matches
     NVIDIA_SOURCE_HASH (his hash check -- never patch blindly).
  3. pip-installs the loader package (vllm_loader.py etc) with --no-deps.
  4. Downloads the public BF16 GGUF + tokenizer/config at MODEL_REV.
  5. Writes {"model_dir": ..., "gguf_path": ...} to --out, and prints
     it. It does NOT create the LLM engine and does NOT set the offline
     env vars -- the runner (run_ruler_vllm_gdn2.py) sets those itself
     after this step, so snapshot downloads here still work.

Run AFTER vllm==0.34.0 + gguf==0.19.0 + FLA are pip-installed in the
venv (see job_entrypoint_gdn2.sh), because step 2 locates vLLM via
importlib.util.find_spec("vllm").

Usage (inside the Job):
  python3 scripts/gdn2_setup.py --hf-jobs-vllm /tmp/hf_jobs_vllm.py \
      --out /workspace/gdn2_model.json
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

# Pinned revisions (ChatGPT review #6, fix 1): the setup must use EXACTLY
# these revisions. If Raamesh's hf_jobs_vllm.py ever changes MODEL_REV /
# CODE_REV (e.g. a new commit on main), setup FAILS loudly here, before
# any GPU work, instead of silently evaluating a different checkpoint.
# The entrypoint downloads hf_jobs_vllm.py from the commit-pinned URL
# resolve/eacf9eb/... (full commit eacf9ebbe3f53b6d2e50aacdee360e9c3a6ac3e1),
# NOT resolve/main/..., so main cannot move under us.
EXPECTED_MODEL_REV = "5bf45b9c0239d6a7ad470a304f09b9abb5d3fce7"
EXPECTED_CODE_REV = "26e58d9a0d35e527f47298178fb8705d1d6beaf6"
HF_JOBS_VLLM_COMMIT = "eacf9eb"
HF_JOBS_VLLM_COMMIT_FULL = "eacf9ebbe3f53b6d2e50aacdee360e9c3a6ac3e1"


def load_hf_jobs_vllm(path: Path):
    """Import Raamesh's script as a module (its main() is NOT called)."""
    spec = importlib.util.spec_from_file_location("hf_jobs_vllm", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"could not load {path} as a module")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for name in ("REPO", "MODEL_REV", "CODE_REV", "NVIDIA_SOURCE_HASH"):
        if not hasattr(mod, name):
            raise RuntimeError(f"{path} is missing expected constant {name}")
    return mod


def setup_gdn2(hf_jobs_vllm_path: Path) -> dict:
    mod = load_hf_jobs_vllm(hf_jobs_vllm_path)
    print(f"GDN-2 setup: repo={mod.REPO} model_rev={mod.MODEL_REV} "
          f"code_rev={mod.CODE_REV}", flush=True)
    # ChatGPT review #6, fix 1: assert the downloaded script's constants
    # are EXACTLY the pinned revisions reviewed (commit eacf9eb). A
    # changed main must fail here, before any patch/download/GPU work.
    if mod.MODEL_REV != EXPECTED_MODEL_REV:
        raise RuntimeError(
            f"hf_jobs_vllm.py MODEL_REV mismatch: expected "
            f"{EXPECTED_MODEL_REV}, got {mod.MODEL_REV} -- refusing to "
            f"evaluate an unreviewed checkpoint")
    if mod.CODE_REV != EXPECTED_CODE_REV:
        raise RuntimeError(
            f"hf_jobs_vllm.py CODE_REV mismatch: expected "
            f"{EXPECTED_CODE_REV}, got {mod.CODE_REV} -- refusing to "
            f"evaluate with an unreviewed NVIDIA overlay")

    import torch
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("A BF16-capable NVIDIA GPU is required")
    gpu = torch.cuda.get_device_properties(0)
    if gpu.total_memory < 75 * 2**30:
        raise RuntimeError(f"Expected an 80 GB class GPU, got {gpu.name} "
                           f"({gpu.total_memory / 2**30:.1f} GiB)")

    from huggingface_hub import snapshot_download

    # --- patch vLLM (his logic, verbatim) ---
    code = Path(snapshot_download(
        mod.REPO, revision=mod.CODE_REV, token=None,
        allow_patterns=["validation-nvidia-code/*"])) / "validation-nvidia-code"
    target = Path(importlib.util.find_spec("vllm").origin).parent \
        / "models/qwen3_5/nvidia/model.py"
    vanilla = target.read_bytes()
    overlay = (code / "qwen3_5_overlay.py").read_bytes()
    if vanilla != overlay:
        if hashlib.sha256(vanilla).hexdigest() != mod.NVIDIA_SOURCE_HASH:
            raise RuntimeError(
                f"Unexpected vLLM source at {target}; not patching "
                f"(sha256 mismatch vs NVIDIA_SOURCE_HASH)")
        target.write_bytes(overlay)
        print("GDN-2 setup: applied NVIDIA overlay patch to vLLM", flush=True)
    else:
        print("GDN-2 setup: overlay already applied, skipping patch",
              flush=True)

    # --- install the loader package (his logic, verbatim) ---
    with tempfile.TemporaryDirectory() as folder:
        for name in ("__init__.py", "pyproject.toml", "vllm_loader.py",
                     "vllm_layer.py", "read_bf16.py"):
            shutil.copyfile(code / name, Path(folder) / name)
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "--no-deps", folder])

    # --- download the GGUF + tokenizer/config (his logic, verbatim) ---
    print("Downloading public BF16 GGUF and tokenizer", flush=True)
    model = Path(snapshot_download(
        mod.REPO, revision=mod.MODEL_REV, token=None,
        allow_patterns=["*.gguf", "*.json", "*.jinja", "merges.txt",
                        "vocab.json"]))
    gguf_path = model / "Qwen3.8-27B-GDN2-BF16.gguf"
    if not gguf_path.exists():
        raise RuntimeError(f"GGUF not found after download: {gguf_path}")
    print(f"GDN-2 setup: model_dir={model} gguf={gguf_path} "
          f"({gguf_path.stat().st_size / 2**30:.1f} GiB)", flush=True)
    return {"model_dir": str(model), "gguf_path": str(gguf_path),
            "model_rev": mod.MODEL_REV, "code_rev": mod.CODE_REV,
            "hf_jobs_vllm_commit": HF_JOBS_VLLM_COMMIT,
            "hf_jobs_vllm_commit_full": HF_JOBS_VLLM_COMMIT_FULL}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--hf-jobs-vllm", required=True,
                    help="Path to Raamesh's hf_jobs_vllm.py (downloaded in the Job)")
    ap.add_argument("--out", required=True,
                    help="JSON file to write {model_dir, gguf_path, ...} to")
    args = ap.parse_args()
    result = setup_gdn2(Path(args.hf_jobs_vllm))
    Path(args.out).write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
