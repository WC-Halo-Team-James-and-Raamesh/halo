"""Verify HF_TOKEN can WRITE to the results dataset repo, before GPU work.

Called by job_entrypoint.sh right after pip install. Uploads a probe file
to <label>/upload-probe.json, then lists the repo to confirm it landed.
Exits non-zero if the upload or the listing check fails, so the Job dies
before any model download.

This is the fix for smoke Job #6, where both uploads failed 401 in-Job
and the Job only failed at the end, after inference had already run.
Root cause found Dec 3: the in-Job HF_TOKEN was the literal surrogate
string, never the real token (see job_entrypoint.sh header note) -- NOT
a permission-propagation delay as first believed.

Usage:
  HF_TOKEN=<secret> UPLOAD_REPO=utkarshsonawane/halo-ruler-baseline \
  LABEL=baseline-8k python3 scripts/verify_upload.py --probe-dir /workspace/probe
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--probe-dir", default="/workspace/probe")
    args = ap.parse_args()

    token = os.environ.get("HF_TOKEN")
    repo = os.environ.get("UPLOAD_REPO")
    label = os.environ.get("LABEL")
    if not token:
        print("ERROR: HF_TOKEN is not set", file=sys.stderr)
        return 1
    if not repo:
        print("ERROR: UPLOAD_REPO is not set", file=sys.stderr)
        return 1
    if not label:
        print("ERROR: LABEL is not set", file=sys.stderr)
        return 1

    from huggingface_hub import HfApi

    api = HfApi(token=token)
    probe_dir = Path(args.probe_dir)
    probe_dir.mkdir(parents=True, exist_ok=True)
    probe_file = probe_dir / "upload-probe.json"
    probe_file.write_text(json.dumps(
        {"job": "upload-probe", "label": label, "ts": time.time()}))
    dest = f"{label}/upload-probe.json"
    print(f"Uploading probe to {repo}:{dest} ...", flush=True)
    api.upload_file(path_or_fileobj=str(probe_file), path_in_repo=dest,
                    repo_id=repo, repo_type="dataset")
    files = api.list_repo_files(repo_id=repo, repo_type="dataset")
    if dest not in files:
        print(f"ERROR: probe {dest} not found in {repo} after upload",
              file=sys.stderr)
        return 1
    print(f"Upload probe verified: {dest} is in {repo}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
