"""Upload results incrementally to a Hugging Face dataset repo.

Run after each task finishes (job_entrypoint.sh does this), and once at
the end. Never rely on the ephemeral HF Jobs filesystem: a crash in a
later task must not destroy earlier results.

Usage:
  HF_TOKEN=<secret, passed by the Job, never in chat/logs> \\
  python3 scripts/upload_results.py --repo utkarshsonawane/halo-ruler-baseline \\
      --local-dir results/smoke-8k

The repo must exist first (create it once on huggingface.co, dataset type,
private). Files are uploaded with their relative path, so a later run
overwrites only its own files.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo", required=True, help="HF dataset repo id, e.g. utkarshsonawane/halo-ruler-baseline")
    ap.add_argument("--local-dir", required=True)
    ap.add_argument("--path-in-repo", default="")
    args = ap.parse_args()

    token = os.environ.get("HF_TOKEN")
    if not token:
        print("ERROR: HF_TOKEN is not set. Pass it as a Job secret, never in chat.")
        return 1
    from huggingface_hub import HfApi
    api = HfApi(token=token)
    local = Path(args.local_dir)
    files = [p for p in sorted(local.rglob("*")) if p.is_file()]
    if not files:
        print(f"No files in {local}; nothing to upload.")
        return 0
    for p in files:
        rel = str(p.relative_to(local))
        dest = f"{args.path_in_repo}/{rel}".strip("/") if args.path_in_repo else rel
        api.upload_file(path_or_fileobj=str(p), path_in_repo=dest,
                        repo_id=args.repo, repo_type="dataset")
        print(f"uploaded {rel} -> {args.repo}:{dest}")
    print(f"Done: {len(files)} files uploaded to {args.repo}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
