"""Run RULER on Raamesh's swapped GDN-2 GGUF model with patched vLLM.

Adapted from run_ruler_vllm.py (the Qwen/Qwen3.8-27B baseline runner).
The EVAL inputs are identical to the baseline -- same RULER
data, same prompts (input + answer_prefix, base/completion template,
thinking OFF), same sampling (temperature 0.0, top_p 1.0, top_k -1,
max_tokens niah 128 / vt 30, repetition_penalty 1.0, stop at EOS only),
same seed 42, same local substring scorer (cross-checked against the
official RULER scorer for the baseline). Only the MODEL LOADING differs,
because the swapped checkpoint is a GGUF that stock vLLM cannot load,
and the KV-cache SIZING MODE differs (length-dependent fixed-KV floor,
4 GiB at max_model_len <= 32768, 8 GiB at 65536, reviews #15/#17 -- see
below); the prefill config, prompts, sampling and data are unchanged.

Model loading (from Raamesh's hf_jobs_vllm.py, smoke Job 6b11f354,
COMPLETED Dec 3 2026 -- patched vLLM loads the GGUF and answers
correctly; see configs/gdn2_config.json):
  - Run scripts/gdn2_setup.py FIRST (inside the Job): it applies the
    NVIDIA overlay patch to vLLM 0.34.0, installs the custom loader,
    and downloads the GGUF snapshot. It writes gdn2_model.json with
    {"model_dir": ..., "gguf_path": ...}. Pass those paths here with
    --model-dir / --gguf-path.
  - LLM(model=<snapshot dir>, load_format="qwen-gdn2-gguf",
    model_loader_extra_config={"gguf_path": <gguf>}, dtype="bfloat16",
    enforce_eager=True, distributed_executor_backend="uni",
    max_num_seqs=1, max_model_len=<length>,
    max_num_batched_tokens=<length>, enable_prefix_caching=False,
    enable_chunked_prefill=False, async_scheduling=False,
    mamba_cache_dtype="bfloat16", mamba_ssm_cache_dtype="float32",
    seed=42)
  - gpu_memory_utilization is intentionally NOT passed to LLM()
    (ChatGPT review #12, Fix 2): the 0.9 cap was starving the KV
    cache at 32K. vLLM's own default applies; the requested value is
    recorded as null in the manifest. --gpu-memory-utilization exists
    only as an explicit override (default None = omit). It has NO
    effect when kv_cache_memory_bytes is set (vLLM ignores it).
  - kv_cache_memory_bytes is set with a LENGTH-DEPENDENT floor
    (ChatGPT reviews #15/#17): the 4 GiB (4294967296) default holds
    at max_model_len <= 32768; at 65536 it is raised to 8 GiB
    (8589934592) -- classic KV sizing. Setting it disables the extensible KV cache (vLLM 0.34.0:
    "enabled on CUDA ... unless kv_cache_memory_bytes is set").
    The 4 GiB value was sized against the MEASURED warmup transient
    (13.5 GiB reservation growth at 32K), NOT vLLM's static 14.91
    GiB suggestion -- that value would OOM at the first prefill
    (59.76 + 14.91 + 10.08 > 78.73 GiB free). 4 GiB was chosen over
    5 GiB for ~1 GiB more margin (reserved total 77.26 vs 78.26
    GiB). At 64K the 4 GiB default CANNOT work: it gives 78 blocks
    but one 64K request needs 82 (attention ceil(65536/832)=79 + 3
    GDN groups), so the gate would fail -- 8 GiB gives 157 blocks,
    concurrency 1.91, ~125k tokens. The gate still enforces
    kv_cache_size_tokens >= max_model_len.
  - VLLM_ENABLE_V1_MULTIPROCESSING=0, HF_HUB_OFFLINE=1,
    TRANSFORMERS_OFFLINE=1, TRITON_F32_DEFAULT="ieee" (his smoke
    settings, set before vLLM is imported).

Deviations from the baseline runner, all recorded in the manifest:
  - max_num_seqs is ALWAYS 1 (baseline used 4 at 8K). At temperature 0
    this should not change scores, but it is a deviation -- record it.
  - enforce_eager=True, prefix caching OFF, chunked prefill OFF
    (baseline used vLLM defaults). Again, should not change greedy
    scores, but record it.
  - max_num_batched_tokens = max_model_len (his smoke used 512, which
    cannot fit an 8K prompt with chunked prefill OFF -- see the
    ChatGPT review draft, chatgpt-gdn2-review.md, question (b)).
  - No revision resolution via the HF API: the model is a LOCAL snapshot
    dir, the run is offline, and --gdn2-model-rev is taken verbatim.
    The runner FAILS if the model dir / GGUF path does not exist.
  - gpu_memory_utilization is NOT passed to LLM() (ChatGPT review
    #12, Fix 2 -- the 0.9 cap starved the KV cache at 32K; his smoke
    run did not pass it either). The manifest records the requested
    value as null. It has no effect on this run: kv_cache_memory_bytes
    is set (review #15), which vLLM 0.34.0 documents as ignoring
    gpu_memory_utilization.
  - KV cache is a FIXED size (kv_cache_memory_bytes, ChatGPT
    reviews #15/#17): classic sizing, extensible KV cache
    disabled. Length-dependent floor: 4 GiB at max_model_len <=
    32768, 8 GiB at 65536. This differs from the baseline's
    cache-sizing mode (vLLM default extensible sizing); the prefill
    config, prompts, sampling and data are unchanged, so only the
    sizing mode differs, not the eval. The 4 GiB value is sized
    against the MEASURED warmup transient (13.5 GiB reservation
    growth at 32K), not vLLM's static 14.91 GiB suggestion (which
    would OOM at the first prefill). The runner verifies the engine's
    effective KV capacity at init (see verify_engine_kv: the gate
    reads the group-aware cache_config.kv_cache_size_tokens,
    enforces it is >= max_model_len, and fails closed if it is
    missing; the num_gpu_blocks * block_size product is logged only)
    and fails before any prompt if it is below max_model_len. It also
    enforces enable_extensible_kv_cache is False when that flag is
    exposed (fixed sizing disables it; True would mean a different
    sizing strategy than the reviewed one).

KV-cache risk (measured, not guessed -- 8K/32K Job logs):
  Pool bytes/block is ~54.53 MB (165 blocks x 54,525,952 B = 8.38 GiB
  in the 8K log; 78 blocks at the 32K fixed run). One full-length
  request needs attention ceil(max_model_len/832) + 3 GDN-group blocks:
  43 at 32K (fits in the 78 the 4 GiB fixed cache gives), 82 at 64K
  (does NOT fit in 78 -- the 4 GiB default cannot run 64K). The
  length-dependent floor raises the cache to 8 GiB at 65536: 157
  blocks, concurrency 1.91, ~125k tokens. Worst-case reserved total
  at 64K on H200: 59.76 GiB weights + 8 GiB KV + ~27 GiB warmup
  transient (measured 330,301 B/token scaling, 13.5 GiB at 32K) =
  ~94.76 GiB vs ~140.5 GiB available -- 45.7 GiB margin. On 1x A100
  64K is impossible regardless of KV size: 59.76 + ~27 = ~87 GiB >
  79.25 GiB device. The old ~477 KB/token extrapolation from the
  512-token smoke allocation is superseded by these block counts --
  do not use it. First full-length prefill is the remaining OOM risk:
  the ~27 GiB figure is an extrapolation of an exactly-measured 4x
  scaling, and the fixed-cache path may allocate differently -- monitor
  the Job log for it.

Prompt + generation headroom at 8K (measured locally, Dec 3 2026,
from data/baseline-8k/inspection_report.json, tokenizer counts of
input + answer_prefix as sent to vLLM): longest prompt is vt at
8160 tokens; worst prompt + max_tokens is EXACTLY 8192 (niah_single_2,
niah_single_3, niah_multikey_1: 8064 + 128), i.e. slack is 0 tokens.
Equality fits max_model_len=8192 (vLLM requires prompt + max_tokens
<= max_model_len), but there is no margin: if vLLM's tokenizer
counts even 1 token more than the inspection tokenizer, that prompt
would exceed the limit. Flagged explicitly, not silently assumed.
ChatGPT review #6, fix 2: the runner now RE-MEASURES this in-Job
with the actual snapshot tokenizer (preflight_headroom(), before the
LLM is constructed) and FAILS before inference if any prompt +
generation exceeds max_model_len. The in-Job measurement is the
authoritative one; the numbers above are the local expectation only.

Usage (inside the Job, after gdn2_setup.py):
  python3 scripts/run_ruler_vllm_gdn2.py --data-dir data/baseline-8k \\
      --out-dir results/gdn2-8k --model-dir <snapshot dir> \\
      --gguf-path <snapshot>/Qwen3.8-27B-GDN2-BF16.gguf \\
      --max-seq-length 8192 --num-samples 25
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

# His smoke settings: must be set BEFORE vllm is imported, and ONLY in
# THIS process. These are set here (not exported by the entrypoint)
# so the upload watcher -- a separate process -- never inherits
# HF_HUB_OFFLINE/TRANSFORMERS_OFFLINE and can still reach the Hub.
# Forced assignment (not setdefault): the runner must be offline even
# if the Job environment happened to set these differently.
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ.setdefault("TRITON_F32_DEFAULT", "ieee")

sys.path.insert(0, str(Path(__file__).parent))
from scoring import score_one, subtype_report  # noqa: E402

TASKS = [
    "niah_single_1", "niah_single_2", "niah_single_3",
    "niah_multikey_1", "niah_multikey_2", "niah_multikey_3",
    "niah_multivalue", "niah_multiquery", "vt",
]
MAX_TOKENS = {"niah": 128, "vt": 30, "cwe": 120, "fwe": 50, "qa": 32}

# Pinned from Raamesh's hf_jobs_vllm.py (repo commit eacf9eb, Dec 3 2026).
GDN2_REPO = "RaameshB/qwen38-27b-gdn2-bf16-gguf"
GDN2_MODEL_REV = "5bf45b9c0239d6a7ad470a304f09b9abb5d3fce7"
GDN2_CODE_REV = "26e58d9a0d35e527f47298178fb8705d1d6beaf6"
# Commit-pinned download of hf_jobs_vllm.py (ChatGPT review #6, fix 1):
# the entrypoint downloads resolve/eacf9eb/hf_jobs_vllm.py, NOT
# resolve/main/..., so main cannot move under us. Full SHA:
# eacf9ebbe3f53b6d2e50aacdee360e9c3a6ac3e1 (verified: HEAD on the
# pinned URL returns 200).
HF_JOBS_VLLM_COMMIT = "eacf9eb"
HF_JOBS_VLLM_COMMIT_FULL = "eacf9ebbe3f53b6d2e50aacdee360e9c3a6ac3e1"
BASE_MODEL = "Qwen/Qwen3.8-27B"
BASE_MODEL_REV = "37561816e66b5b9153b1b64c10968c18c1e6f4a0"


def family(task: str) -> str:
    return "vt" if task == "vt" else "niah"


def prompt_text(entry: dict) -> str:
    # Identical to run_ruler_vllm.py -- do not change.
    base = entry.get("input") or entry.get("question") or ""
    answer_prefix = entry.get("answer_prefix", "")
    if not answer_prefix:
        raise ValueError(f"Missing answer_prefix in entry index={entry.get('index')}")
    return base + answer_prefix


def expected(entry: dict):
    return entry.get("outputs") or entry.get("expected_answer") or ""


def load_task_entries(data_dir: Path, task: str, num_samples: int) -> list:
    path = data_dir / task / "test.jsonl"
    entries = [json.loads(line) for line in path.read_text().splitlines()
               if line.strip()]
    return entries[:num_samples]


def preflight_headroom(data_dir: Path, num_samples: int,
                       max_seq_length: int, tokenizer,
                       tasks: list | None = None) -> dict:
    """Authoritative headroom gate (ChatGPT review #6, fix 2).

    Tokenizes EVERY prompt this run will send -- input + answer_prefix,
    exactly as prompt_text() builds it -- with the ACTUAL snapshot
    tokenizer from model_dir (not the default Qwen tokenizer), and
    checks prompt tokens + task max_tokens <= max_seq_length.
    Runs BEFORE the LLM engine is constructed, so a too-long prompt
    fails fast with no GPU time spent. Returns the measured worst case;
    raises SystemExit(2) on any overflow (no silent truncation, no
    lowering of max_tokens).
    """
    worst = None
    per_task = {}
    total = 0
    for task in (tasks or TASKS):
        entries = load_task_entries(data_dir, task, num_samples)
        task_worst = None
        for entry in entries:
            prompt = prompt_text(entry)
            # tokenizer.encode default (add_special_tokens=True) matches
            # vLLM's prompt tokenization path for this tokenizer (Qwen
            # adds no BOS/EOS on encode). len() is the prompt token count
            # vLLM will see, before generation.
            n = len(tokenizer.encode(prompt))
            need = n + MAX_TOKENS[family(task)]
            total += 1
            if task_worst is None or need > task_worst["prompt_plus_gen"]:
                task_worst = {"task": task, "index": entry.get("index"),
                              "prompt_tokens": n, "max_tokens": MAX_TOKENS[family(task)],
                              "prompt_plus_gen": need}
            if worst is None or need > worst["prompt_plus_gen"]:
                worst = dict(task_worst)
        per_task[task] = task_worst
    headroom = max_seq_length - worst["prompt_plus_gen"]
    result = {
        "tokenizer": "snapshot tokenizer from --model-dir (AutoTokenizer, local_files_only)",
        "max_model_len": max_seq_length,
        "num_prompts_checked": total,
        "longest_prompt_tokens": worst["prompt_tokens"],
        "longest_prompt_task": worst["task"],
        "longest_prompt_index": worst["index"],
        "worst_prompt_plus_gen": worst["prompt_plus_gen"],
        "headroom_tokens": headroom,
        "per_task_worst": per_task,
    }
    print("HEADROOM PREFLIGHT:", json.dumps(result, indent=2), flush=True)
    if headroom < 0:
        print(f"ERROR: headroom preflight FAILED: worst prompt "
              f"({worst['task']} index={worst['index']}) is "
              f"{worst['prompt_tokens']} tokens + "
              f"{worst['max_tokens']} generation = "
              f"{worst['prompt_plus_gen']}, which exceeds "
              f"max_model_len={max_seq_length} by {-headroom} tokens. "
              f"Refusing to start inference -- do NOT truncate or lower "
              f"max_tokens silently.", file=sys.stderr)
        raise SystemExit(2)
    return result


def verify_engine_kv(llm, max_seq_length: int,
                     gpu_memory_utilization_requested,
                     kv_cache_memory_bytes_requested) -> dict:
    """Engine-init KV diagnostics + capacity gate (ChatGPT reviews
    #12 Fix 2, #13, #15).

    Runs AFTER LLM() is constructed, BEFORE any prompt is processed.
    Reads what vLLM 0.34.0 exposes on the live engine and verifies:
      - gpu_memory_utilization was not explicitly set (we omitted it;
        the requested value is None unless --gpu-memory-utilization
        was given explicitly),
      - kv_cache_memory_bytes was passed as requested (length-dependent
        floor, reviews #15/#17),
      - enable_extensible_kv_cache is False when the flag is exposed
        (ENFORCED, exit 2, if True -- see Gate 1 below; fixed KV
        sizing disables the extensible cache, so True would mean a
        different sizing strategy than the reviewed one),
      - cache_config.kv_cache_size_tokens -- the GROUP-AWARE KV
        capacity vLLM itself computes -- is >= max_seq_length
        (ENFORCED, exit 2, see Gate 2 below).

    Why kv_cache_size_tokens and not num_gpu_blocks * block_size:
    for hybrid models (48 GDN-2 layers + 16 full-attention layers)
    a request occupies blocks in MULTIPLE KV cache groups, so
    num_gpu_blocks * block_size overstates the capacity a single
    request can actually use. vLLM 0.34.0 says so in its own source
    (vllm/config/cache.py, kv_cache_size_tokens docstring: "Uses
    group-aware capacity since num_gpu_blocks * block_size can be
    wrong for hybrid models where requests occupy multiple KV cache
    groups"), and the 8K run's own log shows the group-aware number
    is the one vLLM reports ("GPU KV cache size: 103,975 tokens").
    kv_cache_size_tokens is set by update_kv_cache_capacity()
    (vllm/v1/core/kv_cache_utils.py, called from
    vllm/v1/engine/core.py during engine init) before LLM()
    returns, so if it is still None here, KV init did not complete
    normally and the run FAILS CLOSED (exit 2, no prompts) instead
    of falling back to the block product. num_gpu_blocks *
    block_size is still computed and logged as a fallback VALUE for
    diagnosis, never as the enforced capacity.

    Diagnostics correction (review #13): the effective utilization
    is logged as cache_config.resolved_gpu_memory_utilization (the
    resolved value -- 1.0 when extensible KV cache is enabled), NOT
    cache_config.gpu_memory_utilization (the raw setting, None when
    omitted, which the old code logged as if it were the effective
    value). With fixed KV sizing (review #15) the extensible cache
    is disabled, so the resolved value is NOT 1.0-by-extensible --
    it is logged as-is, whatever vLLM reports.

    Fixed-path capacity (review #15, verified against the vLLM
    0.34.0 wheel source, not assumed): setting kv_cache_memory_bytes
    settles enable_extensible_kv_cache to False
    (_resolve_extensible_kv_cache, vllm/config/vllm.py: "it sizes the
    KV cache from measured memory, which kv_cache_memory_bytes
    overrides"), and the engine calls update_kv_cache_capacity()
    during init when the cache is NOT extensible
    (vllm/v1/engine/core.py), which populates kv_cache_size_tokens
    before LLM() returns -- so the gate below works unchanged in the
    fixed path, and a None value still means KV init did not
    complete normally.

    ENFORCED (fail, exit 2, before any prompt):
      Gate 0: cache_config itself not introspectable (cannot verify
        anything about the engine's KV sizing).
      Gate 1: enable_extensible_kv_cache exposed and True -- the
        engine is running under a different memory-sizing strategy
        than the reviewed one (length-dependent fixed-KV floor,
        reviews #15/#17). If the flag is not exposed at all (None),
        that is LOGGED ONLY and the run proceeds -- the attribute is
        not guaranteed to exist on every config path.
      Gate 2: kv_cache_size_tokens missing (None) after engine
        init, or below max_seq_length.
    LOGGED-ONLY: kv_cache_memory_bytes, kv_cache_max_concurrency,
    num_gpu_blocks / block_size and their product, and the
    resolved utilization value -- recorded for the manifest and
    the Job log, not gated on.
    Returns the diagnostics dict; raises SystemExit(2) on failure.
    """
    info = {
        "gpu_memory_utilization_requested": gpu_memory_utilization_requested,
        "gpu_memory_utilization_explicitly_set":
            gpu_memory_utilization_requested is not None,
        "kv_cache_memory_bytes_requested": kv_cache_memory_bytes_requested,
        "enable_extensible_kv_cache": None,
        "enable_extensible_kv_cache_source": "not exposed on cache_config",
        "kv_cache_memory_bytes": None,
        "kv_cache_memory_bytes_source": "not exposed on cache_config",
        "kv_cache_size_tokens": None,
        "kv_cache_size_tokens_source": "not exposed on cache_config",
        "kv_cache_max_concurrency": None,
        "num_gpu_blocks": None,
        "block_size": None,
        "block_product_fallback_tokens": None,
        "effective_kv_token_capacity": None,
        "capacity_source": None,
        "required_capacity_tokens": max_seq_length,
    }
    cache_cfg = None
    try:
        cache_cfg = llm.llm_engine.vllm_config.cache_config
    except Exception as exc:  # noqa: BLE001 - cannot verify, fail closed
        info["cache_config_note"] = (
            f"vLLM cache config not introspectable ({exc}); cannot "
            "verify group-aware KV capacity -- failing closed")
        print("GDN-2 ENGINE KV CHECK:", json.dumps(info, indent=2),
              flush=True)
        print("ERROR: vLLM cache config not introspectable -- cannot "
              "verify the engine's KV capacity. Refusing to run "
              "prompts.", file=sys.stderr)
        raise SystemExit(2)
    if cache_cfg is not None:
        info["cache_block_size"] = getattr(cache_cfg, "block_size", None)
        # Diagnostics correction (review #13): resolved value, not the
        # raw setting (which is None when omitted).
        try:
            info["cache_gpu_memory_utilization"] = (
                cache_cfg.resolved_gpu_memory_utilization)
            info["cache_gpu_memory_utilization_source"] = (
                "cache_config.resolved_gpu_memory_utilization")
        except Exception:  # noqa: BLE001 - fall back to the raw setting
            info["cache_gpu_memory_utilization"] = getattr(
                cache_cfg, "gpu_memory_utilization", None)
            info["cache_gpu_memory_utilization_source"] = (
                "raw gpu_memory_utilization (resolved property "
                "unavailable)")
        ext = getattr(cache_cfg, "enable_extensible_kv_cache", None)
        if ext is not None:
            info["enable_extensible_kv_cache"] = ext
            info["enable_extensible_kv_cache_source"] = "cache_config"
        kvm = getattr(cache_cfg, "kv_cache_memory_bytes", None)
        if kvm is not None:
            info["kv_cache_memory_bytes"] = kvm
            info["kv_cache_memory_bytes_source"] = "cache_config"
        kvc = getattr(cache_cfg, "kv_cache_size_tokens", None)
        if kvc is not None:
            info["kv_cache_size_tokens"] = kvc
            info["kv_cache_size_tokens_source"] = (
                "cache_config.kv_cache_size_tokens (group-aware)")
            info["effective_kv_token_capacity"] = kvc
            info["capacity_source"] = (
                "cache_config.kv_cache_size_tokens (group-aware)")
        kvmc = getattr(cache_cfg, "kv_cache_max_concurrency", None)
        if kvmc is not None:
            info["kv_cache_max_concurrency"] = kvmc
        info["num_gpu_blocks"] = getattr(cache_cfg, "num_gpu_blocks", None)
        info["block_size"] = getattr(cache_cfg, "block_size", None)
        # Logged-only fallback value: the block product is computed
        # for diagnosis but NEVER used as the enforced capacity.
        nblocks = info["num_gpu_blocks"]
        bsize = info["block_size"]
        if isinstance(nblocks, int) and isinstance(bsize, int) and bsize > 0:
            info["block_product_fallback_tokens"] = nblocks * bsize
            info["block_product_fallback_note"] = (
                "num_gpu_blocks * block_size, LOGGED ONLY -- can "
                "overstate capacity for hybrid models; never used "
                "as the gate")
    print("GDN-2 ENGINE KV CHECK:", json.dumps(info, indent=2), flush=True)
    # Gate 1: extensible KV cache must be OFF when the flag is exposed
    # (reviews #15/#17: the length-dependent fixed-KV floor disables
    # it). True would mean the engine is sizing from measured memory
    # instead of the reviewed fixed value -- the extensible path that
    # failed twice at 32K with 0 blocks fitting.
    if info["enable_extensible_kv_cache"] is True:
        print("ERROR: enable_extensible_kv_cache is True -- the engine "
              "is running under extensible (measured-memory) sizing, "
              "not the reviewed fixed kv_cache_memory_bytes "
              "(ChatGPT reviews #15/#17). Refusing to run prompts.",
              file=sys.stderr)
        raise SystemExit(2)
    if info["enable_extensible_kv_cache"] is None:
        print("WARNING: enable_extensible_kv_cache not exposed on "
              "cache_config -- cannot confirm the memory-sizing "
              "strategy; proceeding, with the flag state recorded "
              "as unexposed in the manifest.", flush=True)
    # Gate 2: group-aware capacity must be present and sufficient.
    # Fail closed when it is missing -- do NOT fall back to the block
    # product (see docstring).
    cap = info["kv_cache_size_tokens"]
    if cap is None:
        print("ERROR: cache_config.kv_cache_size_tokens is None after "
              "engine init -- vLLM did not report a group-aware KV "
              "capacity (KV init did not complete normally). Failing "
              "closed: refusing to run prompts rather than trusting "
              "num_gpu_blocks * block_size.", file=sys.stderr)
        raise SystemExit(2)
    if cap < max_seq_length:
        print(f"ERROR: group-aware KV token capacity {cap} is below "
              f"max_model_len={max_seq_length} -- the engine cannot hold "
              "a full-length prompt. Refusing to run prompts (no "
              "truncation, no context change).", file=sys.stderr)
        raise SystemExit(2)
    nblocks = info["num_gpu_blocks"]
    if isinstance(nblocks, int) and nblocks <= 0:
        print("ERROR: vLLM reports a non-positive number of KV cache "
              f"blocks ({nblocks}) -- refusing to run prompts.",
              file=sys.stderr)
        raise SystemExit(2)
    return info


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--model-dir", required=True,
                    help="Local snapshot dir of RaameshB/qwen38-27b-gdn2-bf16-gguf "
                         "(from gdn2_setup.py). Contains config/tokenizer; "
                         "weights live in the GGUF, passed via --gguf-path.")
    ap.add_argument("--gguf-path", required=True,
                    help="Path to Qwen3.8-27B-GDN2-BF16.gguf inside --model-dir.")
    ap.add_argument("--gdn2-model-rev", default=GDN2_MODEL_REV,
                    help="Snapshot revision of the GGUF repo (taken verbatim, "
                         "no HF API resolution -- the run is offline). "
                         "Must equal the pinned GDN2_MODEL_REV or the run "
                         "fails before inference (ChatGPT review #6).")
    ap.add_argument("--gdn2-code-rev", default=GDN2_CODE_REV)
    ap.add_argument("--hf-jobs-vllm-commit", default=HF_JOBS_VLLM_COMMIT,
                    help="Commit of Raamesh's hf_jobs_vllm.py the entrypoint "
                         "downloaded (pinned, not main). Must equal the "
                         "pinned HF_JOBS_VLLM_COMMIT or the run fails.")
    ap.add_argument("--gdn2-model-json", default=None,
                    help="Path to gdn2_model.json written by gdn2_setup.py. "
                         "If given, its model_rev/code_rev are asserted "
                         "equal to the pinned revisions before inference.")
    ap.add_argument("--max-seq-length", type=int, default=8192)
    ap.add_argument("--num-samples", type=int, default=25)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--gpu-memory-utilization", type=float, default=None,
                    help="Explicit override only. Default None = OMIT the "
                         "argument to LLM() entirely (ChatGPT review #12, "
                         "Fix 2: the 0.9 cap starved the KV cache at 32K). "
                         "vLLM's own default applies; the requested value "
                         "is recorded as null in the manifest. Has NO "
                         "effect when --kv-cache-memory-bytes is set: "
                         "vLLM documents that kv_cache_memory_bytes "
                         "ignores gpu_memory_utilization.")
    ap.add_argument("--kv-cache-memory-bytes", type=int, default=4294967296,
                    help="Fixed KV cache size in bytes, passed to LLM() "
                         "as kv_cache_memory_bytes (ChatGPT reviews "
                         "#15/#17: length-dependent floor -- 4 GiB at "
                         "max_model_len <= 32768, raised to 8 GiB at "
                         "65536 because 4 GiB gives only 78 blocks but "
                         "one 64K request needs 82; an explicit larger "
                         "value is respected, a smaller one is raised to "
                         "the floor). Setting it disables the extensible "
                         "KV cache. The 4 GiB default was sized against "
                         "the MEASURED warmup transient (13.5 GiB "
                         "reservation growth at 32K), not vLLM's static "
                         "14.91 GiB suggestion (which would OOM at the "
                         "first prefill).")
    ap.add_argument("--eval-commit", default=None,
                    help="Git commit of the eval scripts being run "
                         "(the entrypoint passes git rev-parse HEAD of the "
                         "cloned repo). Recorded in the manifest so a run "
                         "can be traced to the exact reviewed scripts; "
                         "None = not provided (manifest records null).")
    ap.add_argument("--tasks", default=None,
                    help="Comma-separated task subset (default: all 9 RULER "
                         "tasks). A name outside TASKS is allowed only if "
                         "its test.jsonl exists under --data-dir -- used for "
                         "the custom overwrite_1 task.")
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    if args.tasks:
        tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
        unknown = [t for t in tasks
                   if t not in TASKS and not (data_dir / t / "test.jsonl").exists()]
        if unknown:
            print(f"ERROR: unknown task(s): {unknown}", file=sys.stderr)
            return 2
    else:
        tasks = list(TASKS)
    out_dir = Path(args.out_dir)
    model_dir = Path(args.model_dir)
    gguf_path = Path(args.gguf_path)
    # Fail loudly BEFORE importing vLLM / downloading anything.
    if not model_dir.is_dir():
        print(f"ERROR: model dir does not exist: {model_dir}", file=sys.stderr)
        return 2
    if not gguf_path.is_file():
        print(f"ERROR: GGUF not found: {gguf_path}", file=sys.stderr)
        return 2
    if not (model_dir / "config.json").exists():
        print(f"ERROR: no config.json in model dir: {model_dir}", file=sys.stderr)
        return 2
    # ChatGPT review #6, fix 1: assert the revisions are EXACTLY the
    # pinned ones, before any GPU work. A changed main / a stale or
    # wrong gdn2_model.json must fail here, not silently evaluate a
    # different checkpoint.
    if args.gdn2_model_rev != GDN2_MODEL_REV:
        print(f"ERROR: --gdn2-model-rev mismatch: expected "
              f"{GDN2_MODEL_REV}, got {args.gdn2_model_rev}", file=sys.stderr)
        return 2
    if args.gdn2_code_rev != GDN2_CODE_REV:
        print(f"ERROR: --gdn2-code-rev mismatch: expected "
              f"{GDN2_CODE_REV}, got {args.gdn2_code_rev}", file=sys.stderr)
        return 2
    if args.hf_jobs_vllm_commit != HF_JOBS_VLLM_COMMIT:
        print(f"ERROR: --hf-jobs-vllm-commit mismatch: expected "
              f"{HF_JOBS_VLLM_COMMIT}, got {args.hf_jobs_vllm_commit}",
              file=sys.stderr)
        return 2
    # Length-dependent fixed-KV floor (ChatGPT review #17): the 4 GiB
    # default gives 78 blocks, but one 64K request needs 82
    # (attention ceil(65536/832)=79 + 3 GDN groups), so at 64K the
    # size is raised to 8 GiB (157 blocks, concurrency 1.91,
    # ~125k tokens) unless an explicit larger value was given. An
    # explicit value above the floor is always respected; a smaller
    # one is raised to the floor, not silently run under it.
    if args.max_seq_length >= 65536:
        args.kv_cache_memory_bytes = max(args.kv_cache_memory_bytes,
                                         8589934592)
    if args.gdn2_model_json:
        try:
            gj = json.loads(Path(args.gdn2_model_json).read_text())
        except Exception as exc:  # noqa: BLE001
            print(f"ERROR: cannot read --gdn2-model-json "
                  f"{args.gdn2_model_json}: {exc}", file=sys.stderr)
            return 2
        for key, expected_rev in (("model_rev", GDN2_MODEL_REV),
                                  ("code_rev", GDN2_CODE_REV)):
            if gj.get(key) != expected_rev:
                print(f"ERROR: gdn2_model.json {key} mismatch: expected "
                      f"{expected_rev}, got {gj.get(key)} -- the setup "
                      f"downloaded a different checkpoint than reviewed",
                      file=sys.stderr)
                return 2
    out_dir.mkdir(parents=True, exist_ok=True)

    # --- manifest inputs, resolved before any GPU work ---
    import transformers
    import vllm
    data_manifest = {}
    dm_path = data_dir / "data_manifest.json"
    if dm_path.exists():
        data_manifest = json.loads(dm_path.read_text())
    dataset_revision = hashlib.sha256(
        json.dumps(data_manifest, sort_keys=True).encode()).hexdigest()[:16]
    # MTP: read from the local snapshot config (offline -- no HF API).
    try:
        model_cfg = json.loads((model_dir / "config.json").read_text())
        mtp = model_cfg.get("mtp_enabled", "not present in config")
    except Exception as exc:  # noqa: BLE001
        mtp = f"unknown ({exc})"

    manifest: dict = {
        "model": GDN2_REPO,
        "revision": args.gdn2_model_rev,
        "code_rev": args.gdn2_code_rev,
        "hf_jobs_vllm_commit": args.hf_jobs_vllm_commit,
        "hf_jobs_vllm_commit_full": HF_JOBS_VLLM_COMMIT_FULL,
        "hf_jobs_vllm_url": ("https://huggingface.co/RaameshB/"
                             "qwen38-27b-gdn2-bf16-gguf/resolve/"
                             f"{HF_JOBS_VLLM_COMMIT}/hf_jobs_vllm.py"),
        "base_model": BASE_MODEL,
        "base_model_revision": BASE_MODEL_REV,
        "eval_commit": args.eval_commit,
        "eval_commit_note": ("git rev-parse HEAD of the cloned eval repo, "
                             "passed by the entrypoint; null if not provided"),
        "precision": "bfloat16",
        "thinking": False,
        "temperature": 0.0,
        "top_p": 1.0,
        "top_k": -1,
        "max_tokens": MAX_TOKENS,
        "repetition_penalty": 1.0,
        "stop": "EOS only",
        "seed": args.seed,
        "dataset_revision": dataset_revision,
        "data_manifest": data_manifest,
        "context_length": args.max_seq_length,
        "num_samples": args.num_samples,
        "transformers_version": transformers.__version__,
        "vllm_version": vllm.__version__,
        "chat_template": "none - base/completion template",
        "mtp_enabled": mtp,
        "load_format": "qwen-gdn2-gguf",
        "gguf_path": str(gguf_path),
        "vllm": {
            "dtype": "bfloat16",
            "max_model_len": args.max_seq_length,
            "max_num_batched_tokens": args.max_seq_length,
            "gpu_memory_utilization": args.gpu_memory_utilization,
            "gpu_memory_utilization_note": (
                "null = NOT passed to LLM(). Has no effect on this run: "
                "kv_cache_memory_bytes is set, and vLLM 0.34.0 "
                "documents that kv_cache_memory_bytes ignores "
                "gpu_memory_utilization. The engine's effective "
                "(resolved) value is in "
                "engine_init.cache_gpu_memory_utilization."),
            "kv_cache_memory_bytes": args.kv_cache_memory_bytes,
            "kv_cache_memory_bytes_note": (
                "FIXED classic KV sizing (ChatGPT reviews #15/#17): "
                "length-dependent floor, 4 GiB at max_model_len <= "
                "32768, 8 GiB at 65536. Setting it disables the "
                "extensible KV cache. Sized against the MEASURED "
                "warmup transient (13.5 GiB reservation growth at "
                "32K; ~27 GiB extrapolated at 64K), not vLLM's "
                "static 14.91 GiB suggestion (which would OOM at the "
                "first prefill). The cache-sizing MODE differs from "
                "the baseline (vLLM default extensible sizing); the "
                "prefill config, prompts, sampling and data are "
                "unchanged. First full-length prefill is the "
                "remaining OOM risk: the 13.5 GiB figure was measured "
                "on the extensible warmup path, and the fixed-cache "
                "path may allocate differently -- monitor the Job "
                "log for it."),
            "max_num_seqs": 1,
            "enforce_eager": True,
            "distributed_executor_backend": "uni",
            "enable_prefix_caching": False,
            "enable_chunked_prefill": False,
            "async_scheduling": False,
            "mamba_cache_dtype": "bfloat16",
            "mamba_ssm_cache_dtype": "float32",
            "v1_multiprocessing": False,
        },
        "deviations_from_baseline": [
            "max_num_seqs is 1 at all lengths (baseline used 4 at 8K); "
            "should not change greedy scores at temperature 0.",
            "enforce_eager=True, prefix caching OFF, chunked prefill OFF "
            "(baseline used vLLM defaults); should not change greedy scores.",
            "max_num_batched_tokens = max_model_len (smoke used 512; "
            "512 cannot fit an 8K prompt with chunked prefill OFF).",
            "Model is a local GGUF snapshot, not an HF safetensors repo; "
            "revision is taken verbatim, no HF API resolution (offline run).",
            "gpu_memory_utilization is NOT passed to LLM() (ChatGPT "
            "review #12, Fix 2): the 0.9 cap starved the KV cache at "
            "32K. Requested value is null in this manifest; it has "
            "no effect here because kv_cache_memory_bytes is set, "
            "which vLLM 0.34.0 documents as ignoring "
            "gpu_memory_utilization.",
            f"KV cache is a FIXED size (kv_cache_memory_bytes="
            f"{args.kv_cache_memory_bytes}, ChatGPT reviews #15/#17): "
            "length-dependent floor, 4 GiB at max_model_len <= 32768, "
            "8 GiB at 65536. At this run's max_model_len="
            f"{args.max_seq_length} the effective size is "
            f"{args.kv_cache_memory_bytes / 1024 ** 3:g} GiB. Classic "
            "sizing, extensible KV cache disabled. The cache-sizing "
            "MODE differs from the baseline (vLLM default extensible "
            "sizing); the prefill config, prompts, sampling and data "
            "are unchanged, so only the sizing mode differs, not the "
            "eval. The 4 GiB default is sized against the MEASURED "
            "warmup transient (13.5 GiB reservation growth at 32K), "
            "not vLLM's static 14.91 GiB suggestion (which would OOM "
            "at the first prefill). The engine's effective KV "
            "capacity (group-aware kv_cache_size_tokens) is verified "
            "at init (see engine_init) and the run fails before any "
            "prompt if it is below max_model_len.",
            "HF_HUB_OFFLINE/TRANSFORMERS_OFFLINE are set ONLY inside this "
            "runner process (never exported by the entrypoint), so the "
            "upload watcher keeps online Hub access.",
        ],
        "tasks": {},
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))

    # --- headroom preflight (ChatGPT review #6, fix 2) ---
    # Tokenize every prompt with the ACTUAL snapshot tokenizer, BEFORE
    # the LLM engine is constructed. Fails (exit 2) if any prompt +
    # generation exceeds max_model_len. This is the authoritative gate:
    # inspect_data.py in the entrypoint is only a data sanity check.
    from transformers import AutoTokenizer
    try:
        snapshot_tokenizer = AutoTokenizer.from_pretrained(
            str(model_dir), local_files_only=True)
    except Exception as exc:  # noqa: BLE001
        print(f"ERROR: cannot load snapshot tokenizer from {model_dir}: "
              f"{exc}", file=sys.stderr)
        return 2
    manifest["preflight_headroom"] = preflight_headroom(
        data_dir, args.num_samples, args.max_seq_length, snapshot_tokenizer,
        tasks=tasks)
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))

    # --- load model (weights are the already-downloaded GGUF) ---
    from vllm import LLM, SamplingParams
    # ChatGPT review #12, Fix 2: gpu_memory_utilization is NOT passed
    # unless --gpu-memory-utilization was given explicitly. (It has
    # no effect here anyway: review #15 sets kv_cache_memory_bytes,
    # which vLLM documents as ignoring gpu_memory_utilization.)
    # ChatGPT reviews #15/#17: kv_cache_memory_bytes IS passed
    # (length-dependent floor: 4 GiB at <= 32K, 8 GiB at 64K) --
    # setting it disables the extensible cache and ignores
    # gpu_memory_utilization, so the two sizing strategies are never
    # combined.
    llm_kwargs = dict(
        model=str(model_dir),
        load_format="qwen-gdn2-gguf",
        model_loader_extra_config={"gguf_path": str(gguf_path)},
        dtype="bfloat16", enforce_eager=True,
        distributed_executor_backend="uni",
        max_num_seqs=1, max_model_len=args.max_seq_length,
        max_num_batched_tokens=args.max_seq_length,
        enable_prefix_caching=False, enable_chunked_prefill=False,
        async_scheduling=False, mamba_cache_dtype="bfloat16",
        mamba_ssm_cache_dtype="float32",
        kv_cache_memory_bytes=args.kv_cache_memory_bytes,
        seed=args.seed)
    if args.gpu_memory_utilization is not None:
        llm_kwargs["gpu_memory_utilization"] = args.gpu_memory_utilization
    llm = LLM(**llm_kwargs)
    manifest["gpu"] = "see job logs (nvidia-smi)"
    # --- log effective engine config + verify KV capacity ---
    # (ChatGPT review #5: log it; review #12, Fix 2: verify it.)
    # Mamba dtypes are the ones passed to LLM() above; the actual KV
    # capacity is reported by vLLM itself at init ("Available KV cache
    # memory" / "GPU KV cache size" log lines) and verified here
    # against max_model_len -- the run FAILS before any prompt if the
    # engine cannot hold a full-length prompt.
    engine_info = {
        "mamba_cache_dtype": "bfloat16",
        "mamba_ssm_cache_dtype": "float32",
        "gpu_memory_utilization_requested": args.gpu_memory_utilization,
        "max_model_len": args.max_seq_length,
        "kv_cache_note": "see vLLM init log lines 'Available KV cache "
                         "memory' and 'GPU KV cache size' above for the "
                         "actual capacity this run got",
    }
    engine_info.update(verify_engine_kv(llm, args.max_seq_length,
                                        args.gpu_memory_utilization,
                                        args.kv_cache_memory_bytes))
    print("GDN-2 ENGINE INIT:", json.dumps(engine_info), flush=True)
    manifest["engine_init"] = engine_info
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))

    # --- run task by task, writing + flushing after each one ---
    # Identical to run_ruler_vllm.py from here down.
    for task in tasks:
        t0 = time.time()
        path = data_dir / task / "test.jsonl"
        entries = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        entries = entries[: args.num_samples]
        prompts = [prompt_text(e) for e in entries]
        params = SamplingParams(
            temperature=0.0, top_p=1.0, top_k=-1,
            max_tokens=MAX_TOKENS[family(task)],
            repetition_penalty=1.0, seed=args.seed,
        )
        outputs = llm.generate(prompts, params)
        # Diagnostic: first example of every task, tail only (ChatGPT
        # review #5, question (f)). If scores come back ~0, these lines
        # show whether the prompt, tokenizer, or generation is at fault
        # before blaming the model.
        if entries and outputs:
            first = outputs[0]
            first_text = first.outputs[0].text if first.outputs else ""
            first_ids = getattr(first, "prompt_token_ids", None)
            print("DIAGNOSTIC first example:", json.dumps({
                "task": task,
                "prompt_tail": prompts[0][-500:],
                "prompt_tokens": len(first_ids) if first_ids is not None else None,
                "expected": expected(entries[0]),
                "generated": first_text,
                "finish_reason": first.outputs[0].finish_reason if first.outputs else None,
            }, indent=2), flush=True)
        task_dir = out_dir / task
        task_dir.mkdir(parents=True, exist_ok=True)
        scored = []
        with open(task_dir / "predictions.jsonl", "w") as f:
            for entry, out in zip(entries, outputs):
                text = out.outputs[0].text if out.outputs else ""
                record = {
                    "index": entry.get("index"),
                    "input": prompt_text(entry),
                    "expected_answer": expected(entry),
                    "actual_answer": text,
                    "parsed_answer": text.strip(),
                    "score": score_one(text, expected(entry)),
                    "finish_reason": out.outputs[0].finish_reason if out.outputs else None,
                    "num_tokens_generated": len(out.outputs[0].token_ids) if out.outputs else 0,
                }
                # Subtype metadata (overwrite task only -- ChatGPT
                # overwrite re-review): kept in the record so the
                # subtype split is reproducible from predictions.jsonl
                # alone. RULER entries have no subtype key, so their
                # records are unchanged.
                if "subtype" in entry:
                    record["subtype"] = entry.get("subtype")
                    record["early_color"] = entry.get("early_color")
                    record["later_color"] = entry.get("later_color")
                scored.append(record)
                f.write(json.dumps(record) + "\n")
                f.flush()
        mean = sum(r["score"] for r in scored) / len(scored) if scored else None
        # Subtype-level reporting (ChatGPT overwrite re-review): the
        # overwrite mean and preservation mean separately, plus the
        # count of ambiguous answers stating both colors. All None
        # for tasks without subtype metadata (the 9 RULER tasks).
        sub_report = subtype_report(scored)
        result = {
            "task": task, "context_length": args.max_seq_length,
            "num_samples": len(scored), "mean_score": mean,
            "overwrite_mean": sub_report["overwrite_mean"],
            "overwrite_strict_mean": sub_report["overwrite_strict_mean"],
            "preservation_mean": sub_report["preservation_mean"],
            "ambiguous_count": sub_report["ambiguous_count"],
            "seconds": round(time.time() - t0, 1),
            "raw_prompt_saved": True,
            "warning": ("SCORE ~0 -- stop and investigate before running longer lengths"
                        if mean is not None and mean < 0.05 else None),
        }
        (task_dir / "results.json").write_text(json.dumps(result, indent=2))
        manifest["tasks"][task] = result
        (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
        print(f"{task}: n={len(scored)} mean={mean} in {result['seconds']}s", flush=True)
        # LOG-RECOVERY: the subtype means and ambiguous count are
        # printed here, not only in results.json/manifest, so they
        # survive in the Job logs when uploads fail.
        if sub_report["ambiguous_count"] is not None:
            print(f"SUBTYPE REPORT {task}: {json.dumps(sub_report)}", flush=True)
        if mean is not None and mean < 0.05:
            print(f"WARNING: {task} scored ~0. See README pass/fail -- do not "
                  f"proceed to longer lengths on this checkpoint.", flush=True)

    print(f"\nDone. Results in {out_dir} (manifest.json updated after every task).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
