"""
Merge a saved LoRA adapter into its base model on CPU and push the result to the Hub.

Called by train_sft.py at the end of every epoch, as a separate background process
so the GPU keeps training while this runs. It can also be run by hand, e.g. to
re-push an epoch whose upload failed:

    python merge_and_push.py \
        --base_model   Qwen/Qwen3-8B \
        --adapter_dir  sft_output/epoch_adapters/epoch-3 \
        --repo         FinaPolat/Qwen3-8B-grounded_KGC-sft-epoch3

On success it writes `pushed.json` into the adapter folder; train_sft.py uses that
marker to tell which epochs still need pushing after a restart.
"""

import argparse
import json
import os
import time

import torch
from huggingface_hub import HfApi
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

MARKER = "pushed.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_model", required=True)
    ap.add_argument("--adapter_dir", required=True)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--revision", default=None,
                    help="Branch to push to inside --repo (created if missing). Default: main.")
    ap.add_argument("--private", action="store_true")
    ap.add_argument("--commit_message", default=None)
    args = ap.parse_args()

    t0 = time.time()
    print(f"[merge_and_push] loading base {args.base_model} on CPU", flush=True)
    base = AutoModelForCausalLM.from_pretrained(
        args.base_model, torch_dtype=torch.bfloat16, device_map={"": "cpu"}, low_cpu_mem_usage=True,
    )
    print(f"[merge_and_push] applying adapter {args.adapter_dir}", flush=True)
    model = PeftModel.from_pretrained(base, args.adapter_dir)
    model = model.merge_and_unload()

    tok_src = args.adapter_dir if os.path.exists(os.path.join(args.adapter_dir, "tokenizer_config.json")) \
        else args.base_model
    tokenizer = AutoTokenizer.from_pretrained(tok_src)

    api = HfApi()
    api.create_repo(args.repo, private=args.private, exist_ok=True)
    if args.revision:
        api.create_branch(args.repo, branch=args.revision, exist_ok=True)

    msg = args.commit_message or f"Merged SFT checkpoint from {os.path.basename(args.adapter_dir.rstrip('/'))}"
    print(f"[merge_and_push] pushing to {args.repo}" + (f"@{args.revision}" if args.revision else ""), flush=True)
    model.push_to_hub(args.repo, revision=args.revision, commit_message=msg, private=args.private)
    tokenizer.push_to_hub(args.repo, revision=args.revision, commit_message=msg, private=args.private)

    info = {
        "repo": args.repo,
        "revision": args.revision or "main",
        "base_model": args.base_model,
        "adapter_dir": os.path.abspath(args.adapter_dir),
        "seconds": round(time.time() - t0),
        "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(os.path.join(args.adapter_dir, MARKER), "w") as f:
        json.dump(info, f, indent=2)
    print(f"[merge_and_push] done in {info['seconds']}s: {info}", flush=True)


if __name__ == "__main__":
    main()
