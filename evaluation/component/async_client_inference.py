"""
Send every prompt in a JSONL file to a vLLM OpenAI-compatible server and write the
predictions to another JSONL file.

Usage:
  python async_client_inference.py --input_file X.jsonl --output_file X_predictions.jsonl \
      --server_info server_registry/server_info_<JOB_ID>.json

The server info file (written by serve_vllm.slurm) gives the node, port and served
model name, so neither the URL nor the model name has to be typed. Without
--server_info, the URL comes from VLLM_URL and --model_name is required.

Input rows need: index, messages, and optionally completion (the gold answer) and
category. Both the messages file and the full file from the GO-KGC prompt
compilation work.

Output rows: index, category, prediction, target, model, finish_reason.
finish_reason is "stop" for a normal end and "length" if the output was cut off at
MAX_TOKENS.

Decoding is greedy (temperature 0), so a run is reproducible and differences between
checkpoints are not sampling noise.

Resume: rows already in the output file are skipped. Requests that still fail after
MAX_RETRIES are NOT written to the output; they go to <output>.errors.jsonl and the
script exits with code 1, so the batch job does not mark the file as done and a
re-run retries exactly those rows. (Rows from older runs whose prediction starts with
"ERROR:" are also treated as not done.)

Environment variables:
  VLLM_URL      used only without --server_info; default http://localhost:8000/v1/chat/completions
  CONCURRENCY   parallel requests, default 32
  MAX_RETRIES   default 5
  BACKOFF_BASE  default 1.5
  MAX_TOKENS    max generated tokens per request, default 4096
"""

import argparse
import asyncio
import json
import os
import random
import sys

import aiohttp
from datasets import load_dataset

VLLM_URL = os.environ.get("VLLM_URL", "http://localhost:8000/v1/chat/completions")
CONCURRENCY = int(os.environ.get("CONCURRENCY", 48))
MAX_RETRIES = int(os.environ.get("MAX_RETRIES", 5))
BACKOFF_BASE = float(os.environ.get("BACKOFF_BASE", 1.5))
MAX_TOKENS = int(os.environ.get("MAX_TOKENS", 4096))

# Greedy decoding. top_p/top_k/min_p are set explicitly so the model's own
# generation_config.json defaults (Qwen3: top_p 0.95, top_k 20) cannot apply.
DECODING = {
    "temperature": 0.0,
    "top_p": 1.0,
    "top_k": -1,
    "min_p": 0.0,
}


# -------------------------
# Resume logic
# -------------------------
def load_completed_indices(output_file):
    completed = set()
    if not os.path.exists(output_file):
        return completed

    old_errors = 0
    with open(output_file, "r", encoding="utf-8") as f:
        for line in f:
            try:
                row = json.loads(line)
            except Exception:
                continue
            pred = row.get("prediction")
            if isinstance(pred, str) and pred.startswith("ERROR:"):
                old_errors += 1  # written by an older version of this script; retry it
                continue
            completed.add(row["index"])

    print(f"[Resume] Found {len(completed)} completed samples"
          + (f" ({old_errors} old ERROR rows will be retried)" if old_errors else ""), flush=True)
    return completed


# -------------------------
# Retry wrapper
# -------------------------
async def fetch_with_retry(session, payload, idx):
    """Returns (text, finish_reason, error). error is None on success."""
    delay = 1.0
    last_error = None

    for attempt in range(MAX_RETRIES):
        try:
            async with session.post(
                VLLM_URL,
                json=payload,
                timeout=aiohttp.ClientTimeout(total=600),
            ) as resp:
                if resp.status != 200:
                    body = (await resp.text())[:300]
                    raise RuntimeError(f"HTTP {resp.status}: {body}")

                result = await resp.json()
                choice = result["choices"][0]
                return choice["message"]["content"], choice.get("finish_reason"), None

        except Exception as e:
            last_error = str(e)
            if attempt == MAX_RETRIES - 1:
                break
            # exponential backoff + jitter
            sleep_time = delay * (BACKOFF_BASE ** attempt) * (1 + random.random())
            print(f"[Retry] idx={idx} attempt={attempt + 1} sleeping={sleep_time:.2f}s error={e}", flush=True)
            await asyncio.sleep(sleep_time)

    return None, None, last_error


# -------------------------
# Worker
# -------------------------
async def worker(queue, session, file_lock, output_file, error_file, model_name, stats):
    while True:
        item = await queue.get()
        if item is None:
            queue.task_done()
            break

        try:
            idx, messages, target, category = item

            payload = {
                "model": model_name,
                "messages": messages,
                **DECODING,
                "max_tokens": MAX_TOKENS,
                "chat_template_kwargs": {"enable_thinking": False},
            }

            text, finish_reason, error = await fetch_with_retry(session, payload, idx)

            async with file_lock:
                if error is None:
                    with open(output_file, "a", encoding="utf-8") as f:
                        f.write(json.dumps({
                            "index": idx,
                            "category": category,
                            "prediction": text,
                            "target": target,
                            "model": model_name,
                            "finish_reason": finish_reason,
                        }, ensure_ascii=False) + "\n")
                    stats["done"] += 1
                    if finish_reason == "length":
                        stats["truncated"] += 1
                else:
                    with open(error_file, "a", encoding="utf-8") as f:
                        f.write(json.dumps({"index": idx, "error": error}, ensure_ascii=False) + "\n")
                    stats["failed"] += 1

                finished = stats["done"] + stats["failed"]
                if finished % 100 == 0 or finished == stats["total"]:
                    print(f"[Progress] {finished}/{stats['total']} "
                          f"(failed: {stats['failed']}, truncated: {stats['truncated']})", flush=True)
        finally:
            queue.task_done()


# -------------------------
# Main
# -------------------------
def read_server_info(path):
    """(chat completions URL, served model name) from a serve_vllm.slurm info file."""
    with open(path) as f:
        info = json.load(f)
    url = f"http://{info['node']}:{info['port']}/v1/chat/completions"
    model = info.get("served_model_name") or info.get("model")
    if not model:
        raise SystemExit(f"{path} records no model name; pass --model_name")
    return url, model


async def main(input_file, output_file, model_name):
    ds = load_dataset("json", data_files={"test": input_file})["test"]

    os.makedirs(os.path.dirname(output_file) or ".", exist_ok=True)
    error_file = output_file + ".errors.jsonl"
    if os.path.exists(error_file):
        os.remove(error_file)  # errors from a previous run are retried now

    completed = load_completed_indices(output_file)

    queue = asyncio.Queue()
    total = skipped = 0

    for row in ds:
        idx = row["index"]
        if idx in completed:
            skipped += 1
            continue
        target = row.get("completion", None)
        category = row.get("category", "N/A")
        queue.put_nowait((idx, row["messages"], target, category))
        total += 1

    print(f"[Queue] Pending: {total}, Skipped: {skipped}", flush=True)
    print(f"[Config] model={model_name} url={VLLM_URL} concurrency={CONCURRENCY} "
          f"max_tokens={MAX_TOKENS} decoding={DECODING}", flush=True)

    stats = {"total": total, "done": 0, "failed": 0, "truncated": 0}
    file_lock = asyncio.Lock()
    connector = aiohttp.TCPConnector(limit=CONCURRENCY)

    async with aiohttp.ClientSession(connector=connector) as session:
        workers = [
            asyncio.create_task(worker(queue, session, file_lock, output_file, error_file, model_name, stats))
            for _ in range(CONCURRENCY)
        ]
        await queue.join()
        for _ in workers:
            await queue.put(None)
        await asyncio.gather(*workers)

    print(f"Done! written: {stats['done']}, failed: {stats['failed']}, "
          f"cut off at max_tokens: {stats['truncated']}", flush=True)
    if stats["failed"]:
        print(f"{stats['failed']} request(s) failed; see {error_file}. Re-run to retry them.", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_file", required=True)
    parser.add_argument("--output_file", required=True)
    parser.add_argument("--server_info", default=None,
                        help="server_info_<JOB_ID>.json from serve_vllm.slurm; sets the server URL and model name")
    parser.add_argument("--model_name", default=None,
                        help="Model name to send; only needed without --server_info")
    args = parser.parse_args()

    if args.server_info:
        VLLM_URL, info_model = read_server_info(args.server_info)
        args.model_name = args.model_name or info_model
    if not args.model_name:
        parser.error("give --server_info, or --model_name (with VLLM_URL set)")

    sys.exit(asyncio.run(main(args.input_file, args.output_file, args.model_name)))
