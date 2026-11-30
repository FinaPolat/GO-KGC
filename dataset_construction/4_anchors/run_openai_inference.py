"""Generic OpenAI inference over a JSONL file of ChatML prompts.

Each input line needs an index and a list of ChatML messages:
    {"index": ..., "messages": [{"role": "system", "content": ...},
                                {"role": "user", "content": ...}], ...}

Output: <output_dir>/<input name>_<model>_responses.jsonl, e.g.
gold_prompts.jsonl + gpt-5.6-luna -> gold_prompts_gpt-5.6-luna_responses.jsonl.
Each successful line:
    {"index", <other input fields except messages>, "answer", "output_text",
     "model", "usage", "latency_sec"}
"answer" is the parsed JSON when --json is given (markdown fences are stripped),
otherwise the raw text. Failures go to <same name>.errors.jsonl.

Re-running with the same input, model and output folder resumes: only indices without a successful
answer are sent again (earlier errors are retried).

    python run_openai_inference.py --input_file gold_prompts.jsonl \
        --output_dir llm_out/ --json [--temperature 0]

Environment: OPENAI_API_KEY, MODEL, CONCURRENCY, MAX_RETRIES, BACKOFF_BASE,
REQUEST_TIMEOUT, MAX_OUTPUT_TOKENS, INDEX_FIELD, MESSAGES_FIELD.
"""
import argparse
import asyncio
import json
import os
import random
import re
import time

from openai import AsyncOpenAI

MODEL = os.environ.get("MODEL", "gpt-6-luna")
CONCURRENCY = int(os.environ.get("CONCURRENCY", "32"))
MAX_RETRIES = int(os.environ.get("MAX_RETRIES", "5"))
BACKOFF_BASE = float(os.environ.get("BACKOFF_BASE", "1.5"))
REQUEST_TIMEOUT = float(os.environ.get("REQUEST_TIMEOUT", "600"))
MAX_OUTPUT_TOKENS = int(os.environ.get("MAX_OUTPUT_TOKENS", "4000"))
# Default sampling temperature (override with --temperature). If the model does
# not support temperature, it is dropped automatically after the first rejection.
TEMPERATURE = 0.0
_send_temperature = True
INDEX_FIELD = os.environ.get("INDEX_FIELD", "index")
MESSAGES_FIELD = os.environ.get("MESSAGES_FIELD", "messages")

ROLES = {"system", "developer", "user", "assistant"}
FENCE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.S)


# ------------------------------------------------------------ input / output

def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as exc:
                    raise SystemExit(f"{path}:{n}: invalid JSON ({exc})")


def completed_indices(path):
    if not os.path.exists(path):
        return set()
    return {r[INDEX_FIELD] for r in read_jsonl(path) if INDEX_FIELD in r}


def check_messages(messages):
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a non-empty list")
    for i, m in enumerate(messages):
        if not isinstance(m, dict) or m.get("role") not in ROLES or m.get("content") is None:
            raise ValueError(f"messages[{i}] must have a role in {sorted(ROLES)} and content")
    return [{"role": m["role"], "content": m["content"]} for m in messages]


def parse_json(text):
    m = FENCE.match(text)
    return json.loads(m.group(1) if m else text)


# ------------------------------------------------------------ model call

async def call_model(client, messages, json_mode):
    global _send_temperature
    kwargs = {"model": MODEL, "input": messages, "max_output_tokens": MAX_OUTPUT_TOKENS}
    if json_mode:
        kwargs["text"] = {"format": {"type": "json_object"}}
    if TEMPERATURE is not None and _send_temperature:
        try:
            response = await client.responses.create(**kwargs, temperature=TEMPERATURE)
        except Exception as exc:  # noqa: BLE001
            if "temperature" not in str(exc).lower():
                raise
            if _send_temperature:
                _send_temperature = False
                print(f"[warning] {MODEL} rejected temperature; continuing without it ({exc})")
            response = await client.responses.create(**kwargs)
    else:
        response = await client.responses.create(**kwargs)
    usage = None
    if response.usage is not None:
        usage = {k: getattr(response.usage, k, None)
                 for k in ("input_tokens", "output_tokens", "total_tokens")}
    return response.output_text, usage


async def run_one(client, idx, messages, json_mode):
    """Returns (output_text, answer, usage, error). Retries API and JSON errors."""
    error = None
    for attempt in range(MAX_RETRIES):
        try:
            text, usage = await call_model(client, messages, json_mode)
            if not text:
                raise RuntimeError("empty output (possibly hit MAX_OUTPUT_TOKENS)")
            answer = parse_json(text) if json_mode else text
            return text, answer, usage, None
        except Exception as exc:  # noqa: BLE001 - every failure is retried, then logged
            error = f"{type(exc).__name__}: {exc}"
            if attempt < MAX_RETRIES - 1:
                sleep = BACKOFF_BASE ** attempt * (1 + random.random() * 0.5)
                print(f"[retry] {idx} {attempt + 1}/{MAX_RETRIES} in {sleep:.1f}s: {error}")
                await asyncio.sleep(sleep)
    return None, None, None, error


# ------------------------------------------------------------ workers

async def worker(client, queue, lock, out_path, err_path, json_mode, counts):
    while True:
        row = await queue.get()
        if row is None:
            queue.task_done()
            return
        idx = row[INDEX_FIELD]
        meta = {k: v for k, v in row.items() if k != MESSAGES_FIELD}
        started = time.perf_counter()
        try:
            messages = check_messages(row.get(MESSAGES_FIELD))
            text, answer, usage, error = await run_one(client, idx, messages, json_mode)
        except Exception as exc:  # noqa: BLE001 - bad input row
            text, answer, usage, error = None, None, None, f"{type(exc).__name__}: {exc}"
        latency = round(time.perf_counter() - started, 3)

        if error is None:
            record, path = {**meta, "answer": answer, "output_text": text, "model": MODEL,
                            "usage": usage, "latency_sec": latency}, out_path
            counts["ok"] += 1
        else:
            record, path = {**meta, "error": error, "model": MODEL,
                            "latency_sec": latency}, err_path
            counts["error"] += 1
        async with lock:
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        done = counts["ok"] + counts["error"]
        if done % 100 == 0:
            print(f"[progress] {done} done ({counts['error']} errors)")
        queue.task_done()


def output_paths(input_file, output_dir):
    """<output_dir>/<input name>_<model>_responses.jsonl (+ .errors.jsonl)."""
    stem = re.sub(r"\.jsonl$", "", os.path.basename(input_file))
    model = re.sub(r"[^A-Za-z0-9._-]", "-", MODEL)  # e.g. "org/model" -> "org-model"
    base = os.path.join(output_dir, f"{stem}_{model}_responses")
    return base + ".jsonl", base + ".errors.jsonl"


async def main(input_file, output_dir, json_mode):
    if not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit("OPENAI_API_KEY is not set")
    os.makedirs(output_dir, exist_ok=True)
    output_file, err_file = output_paths(input_file, output_dir)
    if os.path.exists(err_file):
        os.remove(err_file)  # errors are retried on every run

    done = completed_indices(output_file)
    queue, pending, seen = asyncio.Queue(), 0, set()
    for row in read_jsonl(input_file):
        idx = row.get(INDEX_FIELD)
        if idx is None:
            raise SystemExit(f"a row has no {INDEX_FIELD!r} field")
        if idx in seen:
            raise SystemExit(f"duplicate {INDEX_FIELD} {idx!r} in {input_file}")
        seen.add(idx)
        if idx not in done:
            queue.put_nowait(row)
            pending += 1

    print(f"model={MODEL} temperature={TEMPERATURE if TEMPERATURE is not None else 'not sent'} "
          f"concurrency={CONCURRENCY} json={json_mode}")
    print(f"pending={pending} already_done={len(done & seen)} -> {output_file}")

    client = AsyncOpenAI(timeout=REQUEST_TIMEOUT, max_retries=0)
    counts, lock = {"ok": 0, "error": 0}, asyncio.Lock()
    workers = [asyncio.create_task(worker(client, queue, lock, output_file, err_file,
                                          json_mode, counts))
               for _ in range(CONCURRENCY)]
    await queue.join()
    for _ in workers:
        queue.put_nowait(None)
    await asyncio.gather(*workers)
    print(f"done: {counts['ok']} ok, {counts['error']} errors"
          + (f" -> {err_file}" if counts["error"] else ""))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Run ChatML prompts from a JSONL file through the OpenAI API.")
    p.add_argument("--input_file", required=True)
    p.add_argument("--output_dir", required=True,
                   help="folder for <input name>_<model>_responses.jsonl")
    p.add_argument("--json", action="store_true",
                   help="request JSON output and parse it into 'answer'")
    p.add_argument("--temperature", type=float, default=TEMPERATURE,
                   help=f"sampling temperature (default {TEMPERATURE}); use -1 to not send it")
    args = p.parse_args()
    TEMPERATURE = None if args.temperature < 0 else args.temperature
    asyncio.run(main(args.input_file, args.output_dir, args.json))