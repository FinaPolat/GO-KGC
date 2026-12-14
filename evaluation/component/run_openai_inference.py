"""Generic OpenAI inference over a JSONL file of ChatML prompts.

Each input line needs an index and a list of ChatML messages:
    {"index": ..., "messages": [{"role": "system", "content": ...},
                                {"role": "user", "content": ...}], ...}

Output: <output_dir>/<input name>_<model>_responses.jsonl, e.g.
gold_prompts.jsonl + gpt-5.6-luna -> gold_prompts_gpt-5.6-luna_responses.jsonl.
Each successful line:
    {"index", <other input fields except messages>, "answer", "output_text",
     "prediction", "target", "finish_reason", "model", "usage", "latency_sec"}
"answer" is the parsed JSON when --json is given (markdown fences are stripped),
otherwise the raw text. Failures go to <same name>.errors.jsonl.

The file can be scored directly with evaluate_all.py (same fields as the vLLM client):
  "prediction"     the raw model text (output_text)
  "target"         the gold answer, copied from the input row's "completion"
  "finish_reason"  "length" if the response was cut off at MAX_OUTPUT_TOKENS, else "stop"
A cut-off response is written as is (with "answer": null in --json mode) instead of
being retried: a retry would be cut off at the same point.

Re-running with the same input, model and output folder resumes: only IDs without a successful
answer are sent again (earlier errors are retried).

Each row needs a unique ID, "index" by default. When there are several rows per text, e.g.
one per entity mention, use their own ID with --index_field (e.g. --index_field mention_id).

    python run_openai_inference.py --input_file gold_prompts.jsonl \
        --output_dir llm_out/ --json [--temperature 0] [--index_field mention_id]

Another OpenAI-compatible API, e.g. a LiteLLM proxy serving Claude or Gemini: set
OPENAI_BASE_URL (e.g. https://llmproxy.uva.nl/v1) and give --endpoint chat, which uses chat
completions instead of the Responses API. With --endpoint chat, --json asks for no JSON mode
(a proxy may implement it with a forced tool call, which thinking models reject): the prompt
asks for JSON and the answer is parsed as above. --reasoning_effort low|medium|high is sent
as is; a proxy maps it to the provider's setting (for Claude, extended thinking). Thinking
counts against MAX_OUTPUT_TOKENS, so raise it (e.g. 16000).

    OPENAI_BASE_URL=https://llmproxy.uva.nl/v1 MODEL=<model> MAX_OUTPUT_TOKENS=16000 \
        python run_openai_inference.py --input_file test.jsonl --output_dir out/ --json \
        --endpoint chat --reasoning_effort low

Environment: OPENAI_API_KEY, OPENAI_BASE_URL, MODEL, CONCURRENCY, MAX_RETRIES, BACKOFF_BASE,
REQUEST_TIMEOUT, MAX_OUTPUT_TOKENS, INDEX_FIELD, MESSAGES_FIELD, ENDPOINT, REASONING_EFFORT.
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
ENDPOINT = os.environ.get("ENDPOINT", "responses")             # or "chat"
REASONING_EFFORT = os.environ.get("REASONING_EFFORT") or None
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
    """The answer as JSON: the whole text, the inside of a code fence, or else the first JSON
    object in it, ignoring text before or after (chat models sometimes add a sentence)."""
    m = FENCE.match(text)
    body = m.group(1) if m else text
    try:
        return json.loads(body)
    except json.JSONDecodeError:
        start = body.find("{")
        if start < 0:
            raise
        return json.JSONDecoder().raw_decode(body[start:])[0]


# ------------------------------------------------------------ model call

async def call_chat(client, messages):
    """Chat completions (--endpoint chat): (text, usage, cut_off)."""
    global _send_temperature
    kwargs = {"model": MODEL, "messages": messages, "max_completion_tokens": MAX_OUTPUT_TOKENS}
    if REASONING_EFFORT:
        kwargs["reasoning_effort"] = REASONING_EFFORT
    if TEMPERATURE is not None and _send_temperature:
        try:
            response = await client.chat.completions.create(**kwargs, temperature=TEMPERATURE)
        except Exception as exc:  # noqa: BLE001
            if "temperature" not in str(exc).lower():
                raise
            if _send_temperature:     # e.g. Claude with thinking: only its own temperature
                _send_temperature = False
                print(f"[warning] {MODEL} rejected temperature; continuing without it ({exc})")
            response = await client.chat.completions.create(**kwargs)
    else:
        response = await client.chat.completions.create(**kwargs)
    choice = response.choices[0]
    usage = None
    if response.usage is not None:
        usage = {"input_tokens": response.usage.prompt_tokens,
                 "output_tokens": response.usage.completion_tokens,
                 "total_tokens": response.usage.total_tokens}
    return choice.message.content or "", usage, choice.finish_reason == "length"


async def call_model(client, messages, json_mode):
    global _send_temperature
    if ENDPOINT == "chat":
        return await call_chat(client, messages)
    kwargs = {"model": MODEL, "input": messages, "max_output_tokens": MAX_OUTPUT_TOKENS}
    if REASONING_EFFORT:
        kwargs["reasoning"] = {"effort": REASONING_EFFORT}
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
    details = getattr(response, "incomplete_details", None)
    cut_off = (getattr(response, "status", None) == "incomplete"
               and getattr(details, "reason", None) == "max_output_tokens")
    return response.output_text, usage, cut_off


async def run_one(client, idx, messages, json_mode):
    """Returns (output_text, answer, usage, finish_reason, error). Retries API and JSON
    errors. A response cut off at MAX_OUTPUT_TOKENS is returned as is, not retried."""
    error = None
    for attempt in range(MAX_RETRIES):
        try:
            text, usage, cut_off = await call_model(client, messages, json_mode)
            if cut_off:
                # same input, same limit: a retry would be cut off again
                return text or "", None, usage, "length", None
            if not text:
                raise RuntimeError("empty output")
            if not json_mode:
                return text, text, usage, "stop", None
            try:
                return text, parse_json(text), usage, "stop", None
            except json.JSONDecodeError:
                if attempt >= 1:
                    # a second answer that is not JSON either: keep it as it is (evaluate.py
                    # counts it as unparseable) rather than paying for more attempts
                    return text, None, usage, "stop", None
                raise
        except Exception as exc:  # noqa: BLE001 - every failure is retried, then logged
            error = f"{type(exc).__name__}: {exc}"
            if attempt < MAX_RETRIES - 1:
                sleep = BACKOFF_BASE ** attempt * (1 + random.random() * 0.5)
                print(f"[retry] {idx} {attempt + 1}/{MAX_RETRIES} in {sleep:.1f}s: {error}")
                await asyncio.sleep(sleep)
    return None, None, None, None, error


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
            text, answer, usage, finish_reason, error = await run_one(client, idx, messages, json_mode)
        except Exception as exc:  # noqa: BLE001 - bad input row
            text, answer, usage, finish_reason, error = None, None, None, None, f"{type(exc).__name__}: {exc}"
        latency = round(time.perf_counter() - started, 3)

        if error is None:
            record, path = {**meta, "answer": answer, "output_text": text,
                            "prediction": text, "target": row.get("completion"),
                            "finish_reason": finish_reason, "model": MODEL,
                            "usage": usage, "latency_sec": latency}, out_path
            counts["ok"] += 1
            counts["cut_off"] += finish_reason == "length"
        else:
            record, path = {**meta, "error": error, "model": MODEL,
                            "latency_sec": latency}, err_path
            counts["error"] += 1
        async with lock:
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        done = counts["ok"] + counts["error"]
        if done % 100 == 0:
            print(f"[progress] {done} done ({counts['error']} errors, {counts['cut_off']} cut off)")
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
            raise SystemExit(f"a row has no {INDEX_FIELD!r} field (choose the ID field with --index_field)")
        if idx in seen:
            hint = (" -- the rows look like one per mention; use --index_field mention_id"
                    if INDEX_FIELD != "mention_id" and "mention_id" in row else
                    " -- every row needs a unique ID; choose another field with --index_field")
            raise SystemExit(f"duplicate {INDEX_FIELD} {idx!r} in {input_file}{hint}")
        seen.add(idx)
        if idx not in done:
            queue.put_nowait(row)
            pending += 1

    print(f"model={MODEL} endpoint={ENDPOINT} api={os.environ.get('OPENAI_BASE_URL', 'api.openai.com')} "
          f"temperature={TEMPERATURE if TEMPERATURE is not None else 'not sent'} "
          f"reasoning_effort={REASONING_EFFORT or 'not sent'} "
          f"concurrency={CONCURRENCY} json={json_mode} id_field={INDEX_FIELD}")
    print(f"pending={pending} already_done={len(done & seen)} -> {output_file}")

    client = AsyncOpenAI(timeout=REQUEST_TIMEOUT, max_retries=0)
    counts, lock = {"ok": 0, "error": 0, "cut_off": 0}, asyncio.Lock()
    workers = [asyncio.create_task(worker(client, queue, lock, output_file, err_file,
                                          json_mode, counts))
               for _ in range(CONCURRENCY)]
    await queue.join()
    for _ in workers:
        queue.put_nowait(None)
    await asyncio.gather(*workers)
    print(f"done: {counts['ok']} ok ({counts['cut_off']} cut off at MAX_OUTPUT_TOKENS), "
          f"{counts['error']} errors" + (f" -> {err_file}" if counts["error"] else ""))
    return 1 if counts["error"] else 0


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Run ChatML prompts from a JSONL file through the OpenAI API.")
    p.add_argument("--input_file", required=True)
    p.add_argument("--output_dir", required=True,
                   help="folder for <input name>_<model>_responses.jsonl")
    p.add_argument("--json", action="store_true",
                   help="request JSON output and parse it into 'answer'")
    p.add_argument("--temperature", type=float, default=TEMPERATURE,
                   help=f"sampling temperature (default {TEMPERATURE}); use -1 to not send it")
    p.add_argument("--index_field", default=INDEX_FIELD,
                   help=f"field holding each row's unique ID (default {INDEX_FIELD!r}), "
                        "e.g. mention_id for one row per entity mention")
    p.add_argument("--endpoint", choices=("responses", "chat"), default=ENDPOINT,
                   help="responses: the OpenAI Responses API (default); chat: chat completions, "
                        "for other OpenAI-compatible APIs such as a LiteLLM proxy (OPENAI_BASE_URL)")
    p.add_argument("--reasoning_effort", choices=("minimal", "low", "medium", "high"),
                   default=REASONING_EFFORT,
                   help="for reasoning models (Claude: extended thinking through a proxy); "
                        "raise MAX_OUTPUT_TOKENS too")
    args = p.parse_args()
    TEMPERATURE = None if args.temperature < 0 else args.temperature
    INDEX_FIELD = args.index_field
    ENDPOINT, REASONING_EFFORT = args.endpoint, args.reasoning_effort
    raise SystemExit(asyncio.run(main(args.input_file, args.output_dir, args.json)))