"""Client for a local Ollama server, with the interface pipeline.py uses for LLMClient:

    client = OllamaClient("http://localhost:11434", "gokgc", cache="out/ollama_cache.jsonl")
    answers = client.chat_many([messages, ...], progress=lambda done, n, status: ...)
    # -> one (text, finish_reason) per prompt, or None if the request failed

How the prompt reaches the model (prompt_format):

  qwen3     (default) the chat messages are written in Qwen3's chat format here and sent
            with Ollama's raw mode (/api/generate, raw=true), ending in the empty think
            block that Qwen3's template adds with enable_thinking=False:

                <|im_start|>system\\n...<|im_end|>\\n<|im_start|>user\\n...<|im_end|>\\n
                <|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n

            This is exactly what vLLM fed the model with thinking off, whatever TEMPLATE
            the Ollama model was created with. Check it against the model's own tokenizer
            with:  python -m go_kgc.ollama_client check_template <hf_model_dir>
  template  /api/chat: Ollama formats the messages with the Modelfile's TEMPLATE. Use it
            for a model that is not Qwen3-based.

Decoding is greedy, as in the evaluated vLLM runs: temperature 0, top_k 1, and Ollama's
own defaults that differ from vLLM's switched off (repeat_penalty 1.1 -> 1.0). num_ctx
is sent with every request: Ollama's default context (2,048-4,096 tokens, by version)
would otherwise cut the ~2,500-token prompts without an error.

Answers are cached in a JSONL file keyed by the model's digest, the prompt and the
options, so rerunning the same command sends only what is missing, and re-creating the
model under the same name does not reuse stale answers.
"""
import asyncio
import hashlib
import json
import os
import sys
import time
import urllib.error
import urllib.request
from collections import Counter

DEFAULT_URL = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
QWEN3_STOP = ["<|im_end|>", "<|endoftext|>"]
RETRY_STATUS = {408, 429, 500, 502, 503, 504}


def base_url(url):
    url = (url or DEFAULT_URL).rstrip("/")
    if not url.startswith(("http://", "https://")):
        url = "http://" + url                      # OLLAMA_HOST may be "0.0.0.0:11434"
    for suffix in ("/api/generate", "/api/chat", "/v1/chat/completions", "/v1", "/api"):
        if url.endswith(suffix):
            url = url[: -len(suffix)]
    return url.replace("://0.0.0.0", "://localhost")


def qwen3_prompt(messages):
    """Chat messages -> the Qwen3 chat format with thinking off (add_generation_prompt=True,
    enable_thinking=False). The GO-KGC prompts are a system and a user message."""
    out = []
    for m in messages:
        out.append(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n")
    out.append("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    return "".join(out)


def _get_json(url, timeout=10, data=None):
    req = urllib.request.Request(url, data=None if data is None else json.dumps(data).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def _find(tags, model):
    """The entry of `model` in /api/tags, names compared case-insensitively (hf.co tags
    such as :Q8_0 / :q8_0 are the same model)."""
    want = {model.casefold(), f"{model}:latest".casefold()}
    return next((m for m in tags for k in ("name", "model") if str(m.get(k, "")).casefold() in want), None)


def pull_model(url, model, log=print):
    """`ollama pull` through the API, with progress; SystemExit if it fails."""
    log(f"pulling {model} into Ollama (once; a few GB) ...")
    req = urllib.request.Request(f"{url}/api/pull", data=json.dumps({"model": model, "stream": True}).encode(),
                                 headers={"Content-Type": "application/json"})
    shown, last_status = {}, None
    try:
        with urllib.request.urlopen(req, timeout=3600) as r:
            for line in r:
                if not line.strip():
                    continue
                ev = json.loads(line)
                if ev.get("error"):
                    raise SystemExit(f"cannot pull {model}: {ev['error']}")
                total, done = ev.get("total"), ev.get("completed")
                if total and done is not None:
                    pct = int(100 * done / total) // 10 * 10
                    if shown.get(ev.get("digest")) != pct:
                        shown[ev.get("digest")] = pct
                        log(f"  {ev.get('status', 'pulling')}: {pct}% of {total / 1e9:.1f} GB")
                elif ev.get("status") != last_status:
                    last_status = ev.get("status")
                    log(f"  {last_status}")
    except urllib.error.HTTPError as e:
        raise SystemExit(f"cannot pull {model}: HTTP {e.code} {e.read().decode(errors='replace')[:200]}")
    except (urllib.error.URLError, TimeoutError) as e:
        raise SystemExit(f"cannot pull {model}: {e}")
    if last_status != "success":
        raise SystemExit(f"pull of {model} did not finish (last status: {last_status})")


def check_ollama(url, model, pull=True):
    """(digest, info) of `model` on the Ollama server at `url`. A model that is not there
    yet is pulled (e.g. hf.co/<user>/<repo>:<quant> from Hugging Face) when `pull`;
    SystemExit with a message if the server can't be reached or the model can't be had."""
    try:
        version = _get_json(f"{url}/api/version").get("version")
    except Exception as e:
        raise SystemExit(f"cannot reach Ollama at {url} ({e.__class__.__name__}: {e}).\n"
                         f"Start it with `ollama serve` (or the Ollama app), or give --ollama_url.")
    try:
        tags = _get_json(f"{url}/api/tags").get("models") or []
    except Exception as e:
        raise SystemExit(f"Ollama at {url}: cannot list models ({e})")
    hit = _find(tags, model)
    if hit is None and pull:
        pull_model(url, model, log=lambda m: print(m, flush=True))
        hit = _find(_get_json(f"{url}/api/tags").get("models") or [], model)
    if hit is None:
        have = ", ".join(sorted(m.get("name", "?") for m in tags)) or "none"
        raise SystemExit(f"model '{model}' is not in Ollama at {url} (it has: {have}).\n"
                         f"Pull it with `ollama pull {model}`, or give another --model.")
    info = {"ollama_version": version, "digest": hit.get("digest"),
            "details": hit.get("details") or {}}
    try:
        show = _get_json(f"{url}/api/show", data={"model": model})
        ctx = [v for k, v in (show.get("model_info") or {}).items() if k.endswith(".context_length")]
        info["context_length"] = ctx[0] if ctx else None
    except Exception:
        info["context_length"] = None
    return hit.get("digest") or model, info


class OllamaClient:
    def __init__(self, url, model, cache=None, concurrency=4, max_tokens=4096, num_ctx=10240,
                 prompt_format="qwen3", timeout=900, retries=5, seed=0, check=True, pull=True, **_ignored):
        if prompt_format not in ("qwen3", "template"):
            raise ValueError(f"prompt_format must be qwen3 or template, not {prompt_format!r}")
        self.url, self.model = base_url(url), model
        self.concurrency, self.max_tokens, self.num_ctx = max(1, concurrency), max_tokens, num_ctx
        self.prompt_format, self.timeout, self.retries = prompt_format, timeout, retries
        self.errors, self.dropped = Counter(), set()
        self.stats = Counter()
        self.options = {"temperature": 0.0, "top_k": 1, "top_p": 1.0, "min_p": 0.0,
                        "repeat_penalty": 1.0, "presence_penalty": 0.0, "frequency_penalty": 0.0,
                        "seed": seed, "num_predict": max_tokens, "num_ctx": num_ctx}
        if prompt_format == "qwen3":
            self.options["stop"] = QWEN3_STOP
        self.digest, self.info = check_ollama(self.url, model, pull) if check else (model, {})
        ctx = self.info.get("context_length")
        if ctx and num_ctx > ctx:
            print(f"WARNING: --num_ctx {num_ctx} is larger than the model's context length {ctx}", flush=True)
        self.cache_path, self.cache = cache, {}
        if cache and os.path.exists(cache):
            with open(cache, encoding="utf-8") as f:
                for line in f:
                    try:
                        row = json.loads(line)
                        self.cache[row["key"]] = (row["text"], row["finish_reason"])
                    except (json.JSONDecodeError, KeyError, TypeError):
                        continue                     # a line cut off by an interruption

    # ------------------------------------------------------------ requests

    def _payload(self, messages):
        if self.prompt_format == "qwen3":
            return "/api/generate", {"model": self.model, "prompt": qwen3_prompt(messages), "raw": True,
                                     "stream": False, "keep_alive": "30m", "options": self.options}
        return "/api/chat", {"model": self.model, "messages": messages, "stream": False,
                             "keep_alive": "30m", "options": self.options}

    def _key(self, payload):
        body = {k: v for k, v in payload.items() if k not in ("model", "stream", "keep_alive")}
        return hashlib.sha256(json.dumps([self.digest, body], sort_keys=True, ensure_ascii=False)
                              .encode()).hexdigest()

    def _store(self, key, text, finish):
        self.cache[key] = (text, finish)
        if self.cache_path:
            os.makedirs(os.path.dirname(os.path.abspath(self.cache_path)), exist_ok=True)
            with open(self.cache_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"key": key, "model": self.model, "text": text,
                                    "finish_reason": finish}, ensure_ascii=False) + "\n")

    async def _one(self, session, sem, path, payload):
        import aiohttp
        last = "unknown error"
        for attempt in range(self.retries + 1):
            if attempt:
                await asyncio.sleep(min(60, 2 ** attempt))
            async with sem:
                try:
                    async with session.post(self.url + path, json=payload) as r:
                        body = await r.text()
                        if r.status == 200:
                            data = json.loads(body)
                            text = data.get("response") if path == "/api/generate" else \
                                (data.get("message") or {}).get("content")
                            finish = "length" if data.get("done_reason") == "length" else "stop"
                            self.stats["prompt_tokens"] += data.get("prompt_eval_count") or 0
                            self.stats["completion_tokens"] += data.get("eval_count") or 0
                            return (text or "", finish)
                        try:
                            last = f"HTTP {r.status}: {json.loads(body).get('error', body)[:200]}"
                        except (json.JSONDecodeError, AttributeError):
                            last = f"HTTP {r.status}: {body[:200]}"
                        if r.status not in RETRY_STATUS:
                            break                    # unknown model, bad request: a retry won't help
                except (aiohttp.ClientError, asyncio.TimeoutError, json.JSONDecodeError) as e:
                    last = f"{e.__class__.__name__}: {e}"[:200]
        self.errors[last] += 1
        return None

    async def _run(self, messages_list, progress):
        import aiohttp
        n = len(messages_list)
        results, todo = [None] * n, []
        for i, messages in enumerate(messages_list):
            path, payload = self._payload(messages)
            key = self._key(payload)
            if key in self.cache:
                results[i] = self.cache[key]
                self.stats["cached"] += 1
            else:
                todo.append((i, path, payload, key))
                est = len(payload.get("prompt") or json.dumps(messages)) / 3.2
                if est > self.num_ctx - self.max_tokens:
                    self.stats["prompts_near_context_limit"] += 1
        if self.stats["prompts_near_context_limit"]:
            print(f"WARNING: {self.stats['prompts_near_context_limit']} prompt(s) may not fit num_ctx "
                  f"{self.num_ctx} with {self.max_tokens} output tokens; raise --num_ctx", flush=True)
        done, failed, t0, last_report = n - len(todo), 0, time.time(), 0.0
        if progress and done:
            progress(done, n, f"({done} from cache)")
        sem = asyncio.Semaphore(self.concurrency)
        timeout = aiohttp.ClientTimeout(total=None, sock_connect=30, sock_read=self.timeout)
        async with aiohttp.ClientSession(timeout=timeout) as session:
            async def job(i, path, payload, key):
                return i, key, await self._one(session, sem, path, payload)
            for fut in asyncio.as_completed([job(*t) for t in todo]):
                i, key, ans = await fut
                done += 1
                self.stats["requests"] += 1
                if ans is None:
                    failed += 1
                else:
                    results[i] = ans
                    self._store(key, *ans)
                now = time.time()
                if progress and (now - last_report > 10 or done == n):
                    last_report = now
                    rate = (done - (n - len(todo))) / max(now - t0, 1e-9)
                    progress(done, n, f"({failed} failed, {rate:.2f}/s)")
        self.stats["failed"] += failed
        self.stats["seconds"] += round(time.time() - t0, 1)
        return results

    def chat_many(self, messages_list, progress=None):
        if not messages_list:
            return []
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(self._run(messages_list, progress))
        from concurrent.futures import ThreadPoolExecutor     # called from inside an event loop
        with ThreadPoolExecutor(1) as ex:
            return ex.submit(asyncio.run, self._run(messages_list, progress)).result()

    def summary(self):
        return {"backend": "ollama", "url": self.url, "model": self.model, "digest": self.digest,
                "prompt_format": self.prompt_format, "options": self.options, **self.info,
                **dict(self.stats), "errors": dict(self.errors)}


# ---------------------------------------------------------------- template check

def check_template(tokenizer_dir):
    """Compare qwen3_prompt with the fine-tuned model's own chat template."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(tokenizer_dir)
    msgs = [{"role": "system", "content": "You are a system.\nLine two."},
            {"role": "user", "content": "Text:\nBelgium is in Europe.\n\nAnswer:"}]
    ref = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    ours = qwen3_prompt(msgs)
    if ref == ours:
        print("OK: qwen3_prompt matches the model's chat template (thinking off)")
        return 0
    print("DIFFERENT: use --ollama_prompt_format template, or adapt qwen3_prompt\n"
          f"--- model template ---\n{ref!r}\n--- qwen3_prompt ---\n{ours!r}")
    return 1


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "check_template":
        sys.exit(check_template(sys.argv[2]))
    sys.exit("usage: python -m go_kgc.ollama_client check_template <hf_model_dir>")
