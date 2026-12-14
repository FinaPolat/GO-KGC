"""Client for the vLLM (OpenAI-compatible) servers started by serve_vllm.sh, and for the
OpenAI API.

api="vllm" (default): requests are made as in async_client_inference.py, so outputs match
the evaluated runs: greedy decoding with top_p/top_k/min_p set explicitly (the model's
own sampling defaults cannot apply), thinking off, MAX_TOKENS 4096, retries with
exponential backoff and jitter.

api="openai": only parameters the OpenAI API accepts: temperature 0 (dropped
automatically for models that reject it, such as reasoning models),
max_completion_tokens, and reasoning_effort if given. Rate limits (429) and server
errors are retried, honouring Retry-After; other errors (bad key, unknown model or
parameter) fail at once, with the message kept in `errors`.

    llm = LLMClient.from_server_info("server_registry/server_info_<JOB_ID>.json",
                                     cache="out/llm_cache.jsonl")
    answers = llm.chat_many([messages1, messages2, ...])   # [(text, finish_reason) | None]

Every answer is appended to the cache (keyed by model and messages), so a rerun of an
interrupted job sends only what is missing. Requests that fail after all retries give
None and are not cached.
"""
import asyncio
import hashlib
import json
import os
import random

DECODING = {"temperature": 0.0, "top_p": 1.0, "top_k": -1, "min_p": 0.0}
OPENAI_URL = "https://api.openai.com/v1/chat/completions"
RETRY_STATUS = {408, 409, 429, 500, 502, 503, 504}


class _Fatal(Exception):
    """An HTTP error that a retry will not fix."""


def check_openai(url, model, api_key, timeout=20):
    """Before any request: is the API reachable, the key valid and the model known?
    GET <base>/models/<model> costs nothing; a proxy without that route (e.g. LiteLLM) is
    asked for the whole list, GET <base>/models (LiteLLM refuses that route to user keys with 403). Returns None if fine, else a message."""
    import requests
    base = url.rsplit("/chat/completions", 1)[0]
    headers = {"Authorization": f"Bearer {api_key}"}
    try:
        r = requests.get(f"{base}/models/{model}", headers=headers, timeout=timeout)
        if r.status_code in (403, 404, 405):
            listing = requests.get(f"{base}/models", headers=headers, timeout=timeout)
            if listing.status_code == 200:
                names = [m.get("id") for m in listing.json().get("data", [])]
                if model in names:
                    return None
                return (f"model {model!r} is not offered for this key; available: "
                        f"{', '.join(sorted(n for n in names if n)[:40])}")
    except Exception as e:
        return f"cannot reach {base} from this machine ({e.__class__.__name__}: {e})"
    if r.status_code == 401:
        return "the API key was refused (401): check OPENAI_API_KEY"
    if r.status_code == 404:
        return f"model {model!r} not found for this key (404); list them with GET {base}/models"
    if r.status_code != 200:
        return f"{base}/models/{model} answered HTTP {r.status_code}: {r.text[:200]}"
    return None


def read_server_info(path):
    """(chat completions URL, served model name) from a serve_vllm.sh info file."""
    with open(path) as f:
        info = json.load(f)
    model = info.get("served_model_name") or info.get("model")
    if not model:
        raise SystemExit(f"{path} records no model name")
    return f"http://{info['node']}:{info['port']}/v1/chat/completions", model


class LLMClient:
    def __init__(self, url, model, cache=None, concurrency=24, max_tokens=4096, max_retries=5,
                 backoff_base=1.5, timeout=600, api_key=None, extra_body=None, api="vllm",
                 reasoning_effort=None):
        if api not in ("vllm", "openai"):
            raise ValueError("api must be 'vllm' or 'openai'")
        self.api = api
        self.url, self.model = url or (OPENAI_URL if api == "openai" else None), model
        self.concurrency, self.max_tokens = concurrency, max_tokens
        self.max_retries, self.backoff_base, self.timeout = max_retries, backoff_base, timeout
        self.api_key, self.reasoning_effort = api_key, reasoning_effort
        if extra_body is None:
            extra_body = {"chat_template_kwargs": {"enable_thinking": False}} if api == "vllm" else {}
        self.extra_body = extra_body
        self.dropped = set()            # parameters the API rejected for this model
        self.errors = {}                # error message -> count
        self.cache_path, self.cache = cache, {}
        if cache and os.path.exists(cache):
            with open(cache, encoding="utf-8") as f:
                for line in f:
                    try:
                        row = json.loads(line)
                        self.cache[row["key"]] = (row["text"], row.get("finish_reason"))
                    except (json.JSONDecodeError, KeyError):
                        continue
        self.stats = {"cached": 0, "sent": 0, "failed": 0, "truncated": 0}

    @classmethod
    def from_server_info(cls, path, **kw):
        url, model = read_server_info(path)
        return cls(url, model, **kw)

    def key(self, messages):
        parts = [self.model, self.max_tokens, messages]
        if self.reasoning_effort:         # only when set, so existing caches stay valid
            parts.append(self.reasoning_effort)
        return hashlib.sha256(json.dumps(parts, ensure_ascii=False, sort_keys=True).encode()).hexdigest()

    def summary(self):
        """Counts plus the most frequent error messages, for report.json."""
        top = sorted(self.errors.items(), key=lambda kv: -kv[1])[:5]
        out = {**self.stats, "api": self.api}
        if self.dropped:
            out["parameters_dropped"] = sorted(self.dropped)
        if top:
            out["errors"] = dict(top)
        return out

    def payload(self, messages):
        if self.api == "vllm":
            return {"model": self.model, "messages": messages, **DECODING,
                    "max_tokens": self.max_tokens, **self.extra_body}
        p = {"model": self.model, "messages": messages, "temperature": 0.0,
             "max_completion_tokens": self.max_tokens}
        if self.reasoning_effort:
            p["reasoning_effort"] = self.reasoning_effort
        p.update(self.extra_body)
        for k in self.dropped:
            p.pop(k, None)
        return p

    def chat_many(self, list_of_messages, progress=None):
        """Answers in input order: (text, finish_reason), or None for a failed request."""
        return asyncio.run(self._chat_many(list_of_messages, progress))

    async def _chat_many(self, list_of_messages, progress):
        import aiohttp
        keys = [self.key(m) for m in list_of_messages]
        out = [None] * len(keys)
        todo = []
        for i, k in enumerate(keys):
            if k in self.cache:
                out[i] = self.cache[k]
                self.stats["cached"] += 1
            else:
                todo.append(i)
        if not todo:
            return out
        lock, sem = asyncio.Lock(), asyncio.Semaphore(self.concurrency)
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        done = 0

        async def one(session, i):
            nonlocal done
            async with sem:
                res = await self._fetch(session, list_of_messages[i], headers)
            async with lock:
                done += 1
                if res is None:
                    self.stats["failed"] += 1
                else:
                    out[i] = res
                    self.stats["sent"] += 1
                    self.stats["truncated"] += res[1] == "length"
                    self.cache[keys[i]] = res
                    if self.cache_path:
                        os.makedirs(os.path.dirname(self.cache_path) or ".", exist_ok=True)
                        with open(self.cache_path, "a", encoding="utf-8") as f:
                            f.write(json.dumps({"key": keys[i], "text": res[0], "finish_reason": res[1]},
                                               ensure_ascii=False) + "\n")
                if progress and (done % 100 == 0 or done == len(todo)):
                    progress(done, len(todo), self.stats)

        connector = aiohttp.TCPConnector(limit=self.concurrency)
        async with aiohttp.ClientSession(connector=connector) as session:
            await asyncio.gather(*(one(session, i) for i in todo))
        return out

    def _error(self, msg):
        msg = msg[:300]
        self.errors[msg] = self.errors.get(msg, 0) + 1

    def _rejected_parameter(self, text):
        """The parameter an API error says is not supported for this model, if any."""
        if self.api != "openai":
            return None
        try:
            err = json.loads(text).get("error") or {}
        except (json.JSONDecodeError, AttributeError):
            return None
        param, msg = err.get("param"), str(err.get("message", "")).lower()
        payload_keys = {"temperature", "reasoning_effort"}
        if param in payload_keys and "support" in msg:
            return param
        # Claude through a LiteLLM proxy: "temperature may only be set to 1 when thinking is
        # enabled" (no "param" field), so the model's own temperature applies
        if param is None and "temperature" in msg and self.reasoning_effort:
            return "temperature"
        return None

    async def _fetch(self, session, messages, headers):
        import aiohttp
        attempt, resent = 0, set()
        while attempt < self.max_retries:
            wait = None
            try:
                async with session.post(self.url, json=self.payload(messages), headers=headers,
                                        timeout=aiohttp.ClientTimeout(total=self.timeout)) as resp:
                    if resp.status != 200:
                        text = await resp.text()
                        param = self._rejected_parameter(text) if resp.status == 400 else None
                        if param and param not in resent:   # e.g. temperature on a reasoning model
                            self.dropped.add(param)        # (also when a parallel request dropped it)
                            resent.add(param)
                            continue                       # same attempt, without it
                        msg = f"HTTP {resp.status}: {text[:300]}"
                        if self.api == "openai" and resp.status not in RETRY_STATUS:
                            raise _Fatal(msg)
                        ra = resp.headers.get("Retry-After")
                        wait = float(ra) if ra and ra.replace(".", "", 1).isdigit() else None
                        raise RuntimeError(msg)
                    data = await resp.json(content_type=None)                     # any Content-Type
                    usage = data.get("usage") or {}
                    if self.api == "openai" and usage:     # tokens billed, for the cost of a run
                        self.stats["input_tokens"] = self.stats.get("input_tokens", 0) + (usage.get("prompt_tokens") or 0)
                        self.stats["output_tokens"] = self.stats.get("output_tokens", 0) + (usage.get("completion_tokens") or 0)
                        r = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
                        if r:
                            self.stats["reasoning_tokens"] = self.stats.get("reasoning_tokens", 0) + r
                    choice = data["choices"][0]
                    return choice["message"].get("content") or "", choice.get("finish_reason")
            except _Fatal as e:
                self._error(str(e))
                return None
            except Exception as e:
                attempt += 1
                if attempt == self.max_retries:
                    self._error(f"{e.__class__.__name__}: {e}")
                    return None
                backoff = self.backoff_base ** (attempt - 1) * (1 + random.random())
                await asyncio.sleep(max(wait or 0, backoff))
        return None