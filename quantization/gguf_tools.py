"""Helpers for quantize_gguf.sh: the GO-KGC model -> GGUF files on Hugging Face for Ollama.
Self-contained: needs only the standard library (+ transformers for check-template,
huggingface_hub for upload).

    python gguf_tools.py fix-tokenizer <hf_model_dir>
    python gguf_tools.py check-template <hf_model_dir>
    python gguf_tools.py calibration <prompts.jsonl> ... --out calibration.txt [--per_file 150]
    python gguf_tools.py hub-files <upload_dir> --repo <user/repo> --base_model <user/model> \\
                                   [--eval_table table.md] [--imatrix]
    python gguf_tools.py upload <upload_dir> --repo <user/repo> [--private] [--only README.md]

The model was trained (and is served by the GO-KGC app) with Qwen3's chat template and
thinking off. That format is written out here once (QWEN3 below) and used for three things:
checking that the trained model's tokenizer has exactly that template; the calibration
text of the importance matrix (training prompts + answers as the model sees them); and
the `template` file in the Hugging Face repo, so `ollama run hf.co/<repo>:<quant>` formats
prompts the same way.
"""
import argparse
import json
import random
import re
import sys
from pathlib import Path

# ---------------------------------------------------------------- the prompt format

def qwen3_prompt(messages):
    """Chat messages -> Qwen3's format, add_generation_prompt=True, enable_thinking=False."""
    out = [f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages]
    out.append("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    return "".join(out)


# The same format as an Ollama (Go text/template) chat template: renders exactly
# qwen3_prompt(messages) for the system + user messages of the GO-KGC prompts.
OLLAMA_TEMPLATE = """{{- range .Messages }}<|im_start|>{{ .Role }}
{{ .Content }}<|im_end|>
{{ end }}<|im_start|>assistant
<think>

</think>

"""

# Greedy decoding, as in the evaluated vLLM runs; num_ctx as vLLM's --max-model-len.
OLLAMA_PARAMS = {"stop": ["<|im_end|>", "<|endoftext|>"], "temperature": 0, "top_k": 1, "top_p": 1,
                 "min_p": 0, "repeat_penalty": 1, "num_ctx": 10240, "num_predict": 4096}


def fix_tokenizer(model_dir):
    """Make a tokenizer saved by transformers 5 loadable by transformers 4.x, which
    llama.cpp's converter installs: v5 writes `extra_special_tokens` as a list of tokens,
    v4 expects a dict (and fails with "'list' object has no attribute 'keys'"). The list
    becomes v4's `additional_special_tokens`, the same special tokens. The original is
    kept as tokenizer_config.json.orig. Does nothing for a v4-style file."""
    path = Path(model_dir) / "tokenizer_config.json"
    if not path.is_file():
        print(f"no {path}")
        return 0
    cfg = json.loads(path.read_text(encoding="utf-8"))
    extra = cfg.get("extra_special_tokens")
    if not isinstance(extra, list):
        print("tokenizer_config.json: nothing to fix")
        return 0
    orig = path.with_name("tokenizer_config.json.orig")
    if not orig.exists():
        orig.write_text(path.read_text(encoding="utf-8"), encoding="utf-8")
    additional = list(cfg.get("additional_special_tokens") or [])
    for t in extra:
        content = t.get("content") if isinstance(t, dict) else t
        if content and content not in additional:
            additional.append(content)
    cfg.pop("extra_special_tokens")
    if additional:
        cfg["additional_special_tokens"] = additional
    path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"tokenizer_config.json: extra_special_tokens (transformers 5 list of {len(extra)}) -> "
          f"additional_special_tokens; original in {orig.name}")
    return 0


def check_template(model_dir):
    """0: the chat template is Qwen3's with thinking off; 1: it differs; 2: could not check."""
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(model_dir)
    except Exception as e:
        print(f"could not load the tokenizer of {model_dir}: {e.__class__.__name__}: {e}")
        return 2
    msgs = [{"role": "system", "content": "You are a system.\nLine two."},
            {"role": "user", "content": "Text:\nBelgium is in Europe.\n\nAnswer:"}]
    ref = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    if ref == qwen3_prompt(msgs):
        print("OK: the model's chat template is Qwen3's with thinking off")
        return 0
    print(f"DIFFERENT chat template:\n--- model ---\n{ref!r}\n--- expected ---\n{qwen3_prompt(msgs)!r}")
    return 1


# ---------------------------------------------------------------- calibration text

ANSWER_FIELDS = ("completion", "target", "output", "response")


def render(row):
    """A training row -> prompt + gold answer, as the model sees them; None without a user turn."""
    msgs = row.get("messages") or []
    answer = None
    if msgs and msgs[-1].get("role") == "assistant":
        answer, msgs = msgs[-1].get("content"), msgs[:-1]
    if answer is None:
        answer = next((row[f] for f in ANSWER_FIELDS if isinstance(row.get(f), str) and row[f]), None)
    if not any(m.get("role") == "user" for m in msgs):
        return None, False
    return qwen3_prompt(msgs) + (f"{answer}<|im_end|>\n" if answer else ""), bool(answer)


def calibration(files, out, per_file=150, seed=13):
    rng, texts = random.Random(seed), []
    for path in files:
        with open(path, encoding="utf-8") as f:
            rendered = [r for r in (render(json.loads(l)) for l in f if l.strip()) if r[0]]
        if not rendered:
            sys.exit(f"{path}: no rows with chat messages")
        pick = rng.sample(rendered, min(per_file, len(rendered)))
        print(f"{path}: {len(pick)} of {len(rendered)} rows ({sum(a for _, a in pick)} with their answer)")
        texts += [t for t, _ in pick]
    rng.shuffle(texts)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text("\n".join(texts), encoding="utf-8")
    chars = sum(map(len, texts))
    print(f"-> {out}: {len(texts)} prompts, {chars:,} characters (~{chars // 4:,} tokens)")


# ---------------------------------------------------------------- Hugging Face repo files

ROLES = {"Q8_0": "closest to the original bf16 model",
         "Q6_K": "in between",
         "Q4_K_M": "smallest, for machines with little memory; the app's default"}


def gguf_files(folder):
    files = []
    for f in Path(folder).glob("*.gguf"):
        m = re.search(r"-(Q\d\w*|BF16|F16)\.gguf$", f.name, re.I)
        if m:
            files.append((m.group(1), f))
    order = {q: i for i, q in enumerate(ROLES)}
    return sorted(files, key=lambda qf: order.get(qf[0], 99))


def model_card(repo, base_model, files, eval_table, imatrix):
    m = re.search(r"Qwen3-\d+(?:\.\d+)?B", base_model)
    size = m.group(0) if m else base_model.split("/")[-1]
    rows = "\n".join(f"| `{f.name}` | `{q}` | {f.stat().st_size / 1e9:.1f} GB | {ROLES.get(q, '')} |"
                     for q, f in files)
    quants = [q for q, _ in files]
    imatrix_note = ("\nThe K-quants were made with an importance matrix computed on GO-KGC's own training "
                    "prompts and answers (extraction and linking), so the weights those prompts use keep "
                    "more precision. It is included as `*.imatrix`.\n") if imatrix else ""
    scores = (f"\n## Scores\n\nOSKGC dev documents (the pipeline's long-document setting), scored with "
              f"`evaluate.py`; a `bf16 (vLLM)` row is the original model, served with vLLM.\n\n"
              f"{eval_table.strip()}\n") if eval_table else ""
    return f"""---
base_model: {base_model}
library_name: gguf
pipeline_tag: text-generation
tags:
- gguf
- ollama
- knowledge-graph
- information-extraction
- entity-linking
- qwen3
---

# GO-KGC ({size}, joint) — GGUF for Ollama

GO-KGC (Grounded Ontology-based Knowledge Graph Construction) extracts a knowledge graph
from text that conforms to a given ontology: every entity, relation and literal is
grounded in an anchor in the text, every subject and object gets the most specific type
of the ontology, and every entity is linked to a knowledge base. This joint model does
both extraction and entity linking. It is [{base_model}](https://huggingface.co/{base_model})
converted to GGUF and quantized for [Ollama](https://ollama.com) and llama.cpp.

## Files

| File | Quantization | Size | |
|---|---|---|---|
{rows}
{imatrix_note}
## Use

The GO-KGC app builds the graph from documents and an ontology, and pulls the model on
its first run. Directly with Ollama:

```bash
ollama pull hf.co/{repo}:{quants[0]}
```

The prompts must be GO-KGC's own: the model was fine-tuned on them, with Qwen3's chat
template and thinking off. `template` and `params` in this repo set that template and
greedy decoding (temperature 0, no repeat penalty) with a 10,240-token context.
{scores}"""


def hub_files(folder, repo, base_model, eval_table=None, imatrix=False):
    folder = Path(folder)
    files = gguf_files(folder)
    if not files:
        sys.exit(f"no <name>-<QUANT>.gguf files in {folder}")
    (folder / "template").write_text(OLLAMA_TEMPLATE, encoding="utf-8")
    (folder / "params").write_text(json.dumps(OLLAMA_PARAMS, indent=2) + "\n", encoding="utf-8")
    table = Path(eval_table).read_text(encoding="utf-8") if eval_table and Path(eval_table).is_file() else None
    (folder / "README.md").write_text(model_card(repo, base_model, files, table, imatrix), encoding="utf-8")
    print(f"-> {folder}/template, params, README.md ({', '.join(q for q, _ in files)}"
          f"{'; with scores' if table else '; no scores yet'})")


def upload(folder, repo, private=False, only=None):
    from huggingface_hub import HfApi
    api = HfApi()
    api.create_repo(repo, repo_type="model", private=private, exist_ok=True)
    if only:
        for name in only:
            api.upload_file(path_or_fileobj=str(Path(folder) / name), path_in_repo=name, repo_id=repo,
                            repo_type="model", commit_message=f"Update {name}")
    else:
        api.upload_large_folder(repo_id=repo, folder_path=str(folder), repo_type="model")   # resumable
    print(f"https://huggingface.co/{repo}")


# ---------------------------------------------------------------- command line

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("fix-tokenizer")
    s.add_argument("model_dir")
    s = sub.add_parser("check-template")
    s.add_argument("model_dir")
    s = sub.add_parser("calibration")
    s.add_argument("files", nargs="+")
    s.add_argument("--out", required=True)
    s.add_argument("--per_file", type=int, default=150)
    s.add_argument("--seed", type=int, default=13)
    s = sub.add_parser("hub-files")
    s.add_argument("folder")
    s.add_argument("--repo", required=True)
    s.add_argument("--base_model", required=True)
    s.add_argument("--eval_table")
    s.add_argument("--imatrix", action="store_true")
    s = sub.add_parser("upload")
    s.add_argument("folder")
    s.add_argument("--repo", required=True)
    s.add_argument("--private", action="store_true")
    s.add_argument("--only", nargs="+", help="upload only these files (e.g. README.md)")
    a = ap.parse_args(argv)
    if a.cmd == "fix-tokenizer":
        return fix_tokenizer(a.model_dir)
    if a.cmd == "check-template":
        return check_template(a.model_dir)
    if a.cmd == "calibration":
        return calibration(a.files, a.out, a.per_file, a.seed)
    if a.cmd == "hub-files":
        return hub_files(a.folder, a.repo, a.base_model, a.eval_table, a.imatrix)
    return upload(a.folder, a.repo, a.private, a.only)


if __name__ == "__main__":
    sys.exit(main())