# GO-KGC app with Ollama

Build a knowledge graph on your own machine: give documents and an ontology (and,
optionally, a dictionary of entities to link to), and the fine-tuned GO-KGC model,
running in [Ollama](https://ollama.com), writes `kg.ttl` (the graph) and `prov.ttl` (where
in the text each triple was found). The model comes ready-made from Hugging Face
([FinaPolat/Qwen3-8B-GO-KGC-joint-gguf](https://huggingface.co/FinaPolat/Qwen3-8B-GO-KGC-joint-gguf)),
so there is nothing to convert or quantize.

The app is a thin layer over `pipeline.py`: the same windows, prompts, grounding,
merging, candidate retrieval, linking and RDF output. Only the model runs in Ollama.

- [For users](#for-users): install, run
- [For maintainers](#for-maintainers): make the quantizations, evaluate them, publish them

---

## For users

Installing Ollama, managing the model, and running `kg_app.py`, `kg_app_ui.py` and the
demo with the example files: see [`docs/apps.md`](apps.md).

## What the Ollama backend keeps the same as vLLM

`go_kgc/ollama_client.py`, used by `go-kgc run --api ollama --model <name>`:

- **The exact prompt.** The messages are written in Qwen3's chat format, ending in the
  empty think block (`enable_thinking=False`), and sent with Ollama's raw mode. This is
  exactly what vLLM fed the model, independent of any template. The `template` in the
  Hugging Face repo renders the same string (checked with Go's `text/template`), so
  `ollama run` from the terminal and `--ollama_prompt_format template` agree.
- **Greedy decoding**: temperature 0, plus two Ollama defaults that differ from vLLM
  switched off: `repeat_penalty` 1.1 becomes 1.0, and `top_k` 40 becomes 1.
- **Context**: `num_ctx` 10240 (vLLM's `--max-model-len`) goes with every request.
  Ollama's default of 2,048 to 4,096 tokens would cut the prompts without an error. The
  1_Airport prompts are at most ~1,700 tokens.
- **Cache**: answers go to `ollama_cache.jsonl`, keyed by the model's digest, the prompt
  and the options. A rerun sends only what is missing, and a new upload of the model
  doesn't reuse stale answers.
- **Before the first request**, the app checks that Ollama is reachable and pulls the
  model if it is missing. `-- --no_pull` stops instead.
- **Concurrency** defaults to 4. Ollama answers `OLLAMA_NUM_PARALLEL` requests at a time
  and queues the rest.

The only real difference is the quantized weights, which is why each version is evaluated
before it is published.

---

## For maintainers

Three steps, from the repository root. `quantization/` is maintainer tooling, not part of the app.

```bash
# 1. GGUFs: merge (if LoRA), check the chat template, convert, importance matrix, quantize
sbatch --export=ALL,HF_MODEL=FinaPolat/Qwen3-8B-GO-KGC-sft-joint-epoch1,STAGES=build quantization/quantize_gguf.sh

# 2. score each version on dev (on a machine with Ollama; see below)
MODEL_BASE=gokgc-local BASELINE=results/dev_<vLLM run> bash quantization/eval_quants.sh data/go-kgc/documents/dev

# 3. template, params, model card (with the table of step 2), upload
sbatch --export=ALL,HF_TOKEN=...,EVAL_TABLE=ollama_build/eval_table.md,STAGES=push quantization/quantize_gguf.sh
```

**`build`** writes `$WORK/upload/Qwen3-8B-GO-KGC-joint-{Q8_0,Q6_K,Q4_K_M}.gguf` (`WORK` is set at the top of the script):

- It downloads the model and merges a LoRA adapter into its base model.
- It stops if the model's chat template is not Qwen3's with thinking off, because the
  app's raw prompts would then differ from training.
- It clones llama.cpp and builds `llama-quantize` and `llama-imatrix`, with CUDA when
  `nvcc` is found. Load CMake first on Snellius: `module load 2024 CMake`.
- It converts to a bf16 GGUF (lossless) and quantizes from that.
- **Importance matrix** (`CALIB_FILES`, the training prompts in `data/go-kgc/prompts/`): `gguf_tools.py calibration` samples 150 training rows per file
  (extraction and linking) and writes them exactly as the model sees them, prompt and
  gold answer. `llama-imatrix` measures which weights those prompts use, and the K-quants
  keep those more precisely. This helps `Q4_K_M` most; `Q8_0` doesn't use it. Without
  calibration files the versions are made without one.
- If Ollama runs on the node, it also creates the local models `gokgc-local:<QUANT>`
  for step 2.
- Settings: `QUANTS`, `NAME`, `WORK`, `CHUNKS`, `CALIB_PER_FILE` (top of the script);
  the llama.cpp commit (`LLAMA_COMMIT`, default `7d9b931`, the released files) is
  recorded in `$WORK/llama_cpp_commit.txt`.

**`quantization/eval_quants.sh`** runs `kg_app.py` with each version over every category of the split,
with the linking data's dictionary. It scores each run with `evaluate.py --run_dir`
(`results/dev_ollama_<QUANT>/`). `quantization/summarize_eval.py` then writes one table to
`ollama_build/eval_table.md`, with the vLLM bf16 run as the first row when `BASELINE` is
given. Without `MODEL_BASE` it evaluates the published models (`hf.co/...`), e.g. to
check an upload.

**`push`** writes the Hugging Face repo files next to the GGUFs and uploads them all
(resumable) to `FinaPolat/Qwen3-8B-GO-KGC-joint-gguf`, creating the repo if needed:

- `template`: the Go chat template. Ollama takes it from the repo for `hf.co/` models;
  without it, it would guess one from the GGUF.
- `params`: greedy decoding, the stop tokens, `num_ctx` 10240, `num_predict` 4096.
- `README.md`: the model card, with the file table and, if step 2 ran, the scores.
- `Qwen3-8B-GO-KGC-joint.imatrix`, when one was used.

Keep the repo public (the default): users pull without an account. `PRIVATE=1` makes it
private, and then every user needs access.

**On a cluster**, the GGUF versions are served without Ollama, by llama.cpp's
`llama-server` (`serving/llamacpp/serve_gguf.sh`, see `docs/llamacpp.md`); that is how the
paper's quantization results were made. To check the Ollama path itself there: install
Ollama without root from the Linux archive at ollama.com/download (see `docs/apps.md`),
start it on a GPU node with `ollama serve &`, keep its models out of `$HOME` with
`OLLAMA_MODELS=$TMPDIR/ollama`, and run `quantization/eval_quants.sh`. For faster
evaluation, set `OLLAMA_NUM_PARALLEL=8` and pass `CONCURRENCY=8`.

**A new model version**: run the same three steps with the new `<hf_model>`. Each upload
replaces the files of the same name. Users get the new weights after `ollama pull` (or by
removing the old model). The app's cache notices the new digest.

## Tests

```bash
python tests/test_ollama.py
```

This runs against a fake Ollama server, so it needs no Ollama, model or network. It
covers the default model pulled from Hugging Face once (and not again), `--quant`, linking
through mocked Wikipedia and Wikidata APIs (auto, wikidata, combined, offline, the search
cache), the
raw prompt and the greedy options of every request, and the app end to end: dictionary
linking, a pronoun linked through its name, the literal object, and every output file.
It also covers a rerun from the cache, retries on 503, the template route through
`/api/chat`, a run without linking, and a model that can't be pulled, `--no_pull` and an
unreachable server, all stopped before any request.