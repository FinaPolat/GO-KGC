# Installation by use case

GO-KGC separates the pipeline from the model. The `go-kgc` package (windowing,
prompts, linking, RDF output, evaluation) talks to a model server over HTTP, so it never
needs a GPU, PyTorch or vLLM itself. Only the model server, and training, need GPU
software. Each GPU task has its own environment with the versions of the reported runs.

## Which install you need

| Use case | Hardware | Python environment | Model server |
|---|---|---|---|
| **Build a KG locally** (laptop, workstation) | CPU, or any GPU Ollama supports | `pip install -e ".[app]"` | [Ollama](https://ollama.com) with a GGUF model (Q4_K_M, Q6_K or Q8_0) |
| **Batch runs on a server with the GGUF models** | GPU recommended; CPU works | `pip install -e .` | llama.cpp: `serving/llamacpp/serve_gguf.sh` (built from source) |
| **Full-precision model** | GPU, about 24 GB (bf16, 8B) | `pip install -e .` | vLLM in its own environment: `serving/vllm/requirements.txt` |
| **OpenAI baseline** | none | `pip install -e .` | none; set `OPENAI_API_KEY` |
| **Evaluation** (scoring predictions, the result tables and figures; includes matplotlib) | CPU | `pip install -e ".[eval]"` | none |
| **Training** | GPU (A100 40/80 GB for 8B, LoRA, bf16) | own environment: `training/requirements.txt` | none |
| **Quantization** | GPU for the importance matrix; CPU works, slowly | `quantization/requirements.txt` + llama.cpp's converter requirements | none |

The package with its dependencies takes about 100 MB: rdflib, aiohttp, requests, bm25s,
numpy, nltk. It contains no PyTorch or CUDA packages. After installing, run once:

```bash
python -m nltk.downloader punkt_tab
```

## Local use with Ollama (no GPU needed)

On macOS or Linux, `bash scripts/quickstart.sh` does all of this in one command and prints
how long each step took (README, "Quick start"). By hand:

```bash
pip install -e ".[app]"                          # from the repository folder
python -m nltk.downloader punkt_tab
ollama serve &                                   # if Ollama is not already running
python apps/kg_app.py examples/docs/ --schema examples/ontology/ \
       --dictionary examples/entities.json --out my_kg
```

The model (`hf.co/FinaPolat/Qwen3-8B-GO-KGC-joint-gguf:Q4_K_M` by default; `--quant Q6_K`
or `--quant Q8_0` for the larger versions) is pulled on first use. The pipeline sends the
prompts in Qwen3's chat format with thinking turned off, decodes greedily and sets
`num_ctx` to 10240, the same settings as the evaluated runs.

How to install Ollama, manage the model versions, and run the apps with the example
files: [`docs/apps.md`](apps.md).

### Memory (estimates; to be replaced by measurements)

| Quantization | Model file | + context (10,240 tokens, f16 KV cache) | RAM or VRAM, roughly |
|---|---|---|---|
| Q4_K_M | ~5.0 GB | ~1.5 GB per parallel request | ~7 GB |
| Q6_K | ~6.7 GB | ~1.5 GB | ~8.5 GB |
| Q8_0 | ~8.7 GB | ~1.5 GB | ~10.5 GB |

The context figure is for Qwen3-8B (36 layers, 8 KV heads of dimension 128): about 147 KB
per token. Ollama keeps one cache per parallel request (`OLLAMA_NUM_PARALLEL`). With 8 GB
of RAM, use Q4_K_M and one request at a time (add `-- --concurrency 1` to the `kg_app.py` command).

On a CPU the pipeline works but is slow. Each document needs several extraction windows
plus one linking prompt per entity mention.

## GPU environments

The training and vLLM environments pin the versions of the reported runs. They pin
different torch versions, so they need separate environments:

| Environment | Key versions |
|---|---|
| Training (`training/requirements.txt`) | torch 2.12.1 (CUDA 13.0), transformers 5.12.1, trl 1.6.0, peft 0.19.1, accelerate 1.14.0, datasets 5.0.0 |
| vLLM serving (`serving/vllm/requirements.txt`) | vLLM 0.27.1 (torch 2.13.0, CUDA 13.0), transformers 5.16.1 |
| llama.cpp serving and quantization | llama.cpp commit `7d9b931`, built with CUDA by the scripts (for a CPU-only build by hand, leave out `-DGGML_CUDA=ON`) |