# Serving the GGUF versions (`serve_gguf.sh`)

`serve_gguf.sh` is the GGUF counterpart of `serve_vllm.sh`. It serves a quantized GO-KGC
version from `FinaPolat/Qwen3-8B-GO-KGC-joint-gguf` with llama.cpp's `llama-server`, the
engine Ollama runs on. Scores measured this way are those of the models users run in the
app. The client side is unchanged: `batch_client_inference.sh`,
`async_client_inference.py`, and the pipeline's `--server_info` / `run_gokgc.sh` work with
it as with vLLM.

## Quick start

**The GO-KGC pipeline on a whole split** (long documents, as with vLLM). From the
repository root:

```bash
# 1. the server: its time limit must be LONGER than the pipeline job's (it starts first)
sbatch -t 04:00:00 serving/llamacpp/serve_gguf.sh FinaPolat/Qwen3-8B-GO-KGC-joint-gguf:Q8_0 8001
# -> Submitted batch job <JOB_ID>

# 2. the pipeline, right away (it waits for the server)
sbatch --dependency=after:<JOB_ID> scripts/slurm/run_gokgc.sh --split data/go-kgc/documents/dev server_registry/server_info_<JOB_ID>.json kg_out_gguf/dev/Q8_0 -- \
    --kb dictionary --dictionary data/go-kgc/kb/entities.json \
    --concurrency 16

# 3. cancel the server when the pipeline job is done
scancel <JOB_ID>
```

- `run_gokgc.sh` needs no change: it waits for the server info file, `/health` and
  `/v1/models` as with vLLM, and scores the split at the end. The job log still says
  "Waiting for the vLLM server"; that's only the message text.
- The scores go to `results/dev_Qwen3-8B-GO-KGC-joint-gguf-Q8_0/` (the served name, with
  `/` and `:` replaced), next to your vLLM run's `results/dev_<model>/`.
- **`-t 04:00:00`**: the server must outlive the pipeline job (3 hours). The server job
  starts first and spends time on download and loading, so with equal limits it stops
  before the pipeline job does. Every request after that fails, and those windows score as
  missed: whole categories at the end of the run come out empty. Check that the report's
  first line says `windows_failed_request 0`. If not, resubmit the same pipeline command
  against a new server; only the failed requests are sent again. The script's default of
  1:30 is sized for the per-text client below.
- **`--concurrency 16`** matches the server's 16 slots (`PARALLEL`); more requests would
  only wait in its queue.
- The server info file lands in `server_registry/` of the folder `serve_gguf.sh` is
  submitted from: here `server_registry/`, hence the path in step 2. To keep all
  info files in `server_registry/`, submit with
  `sbatch --export=ALL,REGISTRY_DIR=$PWD/server_registry ...` from anywhere else and give that path.

**Per-text inference** on the OSKGC prompts, with your usual client. From the inference
folder:

```bash
sbatch serving/llamacpp/serve_gguf.sh FinaPolat/Qwen3-8B-GO-KGC-joint-gguf:Q8_0 8001
sbatch --export=ALL,CONCURRENCY=16 --dependency=after:<JOB_ID> evaluation/component/batch_client_inference.sh <input_dir> predictions/GO-KGC-joint-gguf-Q8_0 \
    server_registry/server_info_<JOB_ID>.json
python evaluation/evaluate.py --predictions predictions/GO-KGC-joint-gguf-Q8_0/dev_messages_predictions.jsonl \
    --source build/full/dev_full.jsonl --hierarchy_xml data/go-kgc/ontology/hierarchy.xml \
    --output_dir results/GO-KGC-joint-gguf-Q8_0/dev
scancel <JOB_ID>
```

**Several versions at once** go on different ports, each with its own client or pipeline
job and output folder:

```bash
sbatch -t 04:00:00 serving/llamacpp/serve_gguf.sh FinaPolat/Qwen3-8B-GO-KGC-joint-gguf:Q8_0   8001
sbatch -t 04:00:00 serving/llamacpp/serve_gguf.sh FinaPolat/Qwen3-8B-GO-KGC-joint-gguf:Q6_K   8002
sbatch -t 04:00:00 serving/llamacpp/serve_gguf.sh FinaPolat/Qwen3-8B-GO-KGC-joint-gguf:Q4_K_M 8003
```

## Arguments and settings

```
sbatch serving/llamacpp/serve_gguf.sh <gguf> [port] [served_name]
```

| Argument | |
|---|---|
| `<gguf>` | a published version, `<repo>:<QUANT>` (e.g. `FinaPolat/Qwen3-8B-GO-KGC-joint-gguf:Q8_0`), or a local `.gguf` file, e.g. one from `quantization/quantize_gguf.sh` before publishing |
| `[port]` | default 8000; one port per server running at the same time |
| `[served_name]` | the name clients send as `model`; default `<gguf>` (for a file, its name without `.gguf`) |

Set in the environment when submitting (`sbatch --export=ALL,PARALLEL=8 serving/llamacpp/serve_gguf.sh ...`):

| Setting | Default | |
|---|---|---|
| `PARALLEL` | 16 | requests decoded at the same time; give the client the same `CONCURRENCY` |
| `CTX_PER_SLOT` | 10240 | tokens per request, as vLLM's `--max-model-len` |
| `LLAMA_DIR` | `/scratch-shared/$USER/gokgc_gguf/llama.cpp` | llama.cpp, from the quantization job |
| `GGUF_CACHE` | `/scratch-shared/$USER/gguf_cache` | downloaded versions, kept between jobs |
| `REGISTRY_DIR` | `server_registry/` in the folder you submit from | as for `serve_vllm.sh` |
| `VENV` | `~/.gokgc_gguf` | the quantization job's environment (only `huggingface_hub` is needed) |

Each slot reserves the cache for a full 10,240-token context, so `PARALLEL` depends on the
model size. On one A100 (40 GB), estimated from the architecture (the server log shows the
real numbers; an out-of-memory error there means `PARALLEL` is too high):

| Model | Cache per slot | Q4_K_M | Q6_K | Q8_0 |
|---|---|---|---|---|
| 8B | ~1.4 GB | 16 | 16 | 16 |
| 14B | ~1.6 GB | 16 | 12 | 8 |
| 32B | ~2.5 GB | 6 | 4 | needs 2 GPUs: 12 |

On 2 GPUs (`--gpus-per-node=2`; llama.cpp splits the layers over them), the 32B versions fit
20 (Q4_K_M), 16 (Q6_K) and 12 (Q8_0) slots, which is usually faster and cheaper overall than
one GPU with few slots. Give the client and the pipeline the same number
(`CONCURRENCY=<n>`, `-- --concurrency <n>`). The time limit is 1:30, an estimate for the per-text client on dev + test
with one version. For the pipeline on a whole split, submit the server with `-t 04:00:00`
(longer than the pipeline job's 3 hours), and adjust both after the first run.

## What the job does

1. **Downloads the version** (only that file) to `GGUF_CACHE`, or uses the local file.
2. **Builds `llama-server`** on its first run, for the A100, in `LLAMA_DIR`. It uses the
   same llama.cpp clone as the quantization job, and later jobs reuse the build. If two
   jobs start at once, one waits for the other's build.
3. **Starts the server**:
   - all layers on the GPU, `PARALLEL` slots of 10,240 tokens;
   - the model's own Qwen3 chat template (`--jinja`), so the client's
     `chat_template_kwargs: {"enable_thinking": false}` is applied;
   - raw answers in `message.content` (`--reasoning-format none`), as with vLLM.
4. **Checks before any client is told**: that the server serves the expected name, and that
   its template turns a GO-KGC prompt into exactly the training format (Qwen3, thinking
   off). If either check fails, the job stops with both prompts printed.
5. **Writes `server_info_<JOB_ID>.json`** in the same format as `serve_vllm.sh`, plus
   `engine` and `model_file`. Unlike `serve_vllm.sh`, this happens only after the checks;
   the client jobs wait for the file as they already do.

The server's log is `server_registry/llama_server_<JOB_ID>.log`. The job log shows the
lines to check:

```
Server is healthy after ...s
... offloaded 37/37 layers to GPU            <- the whole model on the GPU
... n_slots = 16, n_ctx_slot = 10240
OK: serves FinaPolat/Qwen3-8B-GO-KGC-joint-gguf:Q8_0 | prompt = Qwen3 format with thinking off, as in training
Server info written to server_registry/server_info_<JOB_ID>.json
```

## Differences from vLLM

- **Answers start with the empty think block.** `llama-server` echoes the template's
  `<think>\n\n</think>\n\n` into the content; vLLM returns only what the model generated.
  `evaluate.py` and the pipeline read these answers exactly as without the prefix, for
  extraction and linking (linking answers still count as exact), so the scores are not
  affected. Strip it before comparing raw outputs character by character.
- **Same decoding, different engine.** Greedy decoding with the quantized weights and
  llama.cpp's kernels. Differences from the bf16 vLLM run come from the quantization;
  batching changes the rounding slightly, in both engines.
- **The template is rendered by llama.cpp**, not by transformers. The check in step 4
  makes sure the result is identical.

## Tested

With a CPU build of `llama-server` and a tiny model carrying the real Qwen3 template of
`Qwen3-8B-GO-KGC-sft-joint-epoch1`:

- all of the job's flags are accepted;
- `enable_thinking: false` gives the training prompt, and leaving it out gives a different
  one;
- `async_client_inference.py`, `batch_client_inference.sh` (health and model checks
  included) and `pipeline.py --server_info` work unchanged;
- the job writes the server info file only after its checks.

Not tested there: the download from Hugging Face, the CUDA build and the speed on the A100.

## Troubleshooting

- **`windows_failed_request` above 0 in the report, and whole categories at the end of
  the run empty**: the server stopped (time limit) before the pipeline job finished. Give
  the server a longer limit than the pipeline, and resubmit the same pipeline command
  against a new server: answers already given are cached, so only the failed requests are
  sent, and the split is scored again.
- **`STOP: server check failed`**: the job prints what the server serves, or both prompts.
  A different prompt means the GGUF's embedded chat template is not Qwen3's; check the
  quantization job's template step.
- **`ERROR: llama-server stopped`**: the last lines of its log follow. A CUDA out-of-memory
  error means `PARALLEL` should be lower.
- **The client waits for the server info file for a long time**: the server is still
  downloading, building (first run only, about 10 minutes) or loading. Follow
  `server_registry/llama_server_<JOB_ID>.log`.
- **Slow, or fewer than 37/37 layers offloaded**: the model doesn't fully fit on the GPU;
  check `nvidia-smi` at the top of the job log, and lower `PARALLEL`.
- **Requests time out in the client** (`600 s`): more requests are waiting than there are
  slots. Set the client's `CONCURRENCY` to `PARALLEL`.