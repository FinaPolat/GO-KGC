# GO-KGC: inference
 
GO-KGC (Grounded Ontology-based Knowledge Graph Construction from Text) extracts a
knowledge graph from text that conforms to a given ontology. Every entity, relation
and literal is grounded in a textual anchor, and every subject and object is typed
with the most specific class in the ontology hierarchy.
 
These scripts run models on the dev and test prompts and write their predictions to
JSONL files for evaluation:
 
- **Our own models** (GO-KGC checkpoints on the Hugging Face Hub): a vLLM server runs as
  one Slurm job, and a client job sends it every prompt.
- **OpenAI models** (baselines): one Slurm job sends every prompt to the OpenAI API. See
  [OpenAI models](#openai-models).
Both write the fields that evaluation scripts reads, so their predictions are scored the
same way.
 
## Files
 
| File | Role |
|---|---|
| `serve_vllm.sh` | Starts a vLLM OpenAI-compatible server for one model on one GPU, and records where it runs in `server_registry/`. |
| `batch_client_inference.sh` | Waits for the server, then runs the client on every `.jsonl`/`.json` file in an input folder. |
| `async_client_inference.py` | Sends the prompts of one file to the server, many at a time, and writes the predictions. Reads the server's address and model name from the server info file. |
| `run_openai_inference.sh` | Runs every `.jsonl` file in an input folder through an OpenAI model. |
| `run_openai_inference.py` | Sends the prompts of one file to the OpenAI API, many at a time, and writes the responses. |
 
All files sit in the root of this repo. Submit every job from the repo root, so the
jobs find the scripts and the same `server_registry/` folder.
 
## Environment
 
- **Server:** the vLLM environment `~/.oskgc_vllm_new` (activated by `serve_vllm.sh`).
- **Client:** `~/.venv`, with `aiohttp` and `datasets`.
- **Hardware:** one A100 on Snellius (`gpu_a100` partition) for the server. The client
  needs no GPU and runs on the default partition.
- **Access:** the models are on the Hugging Face Hub. Set `HF_TOKEN` if the repos are
  private.
- **OpenAI models:** `~/.venv` also needs the `openai` package, and the API key must be
  set up (see [API key](#api-key)). These jobs need no GPU.
## Inputs
 
Use the prompt files of the dataset release, `data/go-kgc/prompts/extraction/<split>.jsonl`
and `data/go-kgc/prompts/linking/<split>.jsonl`. Each extraction row has `index`,
`category`, `messages` (system + user turn) and `completion` (the gold answer); each
linking row has a `mention_id` and the same fields. The rebuilt full files
(`build/full/<split>_full.jsonl`) also work, since they contain the same fields.

The batch job runs every `.jsonl` and `.json` file in the input folder, so put only
the files you want to run there (the release's prompt folders also hold `train.jsonl`).
Links are enough:

```bash
mkdir -p eval_inputs extraction_only linking_only
ln -s ../data/go-kgc/prompts/extraction/test.jsonl eval_inputs/test_extraction.jsonl
ln -s ../data/go-kgc/prompts/linking/test.jsonl    eval_inputs/test_linking.jsonl
ln -s ../data/go-kgc/prompts/extraction/test.jsonl extraction_only/test_extraction.jsonl
ln -s ../data/go-kgc/prompts/linking/test.jsonl    linking_only/test_linking.jsonl
```

```
eval_inputs/
├── test_extraction.jsonl -> ../data/go-kgc/prompts/extraction/test.jsonl
└── test_linking.jsonl    -> ../data/go-kgc/prompts/linking/test.jsonl
```

## Running our models (vLLM)
 
1. **Start a server per model.** Give each server its own port so several can run at
   once, even if Slurm puts them on the same node:
```bash
cd ~/inference
sbatch serving/vllm/serve_vllm.sh FinaPolat/Qwen3-8B-GO-KGC 8001
```
   Usage: `sbatch serving/vllm/serve_vllm.sh <hf_model> [port] [served_name]`. The port defaults
   to 8000, and the served name (what clients must send as `model`) defaults to the
   Hub name. Each job writes `server_registry/server_info_<JOB_ID>.json` with the
   node, port, model and served name.
 
2. **Start a client per server**, using the job IDs that `sbatch` printed. Use one
   output folder per model:
```bash
sbatch --dependency=after:<JOB1> evaluation/component/batch_client_inference.sh eval_inputs predictions/GO-KGC-joint-epoch1 server_registry/server_info_<JOB1>.json
```
 
   Usage: `sbatch evaluation/component/batch_client_inference.sh <input_dir> <output_dir> <server_info.json>`.
   The server info file is the only link to the server: the node, port and model name
   all come from it, so a model name is never typed by hand and cannot mismatch.
   The client job can be submitted right away. It waits up to about 3.5 hours for the
   server info file, then up to 30 minutes for the model to load, and checks that the
   server actually serves the recorded model before sending any prompts.
 
3. **Stop the servers** once the client jobs have finished (`scancel <JOB_ID>`).
   Otherwise each server holds its GPU until its 1.5-hour limit.
To run the client by hand on one file:
 
```bash
python evaluation/component/async_client_inference.py \
    --input_file  data/go-kgc/prompts/extraction/dev.jsonl \
    --output_file predictions/GO-KGC-sft-epoch1/dev_messages_predictions.jsonl \
    --server_info server_registry/server_info_<JOB1>.json
```
 
Without `--server_info`, it uses the `VLLM_URL` environment variable and needs
`--model_name`.
 
## Decoding (vLLM)
 
Decoding is greedy: `temperature 0`, with `top_p 1.0`, `top_k -1` and `min_p 0` set
explicitly so the model's own sampling defaults cannot apply. Thinking mode is off
(`enable_thinking: False`), as in training. The output limit is 4,096 tokens, and the
server's context length is 8,192 tokens (prompts are at most about 2,500 tokens).
 
Greedy decoding makes runs reproducible, and differences between checkpoints are not
sampling noise. vLLM can still differ from run to run in rare cases, because the
grouping of requests on the GPU can change floating-point rounding. In practice this
has a negligible effect on scores.
 
## Extraction Outputs (vLLM)
 
For each input file `<stem>.jsonl`, the output folder gets
`<stem>_predictions.jsonl`, one row per prompt:
 
| Key | Content |
|---|---|
| `index` | the sample ID, e.g. `1_Airport_dev_3`; join on this with the full file for spans and `relation_cue` |
| `category` | e.g. `1_Airport` |
| `prediction` | the raw model output (a JSON string if all went well) |
| `target` | the gold `completion` from the input file |
| `model` | the model name sent to the server (from the server info file) |
| `finish_reason` | `stop` for a normal end, `length` if the output was cut off at 4,096 tokens |
 
Rows are written in the order requests finish, not in input order.
 
When a file has been fully processed, the batch job writes
`<output_dir>/.done/<input file>.done`.
 
## Failures and re-runs (vLLM)
 
- **Retries.** A request that fails is retried up to 5 times, with growing waits.
- **Requests that still fail** are not written to the predictions file. They go to
  `<stem>_predictions.jsonl.errors.jsonl`, the client exits with code 1, and that
  input file gets no done marker.
- **Re-running.** Submit the batch job again with the same arguments. Files with a
  done marker are skipped. For the others, rows already in the predictions file are
  skipped and only the missing ones are sent. Leftover `"ERROR: ..."` rows from older
  versions of the client are retried too.
- **Starting over.** To run a file again from scratch, delete its predictions file
  and its done marker.
## Settings (vLLM client)
 
Environment variables for the client, which `batch_client_inference.sh` passes
through:
 
| Variable | Default | Meaning |
|---|---|---|
| `CONCURRENCY` | 24 (batch job), 32 (client alone) | requests sent at the same time |
| `MAX_TOKENS` | 4096 | output limit per request |
| `MAX_RETRIES` | 5 | attempts per request |
| `BACKOFF_BASE` | 1.5 | growth factor of the wait between retries |
| `CLIENT` | `evaluation/component/async_client_inference.py` | client script used by the batch job |
| `REGISTRY_DIR` | `$SLURM_SUBMIT_DIR/server_registry` | where `serve_vllm.sh` writes the server info |
 
For example: `sbatch --export=ALL,CONCURRENCY=48 evaluation/component/batch_client_inference.sh ...`
 
## Timing (vLLM)
 
With the previous models, one server handled about 2 prompts per second at
concurrency 24 (1,165 prompts in 609 s), after about a minute of model loading. The
990 dev prompts should therefore take about 8–10 minutes per model, plus a similar
time per 1,000 test prompts.
 
## After inference
 
- **Check the client's last line.** It reports how many outputs were cut off at the
  token limit. A fine-tuned model should almost never reach it. Many cut-off outputs
  usually mean the model is repeating itself.
- **Score the predictions.** Use the evaluation script on dev for every epoch, choose
  the best epoch on dev only, and report that epoch's test scores.

## OpenAI models
 
`run_openai_inference.sh` runs every `.jsonl` file in an input folder through an OpenAI
model, using `run_openai_inference.py`. It runs on the CPU partition (`rome`), since API
calls need no GPU.
 
### API key
 
The job uses `OPENAI_API_KEY` if it is set in the shell you submit from, and otherwise
reads the key from `~/.openai_api_key`. An old key left in your shell therefore
overrides the file.
 
Store the key once in the file, without it appearing on screen or in your shell history:
 
```bash
read -s -p "OpenAI API key: " KEY && echo
umask 077 && printf '%s\n' "$KEY" > ~/.openai_api_key && unset KEY
chmod 600 ~/.openai_api_key
```
 
To replace a key, run the same commands again. Then remove any
`export OPENAI_API_KEY=...` line from `~/.bashrc`, `~/.bash_profile` or `~/.profile`
(`grep -n OPENAI_API_KEY ~/.bashrc ~/.bash_profile ~/.profile` finds them), and run
`unset OPENAI_API_KEY` in your current shell.
 
Never write the key in a script or in a command like `export OPENAI_API_KEY=sk-...`: the
shell saves commands in its history file. Revoke any key that ended up there on the
OpenAI dashboard.
 
### Running
 
```bash
sbatch evaluation/component/run_openai_inference.sh <input_dir> <output_dir> <model> [id_field] [json]
```
 
| Argument | Meaning |
|---|---|
| `<input_dir>` | Folder with the `.jsonl` prompt files to run. Every `.jsonl` in it is run. |
| `<output_dir>` | One folder per model and task, e.g. `predictions/gpt-6-luna`. |
| `<model>` | OpenAI model name, e.g. `gpt-6-luna`. |
| `[id_field]` | Field holding each row's unique ID. Default `index`. Use `mention_id` for files with one row per entity mention. |
| `[json]` | `1` (default): JSON mode, for the extraction prompts. `0`: plain text, for prompts whose answer isn't JSON, such as entity linking. |
 
Extraction (one row per text, JSON answer):
 
```bash
sbatch evaluation/component/run_openai_inference.sh extraction_only predictions/gpt-6-luna-extraction gpt-6-luna
```
 
Entity linking (one row per mention, answer is a page ID or "None of the candidates"):
 
```bash
sbatch evaluation/component/run_openai_inference.sh linking_only predictions/gpt-6-luna-linking gpt-6-luna mention_id 0
```
 
**Why the ID field matters.** The ID tells the script which rows are already done when a
run resumes, so it must be unique per row. If two rows share an ID, the script stops
before sending anything, and says which option to use. For the linking files, `index`
is the text's ID and repeats once per mention. `mention_id`
(`<index>@<start>-<end>`, the mention's character span) is unique and doesn't depend on
the row order.
 
**Why JSON mode must be off for linking.** OpenAI's JSON mode only accepts prompts that
mention JSON, and it forces the answer into a JSON object. The linking prompt asks for a
bare page ID, so with JSON mode on the requests would be rejected or reshaped.
 
Optional settings, set in front of `sbatch`:
 
| Variable | Default | Meaning |
|---|---|---|
| `CONCURRENCY` | 16 | requests sent at the same time; lower it if many retries show HTTP 429 (rate limit) |
| `MAX_OUTPUT_TOKENS` | 4000 | output limit per request |
| `TEMPERATURE` | 0 | sampling temperature (`-1` to not send one) |
| `MAX_RETRIES` | 5 | attempts per request |
 
For example: `sbatch --export=ALL,MAX_OUTPUT_TOKENS=16000 evaluation/component/run_openai_inference.sh ...`. Some clusters
don't pass such variables on to the job. If a setting doesn't seem to take effect,
check the settings line at the top of the job log.
 
Before sending anything, the job checks that the compute node can reach
`api.openai.com`, and stops right away with a clear error if it can't.
 
### Reasoning models
 
- **Output limit.** Models that reason before answering (such as the GPT-5 family) count
  their hidden reasoning toward `MAX_OUTPUT_TOKENS`, so 4,000 can run out before the
  answer is written. Use `MAX_OUTPUT_TOKENS=16000` for them.
- **Temperature.** Some reject `temperature`. The script then drops it automatically and
  prints a warning, which means decoding is not greedy. Note this when you report their
  results.
### Outputs
 
For each input file `<stem>.jsonl`, the output folder gets:
 
| File | Content |
|---|---|
| `<stem>_<model>_responses.jsonl` | One row per answered prompt. |
| `<stem>_<model>_responses.errors.jsonl` | Requests that still failed after all retries; retried on the next run. |
 
Each response row keeps every input field except `messages` (so `index`, `category`,
`completion`, and for linking `mention_id`, `gold_pageid`, `label_type` and
`candidates`), plus:
 
| Key | Content |
|---|---|
| `prediction` | the raw model text, as for the vLLM client |
| `target` | the gold answer, copied from the input's `completion` |
| `finish_reason` | `length` if the response was cut off at `MAX_OUTPUT_TOKENS`, otherwise `stop` |
| `answer` | in JSON mode the parsed JSON, otherwise the raw text |
| `output_text` | the raw model text (same as `prediction`) |
| `model`, `usage`, `latency_sec` | model name, token counts and time per request |
 
A response cut off at `MAX_OUTPUT_TOKENS` is saved as is, with `finish_reason: length`
(and `answer: null` in JSON mode), and not retried: a retry would be cut off at the same
point.
 
### Failures and re-runs
 
- **Retries.** A failed request is retried up to 5 times, with growing waits. Requests
  that still fail go to the `.errors.jsonl` file, and the script exits with code 1.
- **Completeness check.** After each file, the job prints `[Check] N of M rows answered`,
  and ends with an error if any file is incomplete.
- **Re-running.** Submit the same command again. Rows already in the responses file are
  skipped, and only the missing ones are sent.
- **Starting over.** To run a file again from scratch, delete its responses file.

### OpenAI API Cost

- **Anchoring** 4.43 USD - spent during the development of the anchoring annotation pipeline
- **Extraction** 1.75 USD - test time
- **Extraction** 0.85 USD - test time