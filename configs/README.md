# Run configurations

`configs/pipeline/*.yaml` hold the pipeline settings of each of our experiments. Pass
one with `--config`. Options given on the command line override the file. The inputs, the
ontology, `--out_dir` and the server (`--server_info`, which serving/ writes) stay on the
command line, because they change from run to run.

```bash
python -m go_kgc.pipeline run data/go-kgc/documents/test/docs/1_Airport \
    --ontology data/go-kgc/documents/test/ontologies/1_Airport \
    --server_info server_registry/server_info_<JOB>.json \
    --config configs/pipeline/go-kgc.yaml --out_dir kg_out/test/1_Airport
```

The Slurm scripts pass everything after `--` to the pipeline, so
`sbatch scripts/slurm/run_gokgc.sh --split data/go-kgc/documents/test <server_info> kg_out/test -- --config configs/pipeline/go-kgc.yaml`
runs a whole split.

| Experiment | Config | Model server |
|---|---|---|
| GO-KGC, full precision (main results) | `go-kgc.yaml` | `serving/vllm/serve_vllm.sh FinaPolat/Qwen3-8B-GO-KGC` |
| GO-KGC 14B / 32B | `go-kgc.yaml` | `serve_vllm.sh FinaPolat/Qwen3-14B-GO-KGC-sft-joint-epoch1` (1 GPU) / `...-32B-...` (2 GPUs) |
| Qwen3-8B, not fine-tuned | `go-kgc.yaml` | `serve_vllm.sh Qwen/Qwen3-8B` |
| Ablation: extraction-only + linking-only models | `go-kgc.yaml` + `--linking_server_info <linker>` | two vLLM servers |
| GO-KGC Q8_0 / Q6_K / Q4_K_M (quantization results) | `go-kgc_llamacpp.yaml` | `serving/llamacpp/serve_gguf.sh FinaPolat/Qwen3-8B-GO-KGC-joint-gguf:<QUANT>` |
| GO-KGC Q4_K_M on Ollama (modest hardware) | `go-kgc_ollama.yaml` | a local Ollama |
| GPT-6-luna baseline | `gpt-6-luna.yaml` | the OpenAI API |
| Open KB (all of Wikipedia) instead of the closed KB | `open_kb_wikipedia.yaml` | as for GO-KGC |
| Candidate ablation (5, 10, 20 shown) | `go-kgc.yaml` + `--top_k 5` / `--top_k 20` | as for GO-KGC |

Every run writes its resolved settings, including the config file, to `<out_dir>/report.json`.

Paths assume the Zenodo dataset is unpacked into `data/go-kgc/` (ignored by git). The
closed KB is `data/go-kgc/kb/entities.json`: the 96,715 Wikipedia pages that were candidates
for any mention of the dataset (see docs/local_kb.md).