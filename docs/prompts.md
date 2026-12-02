# Changing the prompts

The model is trained on exact prompts, and the pipeline sends it the same prompts. A
change to the templates therefore means: new prompt files, a model trained on them, and
the pipeline building the same new prompts.

## Where the prompts are

| File | Contents | Used for |
|---|---|---|
| `go_kgc/prompts.py` | `SYSTEM_PROMPT`, `EXTRACTION_TEMPLATE`, `LINKING_TEMPLATE`, the candidate format | the pipeline and the apps |
| `go_kgc/schema_verbalizer.py` | the ontology as text in the extraction prompt | both (one copy) |
| `dataset_construction/5_extraction_prompts/compile_extraction_prompts.py` | its own copy of `SYSTEM_PROMPT` and the extraction template | the training and evaluation prompt files |
| `dataset_construction/6_linking/compile_linking_prompts.py` | its own copy of `SYSTEM_PROMPT` and the linking template | the same, for linking |

The templates use `string.Template` placeholders (extraction: `$text`, `$schema_block`; linking:
`$text`, `$anchor_text`, `$mention`, `$entity_type`, `$candidates`);
keep them when editing. `tests/test_prompts.py` checks that the copies agree and that the
pipeline builds exactly the training prompts.

## Steps

**1. Edit the templates** in all three files the same way, then check:

```bash
python tests/test_prompts.py --data build/full/dev_full.jsonl
```

It must say `PASS`: the pipeline then builds exactly the prompts the model will be trained on.

**2. Rebuild the prompt files** into a folder of their own; the release's files stay as they
are. This needs the dataset in `data/go-kgc/` and the rebuild in `build/` (once:
`python dataset_construction/7_release/assemble_release.py --release data/go-kgc --dbpedia data/dbo.ttl --out build/release`):

```bash
bash scripts/rebuild_prompts.sh build/prompts/v2
```

It writes `extraction/{train,dev,test}.jsonl` and `linking/{train,dev,test}.jsonl` with the
samples `train_sampled.jsonl` (3,000) and `dev_sampled.jsonl` (500), in the layout of the
dataset's `prompts/` folder, and lists which files changed compared with the release. With
unchanged templates, every file equals the release's byte for byte (checked).

**3. Train** on them (`docs/training.md`):

```bash
sbatch --export=ALL,PROMPT_DIR=build/prompts/v2,RUN_NAME=Qwen3-8B-GO-KGC-sft-joint-prompts-v2 training/run_sft.sh
```

**4. Evaluate** with the new test prompts for the components, and the pipeline as usual
(it builds the new prompts itself):

```bash
mkdir -p eval_inputs_v2
ln -sf ../build/prompts/v2/extraction/test.jsonl eval_inputs_v2/test_extraction.jsonl
ln -sf ../build/prompts/v2/linking/test.jsonl    eval_inputs_v2/test_linking.jsonl
M=Qwen3-8B-GO-KGC-sft-joint-prompts-v2-epoch1
S=$(sbatch --parsable -t 02:30:00 serving/vllm/serve_vllm.sh FinaPolat/$M)
sbatch -t 02:00:00 --dependency=after:$S evaluation/component/batch_client_inference.sh \
    eval_inputs_v2 predictions/$M server_registry/server_info_$S.json
sbatch -t 02:00:00 --dependency=after:$S scripts/slurm/run_gokgc.sh --split data/go-kgc/documents/test \
    server_registry/server_info_$S.json kg_out/test_$M -- --config configs/pipeline/go-kgc.yaml
```

Score them as in [reproducing.md](reproducing.md#2-evaluation), with `--linking_gold build/prompts/v2/linking/test.jsonl`.

## Keep in mind

- **The released models expect the original prompts.** `go_kgc/prompts.py` is used by the
  pipeline and the apps for every model, so with changed templates the released models get
  prompts they were not trained on, which lowers their scores. Keep the changed version on a
  branch of its own, or restore the original templates before running the released models.
- **The answer formats are part of the prompts.** If a template asks for a different JSON
  shape or linking answer, `training/parsing.py` (sanity check) and `evaluation/evaluate.py`
  must read it too.
- **Extraction and linking are independent.** A change to one template only changes that
  task's files; `rebuild_prompts.sh` lists which files differ.