# AEVS on the GO-KGC test set

[AEVS](https://github.com/yyz-nbt/AEVS) (Anchor-Extraction-Verification-Supplement) extracts
triples grounded in anchors of the text with an LLM and a relation schema. `run_aevs.py` runs
the authors' code, unchanged, on the 2,101 GO-KGC test texts and writes its triples as
predictions that `evaluation/evaluate.py` scores like GO-KGC's independent evaluation.

## Steps

From the repository root on Snellius, with AEVS next to it:

```bash
git clone https://github.com/yyz-nbt/AEVS.git ../AEVS
git -C ../AEVS checkout 9c4a5b1           # the version used here (7 January 2026)
pip install openai tqdm numpy sentence-transformers   # in the client environment (~/.venv)
# the deduplication model, downloaded once on the login node (compute nodes may be offline)
python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"

M=Qwen/Qwen3-8B
S=$(sbatch --parsable -t 03:00:00 serving/vllm/serve_vllm.sh $M)
R=$(sbatch --parsable -p rome -c 8 --mem=16G -t 03:00:00 --dependency=after:$S \
      -o logs/aevs_Qwen3-8B_%j.out --wrap "export OMP_NUM_THREADS=1 && \
      source $HOME/.venv/bin/activate && \
      python benchmarks/aevs/run_aevs.py --aevs ../AEVS \
          --server_info server_registry/server_info_$S.json \
          --source data/go-kgc/data/test.jsonl --out baselines/AEVS_Qwen3-8B")
sbatch -p rome -n 1 -c 1 --mem=1G -t 00:05:00 --dependency=afterany:$R --wrap "scancel $S"

# when it has finished
python evaluation/evaluate.py --predictions baselines/AEVS_Qwen3-8B/test_predictions.jsonl \
    --source data/go-kgc/data/test.jsonl --output_dir results/AEVS_Qwen3-8B/independent_test

# GO-KGC 8B on the same texts (its independent evaluation, docs/reproducing.md)
python evaluation/evaluate.py \
    --predictions predictions/Qwen3-8B-GO-KGC-sft-joint-plus1-cont-epoch2/test_extraction_predictions.jsonl \
    --source data/go-kgc/data/test.jsonl --hierarchy_xml data/go-kgc/ontology/hierarchy.xml \
    --output_dir results/Qwen3-8B-GO-KGC/test_extraction
```

- **A first test:** `--categories 1_Airport --limit 5` runs 5 texts of one category.
- **Another model:** an OpenAI model with `--base_url https://api.openai.com --model <name>`
  (the key in `OPENAI_API_KEY`) instead of `--server_info`; a GGUF on `serve_gguf.sh` works
  as `serve_vllm.sh`.
- **Runs that stop:** run the same command again; categories that finished are skipped.
- **Time:** AEVS sends one text at a time, two requests per text; the 57 categories run 8 at
  a time (`--workers`), so the server sees about 8 requests at once. Expect one to two hours.
- **The client job's environment:** `--wrap` activates the environment with the AEVS
  packages; change `$HOME/.venv` if yours is elsewhere. If the client stops early, the
  `scancel` job still stops the server.

## Results

The 2,101 test texts, scored by `evaluation/evaluate.py`. AEVS: its released code with the
base model Qwen3-8B; GO-KGC 8B: [FinaPolat/Qwen3-8B-GO-KGC](https://huggingface.co/FinaPolat/Qwen3-8B-GO-KGC),
fine-tuned from the same base model. Both get the same relations per category. Scores in %.

| Metric | AEVS (released code, Qwen3-8B) | GO-KGC 8B |
|---|---|---|
| Triples, Partial F1 | 87.0 | **96.9** |
| Triples, Strict F1 | 81.4 | **96.1** |
| Triples, Exact F1 (P / R) | 55.2 (54.9 / 55.6) | **91.1** (90.8 / 91.5) |
| Anchor detection F1 | 60.2 | **93.6** |
| Anchor recall: entity / relation / literal | 88.4 / 15.6 / 71.7 | **97.2 / 87.0 / 97.8** |
| Relation in the ontology | 98.1 | **99.9** |
| Typing F1 / fully conformant triples | n/a (no types) | 93.4 / 98.2 |
| LLM calls per text | 2 | 1 |

Where the gold triples go (spurious: share of the predicted triples):

| | AEVS | GO-KGC 8B |
|---|---|---|
| Correct | 55.6 | 91.5 |
| Wrong (some element differs) | 34.5 | 6.7 |
| Reversed | 6.1 | 1.0 |
| Missed | 3.8 | 0.8 |
| Spurious | 5.2 | 1.6 |

- **AEVS finds most facts but not in the gold's form.** The gap grows from Partial (10 points)
  to Strict (15) to Exact (36). AEVS keeps values as the text writes them: dates not
  normalized (*February 18, 1776* for 1776-02-18), units kept (*252000 millimetres* for
  252000), articles and extra words (*the United States*, *station wagon style body*). It also
  confuses relations the ontology distinguishes: `country` → `isPartOf` (61 triples),
  `associatedBand` → `associatedMusicalArtist` (27), `club` → `formerTeam` / `currentClub` /
  `currentTeam`, `runwayLength` → `runwayLengthMetre` / `runwayLengthFeet`.
- **GO-KGC's remaining errors are mostly relations** (42% of its wrong triples, mainly
  `country` → `location` and `region` ↔ `country`), rarely the form of a value.
- **Relation anchors:** AEVS grounds a relation by its name when it finds no phrase in the
  text (`launchSite`, `foundingDate`), which is not a span of the text; this explains its
  relation anchor recall of 15.6 and most of its predicted anchors not found in the text.
  Its entity anchors (88.4) are the fairer comparison.
- **What the comparison measures:** GO-KGC was trained on these ontologies and the dataset's
  conventions; AEVS is prompted without training. The gap is what fine-tuning on the target
  ontology gives over a prompted multi-step pipeline on the same base model, with half the
  LLM calls.

## What the script does, and what it does not change

- **AEVS's code and settings** are used as they are: its prompts, temperature 0.3, at most
  2,000 tokens per answer (3,000 for extraction), its restoration check and its semantic
  deduplication (threshold 0.9, with `all-MiniLM-L6-v2` from sentence-transformers; without
  the package AEVS falls back to exact deduplication only).
- **Thinking off** for Qwen3 models: every request adds `enable_thinking: false`, as GO-KGC's
  and the base models' requests do (`--thinking` leaves the model's default). This is the only
  change to AEVS's request, made by replacing its `LLMClient.chat` at run time.
- **Input per category:** the category's test texts, one per line, and a schema CSV with the
  category's relations, the relations GO-KGC's prompt gets. AEVS's schema is a list of
  relations with a definition: AEVS's own WebNLG definition when it has the relation
  (`schemas/webnlg_schema.csv`), otherwise written from the name ("The 1st runway length feet
  of the subject entity is the object."), each followed by the relation's domain and range.
  AEVS's schema has no classes, so it gets no type hierarchy.
- **Output:** AEVS's final triples (stage 3), with the anchor words of the same triple from
  its grounded extraction (stage 2). AEVS predicts no types, so `subject_type` and
  `object_type` are empty.

## Reading the scores

- **Comparable with GO-KGC:** the triple scores (Partial, Strict, Exact), anchor detection,
  and `schema.relation_ok_rate` (the share of triples whose relation is in the ontology).
- **Not comparable:** typing F1, structural similarity and `schema.conformant_rate`, which
  need types; for AEVS they are 0 by construction. Report its relation conformance instead.
- **Relation anchors:** when AEVS does not find a relation phrase in the text, its grounding
  falls back to the relation's name (e.g. `1stRunwayLengthFeet`), which is not a span of the
  text; these count as wrong relation anchors.

## Notes on the released AEVS code

- The published code implements anchor discovery, grounded extraction and restoration
  verification. It has no supplement step (the "S" in AEVS: extra extraction for anchors that
  no triple covers), and it makes two LLM calls per text, while the paper reports 2.83–4.28.
  The results here are those of the released code.
- `run.py` defines the `--no-schema` option twice, so `python run.py ...` stops with an
  argparse error; `run_aevs.py` calls AEVS's `AEVSPipeline` directly, with the settings
  `run.py` would use.