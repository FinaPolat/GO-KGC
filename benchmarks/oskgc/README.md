# OSKGC prompts on the GO-KGC test set

[OSKGC](https://github.com/HeraclesWang/OSKGC) is the benchmark GO-KGC's texts, triples and
type hierarchy come from: the GO-KGC test set is OSKGC's test set without two texts
(`3_Monument_test_11`, `3_Politician_test_4`), 2,101 texts. OSKGC's baselines prompt an LLM with
the category's ontology schema and one training example, in two settings:

- **joint:** one prompt returns the triples with their types,
  `[subject, relation, object]:(subject type, relation, object type), ...`;
- **pipeline:** three prompts, entity recognition, entity typing and relation selection.

The example is the most similar training text by SBERT (**sbert**) or a random one (**random**).
OSKGC's repository publishes the answers of seven LLMs in both settings with both selections
(`LLM_response/`). This folder scores them with GO-KGC's evaluation, and runs the joint prompt
with Qwen3-8B, GO-KGC's base model.

## Steps

From the repository root, with OSKGC next to it:

```bash
git clone https://github.com/HeraclesWang/OSKGC.git ../OSKGC
git -C ../OSKGC checkout b6a12ed          # the version used here (23 June 2025)
```

**1. The published answers** (CPU, a few minutes; no model needed): every model and setting,
converted to GO-KGC predictions and scored like GO-KGC's independent evaluation.

```bash
python benchmarks/oskgc/oskgc_to_gokgc.py --published ../OSKGC/LLM_response \
    --source data/go-kgc/data/test.jsonl --out baselines/OSKGC
for d in baselines/OSKGC/*/; do n=$(basename $d)
    python evaluation/evaluate.py --predictions $d/test_predictions.jsonl \
        --source data/go-kgc/data/test.jsonl --hierarchy_xml data/go-kgc/ontology/hierarchy.xml \
        --output_dir results/OSKGC_$n/independent_test > /dev/null
done
```

**2. Qwen3-8B with OSKGC's joint prompt** (one A100, about half an hour): the same base model as
GO-KGC 8B, prompted as OSKGC prompts its local models.

```bash
M=Qwen/Qwen3-8B
S=$(sbatch --parsable -t 01:30:00 serving/vllm/serve_vllm.sh $M)
R=$(sbatch --parsable -p rome -c 2 --mem=8G -t 01:30:00 --dependency=after:$S \
      -o logs/oskgc_Qwen3-8B_%j.out --wrap "source $HOME/.venv/bin/activate && \
      python benchmarks/oskgc/run_oskgc.py --oskgc ../OSKGC --selection sbert \
          --server_info server_registry/server_info_$S.json \
          --out baselines/OSKGC_answers/Qwen3-8B/joint_sbert_Qwen3-8B")
sbatch -p rome -n 1 -c 1 --mem=1G -t 00:05:00 --dependency=afterany:$R --wrap "scancel $S"

# when it has finished
python benchmarks/oskgc/oskgc_to_gokgc.py --answers baselines/OSKGC_answers/Qwen3-8B/joint_sbert_Qwen3-8B \
    --source data/go-kgc/data/test.jsonl --out baselines/OSKGC/Qwen3-8B_joint_sbert
python evaluation/evaluate.py --predictions baselines/OSKGC/Qwen3-8B_joint_sbert/test_predictions.jsonl \
    --source data/go-kgc/data/test.jsonl --hierarchy_xml data/go-kgc/ontology/hierarchy.xml \
    --output_dir results/OSKGC_Qwen3-8B_joint_sbert/independent_test
```

- **A first test:** `--categories 1_Airport --limit 5`.
- **Random examples:** `--selection random` (and `joint_random_...` as the folder).
- **Runs that stop:** run the same command again; finished categories are skipped.
- **Packages:** `openai` in the client environment (installed for AEVS already).

## Results

The 2,101 test texts, scored by `evaluation/evaluate.py`, in %. OSKGC's published answers
(step 1), Qwen3-8B with OSKGC's joint prompt (step 2), and GO-KGC 8B's independent evaluation
on the same texts. Bold: the best OSKGC baseline per column. Conformant: the share of
predicted triples whose relation, types, domain and range all fit the ontology.

| Model | Setting | Example | Partial | Strict | Exact | Typing F1 | SS | Conformant |
|---|---|---|---|---|---|---|---|---|
| GPT-4o | joint | SBERT | **93.5** | **90.1** | 77.1 | 71.4 | 59.3 | **92.8** |
| GPT-4o | joint | random | 90.7 | 86.6 | 67.8 | 51.5 | 38.8 | 91.7 |
| GPT-4o | pipeline | SBERT | 90.3 | 87.3 | 74.1 | **80.8** | 61.7 | 86.1 |
| GPT-4o | pipeline | random | 87.8 | 82.2 | 64.5 | 74.3 | 49.9 | 74.2 |
| Claude 3.5 Sonnet | joint | SBERT | 92.4 | 89.1 | **78.2** | 74.0 | 57.8 | 91.7 |
| Claude 3.5 Sonnet | joint | random | 90.8 | 86.0 | 71.6 | 62.9 | 45.3 | 89.6 |
| Claude 3.5 Sonnet | pipeline | SBERT | 88.3 | 85.1 | 73.2 | 79.6 | 57.7 | 88.6 |
| Claude 3.5 Sonnet | pipeline | random | 85.3 | 79.2 | 64.3 | 74.3 | 49.6 | 83.5 |
| Gemini 1.5 Pro | joint | SBERT | 92.9 | 88.5 | 75.9 | 78.9 | **64.8** | 91.9 |
| Gemini 1.5 Pro | joint | random | 91.2 | 85.3 | 69.4 | 69.8 | 54.3 | 89.7 |
| Gemini 1.5 Pro | pipeline | SBERT | 89.4 | 85.6 | 71.8 | 77.9 | 60.4 | 88.0 |
| Gemini 1.5 Pro | pipeline | random | 83.5 | 77.3 | 58.8 | 68.8 | 46.7 | 81.9 |
| Qwen2.5-7B | joint | SBERT | 90.6 | 87.1 | 71.1 | 55.3 | 42.2 | 83.2 |
| Qwen2.5-7B | joint | random | 84.8 | 80.1 | 58.8 | 27.2 | 15.0 | 65.8 |
| Qwen2.5-7B | pipeline | SBERT | 89.2 | 83.7 | 64.3 | 68.0 | 45.8 | 70.5 |
| Qwen2.5-7B | pipeline | random | 85.2 | 77.3 | 53.4 | 57.7 | 33.6 | 58.6 |
| Llama3-8B | joint | SBERT | 78.2 | 75.5 | 57.9 | 30.4 | 20.7 | 48.7 |
| Llama3-8B | joint | random | 70.2 | 67.0 | 44.1 | 19.1 | 10.0 | 41.6 |
| Llama3-8B | pipeline | SBERT | 80.4 | 75.5 | 54.0 | 39.8 | 22.5 | 60.0 |
| Llama3-8B | pipeline | random | 72.2 | 65.3 | 38.8 | 30.7 | 14.1 | 50.9 |
| Mistral-7B | joint | SBERT | 86.6 | 82.3 | 64.6 | 60.8 | 44.3 | 83.6 |
| Mistral-7B | joint | random | 81.0 | 75.4 | 51.3 | 39.6 | 24.3 | 74.5 |
| Mistral-7B | pipeline | SBERT | 85.7 | 78.7 | 59.0 | 58.0 | 36.6 | 70.7 |
| Mistral-7B | pipeline | random | 79.2 | 70.7 | 44.1 | 45.2 | 22.7 | 58.7 |
| Phi-3-small | joint | SBERT | 86.2 | 81.8 | 63.1 | 54.7 | 39.4 | 78.8 |
| Phi-3-small | joint | random | 82.6 | 77.4 | 53.6 | 30.8 | 18.1 | 73.7 |
| Phi-3-small | pipeline | SBERT | 82.2 | 77.1 | 57.0 | 57.5 | 31.2 | 63.4 |
| Phi-3-small | pipeline | random | 77.6 | 70.3 | 41.7 | 43.8 | 18.1 | 47.8 |
| Qwen3-8B | joint | SBERT | 89.4 | 85.0 | 70.1 | 59.7 | 47.3 | 89.4 |
| **GO-KGC 8B** | (its own prompt) | none | 96.9 | 96.1 | 91.1 | 93.4 | 85.3 | 98.2 |

- **GO-KGC 8B leads on every measure, without an example.** The best baseline on Exact is
  Claude 3.5 Sonnet, joint with an SBERT example (78.2), 13 points below GO-KGC (91.1); the
  best on typing F1 is GPT-4o's pipeline with an SBERT example (80.8, GO-KGC 93.4), the best
  SS Gemini 1.5 Pro's joint run with an SBERT example (64.8, GO-KGC 85.3).
- **The same base model:** Qwen3-8B with OSKGC's joint prompt and an SBERT example scores
  70.1 Exact, 59.7 typing F1 and 47.3 SS; GO-KGC 8B, fine-tuned from it and given no example,
  21, 34 and 38 points more.
- **The example matters most.** An SBERT example, often a near paraphrase of the test text,
  raises Exact by 6 to 15 points over a random one for every model and setting.
- **Joint vs pipeline:** the joint prompt gives the higher Exact for every model and example; the
  pipeline's separate typing step often types better (GPT-4o 80.8 vs 71.4, Claude 79.6 vs
  74.0), but its relation step loses triples.
- **As OSKGC reports:** GPT-4o's joint SBERT run scores 77.1 Exact here and 78.1 micro F1 in
  OSKGC's own evaluation (their README), so the conversion keeps their results.

## What the scripts do

- **`run_oskgc.py`** builds each prompt with OSKGC's own code, imported from `--oskgc`
  (`create_joint_prompt`, `parse_ontology_schema`, `select_example_from_json`,
  `get_train_data_by_id`), from OSKGC's own test, training and ontology files. The request is
  as OSKGC's local models get it: the system message "You are an expert in natural language
  processing.", at most 256 new tokens, the model's own sampling settings. Thinking is off for
  Qwen3, as for every model in GO-KGC's evaluation. The answers are written in OSKGC's format.
- **`oskgc_to_gokgc.py`** reads the triples with OSKGC's own patterns and writes them as GO-KGC
  predictions. Quotes and braces around a value are removed. OSKGC names literal types
  `number`, `Date` and `Year`, which GO-KGC's gold writes `xsd:decimal`, `xsd:date` and
  `xsd:gYear` (on the shared test triples: 354 of 376, 138 of 139 and 48 of 48); they are
  renamed, `--keep_literal_types` keeps them. In the pipeline setting the types come from the
  typing step (the most specific type given). `conversion.md` counts what was read.
- **SBERT examples in OSKGC's code:** its joint extraction reads the SBERT examples only when
  `example_selection` is `"example"`; the value `"sbert"` of its `config.yaml` falls through to
  random selection. `run_oskgc.py --selection sbert` uses the SBERT examples, which is what the
  published sbert runs describe.

## Reading the scores

- **Comparable with GO-KGC's independent evaluation:** triples (Partial, Strict, Exact), typing
  F1 and SS, relation and schema conformance.
- **Not comparable:** anchors. OSKGC's answers have none, so anchor detection is 0 by
  construction.
- **The example:** OSKGC's prompts give one solved training text of the same category, the
  SBERT one often a near paraphrase of the test text; GO-KGC 8B is given none.