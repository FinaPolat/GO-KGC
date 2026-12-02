# Dataset construction

These scripts turn the OSKGC benchmark into the GO-KGC dataset. They align its ontologies to
DBpedia, correct its gold entity links, add anchors (text spans) to every triple and link
every entity mention to Wikipedia and Wikidata. Every change is made by a script from a
reviewable list of decisions, and every stage writes a report of what it changed.

One command rebuilds the dataset from its inputs and assembles the release folder. Every
offline stage is run again, and its result must equal the stored file byte for byte, or the
script stops. From a downloaded release (it holds every input except the DBpedia file),
the rebuilt folder is then compared with the release, file by file (all 1,940 files):

```bash
python dataset_construction/7_release/assemble_release.py \
    --release data/go-kgc --dbpedia data/dbo.ttl --out build/release
```

It runs offline in about a minute. The inputs are the OSKGC sources, the DBpedia ontology
file, and the stored outputs of the online and human steps. All of them except the DBpedia
file are part of the release (`sources/`, `annotation/`, `candidates/`, `kb/`). The DBpedia
file is
[`dbo-snapshots.ttl`](https://raw.githubusercontent.com/dbpedia/ontology-tracker/master/databus/dbpedia/ontology/dbo-snapshots/dbo-snapshots.ttl).
It isn't redistributed, and the script verifies its SHA-256
(`98ef886d…6fe62d21`) because the file on GitHub can change.

The release itself was assembled with `--root`, from the working folder the dataset was
made in (with its earlier layout: `data_preparation/`, `prompt_preparation/`,
`data_final/`):

```bash
python dataset_construction/7_release/assemble_release.py \
    --root <working folder> --gpt_answers <folder of GPT-6-luna answers> \
    --dbpedia data/dbo.ttl --out GO-KGC-dataset-v1.0
```

Both modes stage their inputs under fixed names and run every stage with relative paths,
so the reports in the release do not depend on where it was built.

## Stages

| Stage | Scripts | Input | Output | Kind |
|---|---|---|---|---|
| 1 Ontology alignment | `1_ontology/align_ontology.py` with `literal_relations.txt`, `class_corrections.txt` | 57 OSKGC category ontologies, the OSKGC hierarchy, the DBpedia ontology | aligned `classes/`, `relations/`, `alignments/` (OSKGC IRI → DBpedia IRI), reports | automatic, from reviewed correction lists |
| 2 Datapoints | `2_datapoints/build_datapoints.py`, `dataset_stats.py` | OSKGC data (dev, train, test) + stage 1 | one record per text: text, schema, gold triples, gold DBpedia links | automatic |
| 3 Entity-link review | `3_entity_links/check_entity_links.py` (`check`, `apply`), `review_page.py`, `count_link_changes.py` | stage 2 | checked datapoints, `changes.csv` (4,973 changed links) | DBpedia lookups (online), then **human review** of 2,711 decisions |
| 4 Anchors | `4_anchors/build_anchor_prompts.py`, `run_openai_inference.py`, `add_anchor_spans.py`, `build_review_page.py`, `finalize_annotations.py` | stage 3 | every triple's subject, relation and object grounded in the text | **GPT-6-luna** fills in the anchors (online), automatic checks, **human review** of the flagged records (all of dev) |
| 5 Extraction prompts | `5_extraction_prompts/compile_extraction_prompts.py`, `fix_relation_name.py` | stages 3 + 4 | `<split>_full.jsonl`: data + training prompts | automatic |
| 6 Linking | `6_linking/map_dbpedia_to_wikipedia.py`, `add_links_to_data.py`, `generate_wikipedia_candidates.py`, `generate_wp_cand_descriptions.py`, `compile_linking_prompts.py`, `sample_linking_train.py` | stage 5 | Wikipedia page IDs and Wikidata QIDs per mention, 50 candidates per mention, linking prompts, the linking training sample | Wikipedia/Wikidata APIs (online), **manual overrides** of uncertain mappings |
| 7 Release | `7_release/build_release.py`, `check_dataset.py`, `convert_kb.py`, `release_corrections.json`, `assemble_release.py`, `scripts/prepare_data.py` | stages 1–6 | the release folder | automatic |

The detailed documentation of each stage, with every count and decision, is in
[`docs/dataset_construction/`](../docs/dataset_construction/). Its commands run from the
repository root, read the release in `data/go-kgc/` and write rebuilt files to `build/`.

### What is reproduced, and what is replayed

| Step | Rebuild |
|---|---|
| Stages 1, 2, 5, 7 | run again |
| Stage 3 `apply` | run again from the stored decisions (`annotation/entity_links/links_review_decisions.csv`) |
| Stage 4 spans and checks | run again from the stored GPT-6-luna answers (`annotation/anchors/gpt-6-luna_answers/`). This reproduces `checked/` for train and test; dev was checked with an earlier version of the checks, but all of dev was reviewed by hand. |
| Stage 4 finalization | run again from the stored review decisions (`annotation/anchors/reviewed/`): dev in two passes, all records and then the 23 the first pass flagged |
| Stage 6 mapping | stored: `annotation/wikipedia_mapping/` (DBpedia → Wikipedia/Wikidata, with `overrides.tsv`, the manual decisions) |
| Stage 6 candidates | run again from the stored Wikipedia search results (`annotation/wikipedia_mapping/search_cache.json`); descriptions stored (`kb/entities.json`) |
| Stage 6 linking prompts and samples | run again |

**Relation name.** DBpedia spells one relation `youthClub`, while OSKGC used `youthclub`.
The anchor review was done on data with the OSKGC name, so the rebuild aligns the
ontology twice. The data chain (stages 2–5) uses the original labels, and stage 5 renames
the relation in the data, as was done when the dataset was made. The released ontology and
documents use DBpedia's spelling (`align_ontology.py` without `--keep_labels`).

## Human input

All manual decisions were made by one annotator (the first author):

| Decision | Count | Stored in |
|---|---|---|
| Text-valued relations and class corrections | 29 relations; 9 class corrections, applied 60 times across the ontology files | `1_ontology/literal_relations.txt`, `class_corrections.txt` |
| Gold entity links | 2,711 decisions (2,551 per entity and type, 160 per record) | `annotation/entity_links/links_review_decisions.csv` |
| Anchors | dev: all 990 records reviewed (60 fixed); train: 295 flagged records (285 fixed, 10 rejected); test: 99 flagged records (97 fixed, 2 rejected) | `annotation/anchors/reviewed/`, `annotation/anchors/rejected.jsonl` |
| DBpedia → Wikipedia/Wikidata mappings | 76 overrides | `annotation/wikipedia_mapping/overrides.tsv` |
| Release corrections | 4 fixes in 3 records (2 train, 1 dev) | `7_release/release_corrections.json` |

The automatic checks catch most anchor errors. Dev was reviewed in full, and the annotator
fixed 19 of the 966 dev review decisions on records that had passed the checks (about 2%). That is an
estimate of the remaining error rate in the train and test records that only passed the
automatic checks.

## The LLM step

Anchors were proposed by `gpt-6-luna` through the OpenAI Responses API. Each request was
one fill-in-the-blank prompt per record (`annotation/anchors/prompts/`). The model could
fill in only the anchor text and its occurrence; the triples, types and anchor types were
fixed by the prompt. Temperature was not sent (the model does not accept it), and
`max_output_tokens` was 4,000. The run used 17.8 million tokens and cost US$4.43 for all
three splits.