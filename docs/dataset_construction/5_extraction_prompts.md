# GO-KGC: prompt compilation

GO-KGC (Grounded Ontology-based Knowledge Graph Construction from Text) extracts a
knowledge graph from text that conforms to a given ontology. Every entity, relation
and literal is grounded in a textual anchor, and every subject and object is typed
with the most specific class in the ontology hierarchy.

These scripts take annotated sentences and their ontology schemas and turn them into
LLM prompts for knowledge graph extraction. They produce (1) a full data file for
building and evaluating the system and (2) a smaller file for fine-tuning.

| Script | Role |
|---|---|
| `compile_extraction_prompts.py` | Joins the annotations with the schemas, builds the prompts and gold completions, and writes both output files. |
| `go_kgc/schema_verbalizer.py` | Converts a schema (classes, relations with domain/range, type hierarchy) into the text block inserted into the prompt. The pipeline uses the same file, so its prompts equal the training prompts. |
| `fix_relation_name.py` | Renames `youthclub` to `youthClub`, the ontology's name, in the built data and prompts. |

Requirements: Python 3.10+ and the standard library; run from the repository root (the script imports `go_kgc.schema_verbalizer`).

## Inputs

**1. Annotated file** (one JSONL per split, e.g. `dev_annotated_final.jsonl`). Each row has:

- `index`: a unique ID that includes the split, e.g. `1_Airport_dev_3`
- `input_text`
- `anchors`: gold anchors with `anchor_text`, `anchor_type` (`entity` / `relation` / `literal`) and character `span`s
- `triplets`: gold triples with subject/relation/object groundings (anchor text, type, spans), canonical values, ontology types and `relation_cue` (`lexical` / `structural`)
- `source_file` and `annotation_source`

**2. Schema files** (folders `train/`, `dev/`, `test/`, with 57 category files each, e.g. `1_Airport.jsonl`). Each row has:

- `index`: the same IDs as in the annotated file
- `category`, e.g. `1_Airport`
- `classes`: a list of ontology types
- `relations`: a list of `{"name", "domain": [...], "range": [...]}`; domain and range may list more than one type, and ranges may be literals such as `xsd:decimal`
- `hierarchy`: a list of `[child, parent]` pairs
- `entity_links`: DBpedia URIs for the entities in the sentence

All rows of one schema file share the same schema. The annotated rows and schema rows are
matched on `index`.

## Running

```bash
cd extraction
python dataset_construction/5_extraction_prompts/compile_extraction_prompts.py \
    --input        data/go-kgc/annotation/anchors/final/train.jsonl \
    --schema-dir   build/datapoints_checked/train/ \
    --schema-style compact \ 
    --output       build/full/train_full.jsonl \
    --train-output data/go-kgc/prompts/extraction/train.jsonl
```

Run this once per split. `--schema-style` sets how the schema is written into the
prompt: `full` (the default), `compact` or `grouped` (see below). `--schema-dir` can be repeated, for example to load `train`,
`dev` and `test` together, and it also accepts a single `.jsonl` file. If
`--train-output` is left out, the name is taken from `--output` with `_train_messages`
added.

The script prints how many samples were read and written. It also warns about any
samples with no matching schema row (these are skipped), any `index` found in more than
one schema file (the first one is kept), and any sample whose `input_text` differs
between the annotated file and the schema file.

## What happens to each sample

1. **Schema lookup.** The sample's schema row is found by `index`. Older data that has
   the schema on the sample itself (`entity_types` / `classes`, `relations`,
   `hierarchy`) is also accepted.
2. **Schema verbalization** (`verbalize_schema`). There are three styles; all of them
   contain every class and relation in the schema.

   `full` is a Markdown block with four sections:
   - `### Entity types`: an alphabetical list of the classes
   - `### Literal types`: the `xsd:` types used in relation ranges
   - `### Relations`: one line per relation, e.g.
     `- location (domain: ArchitecturalStructure or Organisation; range: ArchitecturalStructure or Place)`
   - `### Type hierarchy`: an indented tree built from the `[child, parent]` pairs, with a
     note that a subtype satisfies any domain or range given for its ancestors

   `compact` writes the hierarchy as `Parent: subtypes` lines, which also serve as the
   type list (types with no parent and no subtypes go on one `Other types:` line),
   then one literal-types line, then one line per relation, e.g.
   `- location: ArchitecturalStructure|Organisation -> ArchitecturalStructure|Place`.

   `grouped` is like `compact`, but relations with the same domain and range share a
   line, e.g. `- Place -> Language: language, officialLanguage`. Relation descriptions
   are not shown in this style.

   For `1_Airport` the schema block is 5,157 characters in `full`, 3,581 in `compact`
   and 2,581 in `grouped`, and the whole user prompt is 8,636, 7,060 and 6,060
   characters respectively.

   If a schema includes descriptions for types or relations, or explicit
   `domain_description` / `range_description` fields, those are printed as well, and
   each relation then takes several lines. The current data has no descriptions.
3. **Prompt.** `messages` holds a fixed system prompt and a user prompt.
   - The system prompt (`SYSTEM_PROMPT`) sets the role, a knowledge graph construction
     assistant expert in ontology-based extraction, coreference resolution, relation
     canonicalization and hierarchical type prediction. It then tells the model to
     extract ontology-conformant triplets, follow the annotation conventions exactly,
     and extract only information supported by the input text. It is identical to the
     system prompt used in our earlier experiments.
   - The user prompt contains the extraction instructions (anchors, coreference,
     relations, completeness, grounding, types, validity, output format), then the input
     text, then the verbalized schema. The input text is wrapped in double quotes with
     `json.dumps`, so its boundaries are unambiguous and any quotes or line breaks
     inside it are escaped.
4. **Gold completion.** The gold annotations are reduced to exactly the JSON the prompt
   asks for: anchors keep only `anchor_text` and `anchor_type`, and triplets keep only
   the eight output fields, with groundings reduced to `anchor_text` and `anchor_type`.
   Spans and `relation_cue` are dropped from the completion. The result is stored as an
   indented JSON string.

## Outputs

**Full data file (`--output`)**, used for building and evaluation, one row per sample:

| Key | Content |
|---|---|
| `index`, `category` | sample ID and category, e.g. `1_Airport` |
| `input_text` | the raw sentence(s) |
| `classes`, `relations`, `hierarchy` | the schema as given in the schema files |
| `entity_links` | DBpedia links from the schema files |
| `anchors`, `triplets` | the full gold annotations, including spans and `relation_cue` |
| `messages` | the system and user prompt |
| `completion` | the gold answer as a JSON string |

**Training file (`--train-output`)** has `index`, `category`, `messages` and
`completion`. `messages` holds only the system and user turns, and the target answer is
the separate `completion` field.

## Notes for reproducing results

- The prompt text is fixed in the compile script (`SYSTEM_PROMPT`,
  `raw_user_prompt_template`). If you change it, the verbalizer or `--schema-style`,
  the prompts change, so record which version and style you used.
- The verbalized schema is deterministic: types and relations are sorted
  alphabetically, and so is the hierarchy tree. Re-running on the same inputs gives
  identical files.
- The schema is the one for the sample's category, not a combined ontology for all
  categories. For `1_Airport` it has 54 classes and 54 relations.
- To score extraction against the gold standard, use `anchors` and `triplets` from the
  full file. These keep the spans and `relation_cue` that the `completion` leaves out.
