# Anchor Annotation Pipeline for OSKGC

Last updated: 2026-11-11

## Overview

The pipeline grounds every gold triple of OSKGC in the exact words of its sentence: the subject, relation and object each get an anchor text and a character span. An LLM fills in only the anchor words, code computes and checks the spans, a person reviews the flagged records, and a final pass re-checks everything before writing the dataset.

The result is training data for ontology-grounded triple extraction, to be used for fine-tuning Qwen3-8B on OSKGC. The gold triples, types and ontology are never changed; only their grounding is added.

| Step | Script | Input | Output |
| --- | --- | --- | --- |
| 1. Build prompts | `build_anchor_prompts.py` | gold folder, descriptions file | `<folder>_prompts.jsonl` |
| 2. LLM inference | `run_openai_inference.py` | prompts file | `<prompts>_<model>_responses.jsonl` |
| 3. Spans and checks | `add_anchor_spans.py` | gold folder, responses file | `<folder>_annotated.jsonl` |
| 4. Human review | `build_review_page.py` | annotated file | review page, then `<name>_reviewed.jsonl` |
| 5. Finalize | `finalize_annotations.py` | reviewed file, gold folder | `_final.jsonl`, `_problems.jsonl`, `_summary.json` |

```mermaid
flowchart LR
    A["1. Build prompts<br/>build_anchor_prompts.py"] -->|prompts| B["2. Run the LLM<br/>run_openai_inference.py"]
    B -->|answers| C["3. Spans and checks<br/>add_anchor_spans.py"]
    C -->|flagged records| D["4. Human review<br/>build_review_page.py"]
    D -->|reviewed| E["5. Finalize<br/>finalize_annotations.py"]
    E -->|problems| D
    E -->|passes| F[("Final dataset<br/>*_final.jsonl")]
```

Records that fail the final checks go back to review as a problems file until every record passes or is rejected. Steps 3 and 5 take their span search and checks from one shared module, `anchor_checks.py`, so a record is judged by the same rules before and after review.

## Requirements and data layout

You need Python 3.10 or newer, the `openai` package (version 1.66 or later, for the Responses API) and an OpenAI API key. Everything else uses the standard library, and the review page runs in any browser.

```bash
pip install -U openai
export OPENAI_API_KEY=sk-...
```

Keep all scripts in one folder, including `anchor_checks.py`: it holds the span search and the checks that `add_anchor_spans.py` and `finalize_annotations.py` share, and the other scripts import it.

**Gold data.** A folder of `*.jsonl` files, one record per line. The `index` must be unique across the whole folder, because every later step matches records by it.

```json
{"index": "1_Airport_dev_2", "category": "1_Airport",
 "input_text": "Philippe of Belgium is the leader of Belgium.",
 "classes": ["Country", "Royalty", "..."],
 "relations": [{"name": "leader", "domain": ["Organisation", "Place"], "range": ["Organisation", "Person"]}, "..."],
 "hierarchy": [["Royalty", "Person"], ["Country", "PopulatedPlace"], "..."],
 "triples": [{"subject": "Belgium", "subject_type": "Country", "relation": "leader",
              "object": "Philippe of Belgium", "object_type": "Royalty"}]}
```

**Descriptions file.** One JSON file with a short description for every class and relation. `build_anchor_prompts.py` warns about any that are missing, including literal types such as `number`.

```json
{"classes":   {"Country": "A sovereign nation state.", "Royalty": "A member of a royal family."},
 "relations": {"leader": "A person or organisation that leads the subject."}}
```

## Step 1: Build the anchor prompts

`build_anchor_prompts.py` turns every gold record into one ChatML prompt (system and user message) that holds all of the record's triples at once. The LLM sees the sentence, the descriptions and a half-filled JSON skeleton, and replaces each `annotate_here` with the anchor words and an occurrence index.

```json
{"triplets": [{
  "subject_grounding":  {"anchor_text": "annotate_here", "anchor_type": "entity",   "occurrence": "annotate_here"},
  "subject": "Belgium", "subject_type": "Country",
  "relation_grounding": {"anchor_text": "annotate_here", "anchor_type": "relation", "occurrence": "annotate_here"},
  "relation": "leader",
  "object_grounding":   {"anchor_text": "annotate_here", "anchor_type": "entity",   "occurrence": "annotate_here"},
  "object": "Philippe of Belgium", "object_type": "Royalty"}]}
```

- **Anchor types are filled in by code:** the subject is `entity`, the relation is `relation`, and the object is `literal` when its type or the relation's range is a datatype (`xsd:...`), otherwise `entity`. The object type matters on its own: `season` objects are `xsd:gYear`, while the relation's range in the schema is not only datatypes.
- **Descriptions come per triple:** each triple's relation (with its domain and range), subject type and object type are looked up in the descriptions file and grouped together.
- **Rules in the prompt:** anchors are copied verbatim; relation anchors are the minimal predicate phrase; split relations are joined with `" ... "`; relations without words get their structural cue (`(`, the comma of an apposition, `'s`, or a modifier word).
- **Whole-word occurrences:** `occurrence` counts case-sensitive matches left to right, and a match inside a longer word never counts (`in` does not occur in `Washington`). A whole word inside a longer name does count (`1856` in `09/22/1856`). Code resolves spans the same way.
- **Output:** one file for the whole folder, `<out_dir>/<folder>_prompts.jsonl`, with `{"index", "source_file", "messages"}` per line.

```bash
python dataset_construction/4_anchors/build_anchor_prompts.py dev/ data/go-kgc/annotation/anchors/descriptions.json prompts/
# -> prompts/dev_prompts.jsonl
```

## Step 2: Run the LLM

`run_openai_inference.py` is a generic script: it sends each line's ChatML `messages` to the OpenAI Responses API unchanged and stores the answer. It contains no task-specific logic, so it works for any prompts file with an `index` and `messages` per line.

```bash
MODEL=gpt-6-luna CONCURRENCY=16 python dataset_construction/4_anchors/run_openai_inference.py \
    --input_file prompts/dev_prompts.jsonl --output_dir llm_out/ --json --temperature -1
# -> llm_out/dev_prompts_gpt-6-luna_responses.jsonl
```

- **Output:** successful answers go to `<input name>_<model>_responses.jsonl` with `{"index", "source_file", "answer", "output_text", "model", "usage", "latency_sec"}`. With `--json`, markdown fences are stripped and `answer` holds the parsed JSON. Failures go to a separate `.errors.jsonl`.
- **Resuming:** a re-run with the same input, model and output folder sends only the records without a successful answer, so failed requests are retried.
- **Retries:** API errors and invalid JSON are retried with exponential backoff and jitter.
- **Temperature:** the default is `0`. `gpt-6-luna` rejects the parameter; the script then drops it after one warning, and `--temperature -1` avoids sending it at all.

| Setting | Default | Meaning |
| --- | --- | --- |
| `MODEL` | `gpt-5.6-luna` | model name, also used in the output file name |
| `CONCURRENCY` | 32 | parallel requests; lower it on rate-limit retries |
| `MAX_RETRIES` | 5 | attempts per record |
| `MAX_OUTPUT_TOKENS` | 4000 | includes reasoning tokens on reasoning models |
| `REQUEST_TIMEOUT` | 600 | seconds per request |
| `--temperature` | 0 | sampling temperature; `-1` = not sent |

Total Spend for test, dev, train
$4.43

## Step 3: Add spans and run the automatic checks

`add_anchor_spans.py` turns each answer's anchor words and occurrence indices into character spans, then checks the result. A record with no problem gets `status: "accepted"`; anything else gets `status: "review"` and a list of `issues`.

```bash
python dataset_construction/4_anchors/add_anchor_spans.py dev/ llm_out/dev_prompts_gpt-6-luna_responses.jsonl annotated/
# -> annotated/dev_annotated.jsonl
```

The checks, in order:

1. Nothing outside the `annotate_here` blanks has changed. The answer is compared field by field with the skeleton built from the gold data, so an edited gold value, a missing triplet or an extra key is reported by path (`changed: .triplets[0].object`). Such records keep the gold triplets with empty groundings, so they can be annotated by hand.
2. No `annotate_here` is left.
3. Every anchor is found in the sentence at its occurrence, counting whole words only. Split relations (`a ... b`) get one span per piece. An anchor that is not found gets an empty span and the issue `not found`.
4. Every subject, relation and object has an anchor.
5. No span cuts a word (`in` inside `ingredient`, `he` inside `the`).
6. No entity lies inside another one while the same words also occur on their own (`1` inside `ALV X-1` when the sentence also says `had 1 launch failure`). Nesting is allowed when the words occur only inside the longer name (`1856` in `09/22/1856`, `chicken` in `Fried chicken`).
7. The subject and object do not share a span when the words occur twice (`Aurakles is also known as Aurakles`).

Each output record carries `anchors` (deduplicated, ordered by position), `triplets` with a `span` on every grounding, and `source_file`. Each triplet also gets `relation_cue`: `structural` when the relation anchor is punctuation, a possessive `'s` or a word shared with the subject or object, otherwise `lexical`. Code decides this, not the LLM.

## Step 4: Review the flagged records

`build_review_page.py` writes one self-contained HTML file with the annotated records embedded. Open it in any browser; nothing is uploaded. It opens on the records that need review and are not decided yet.

```bash
python dataset_construction/4_anchors/build_review_page.py annotated/dev_annotated.jsonl -o dev_review.html
```

- **Reading a record:** the sentence is shown in large type with the selected triplet highlighted (subject blue, relation amber, object green) and the other triplets underlined. The issues from step 3 (or step 5, for a problems file) are listed above it.
- **Fixing a span:** click **Reselect** (or press `S`, `P`, `O`), then select the right words in the sentence. **+ piece** adds the second part of a split relation; **Undo** restores the original. The page warns when a selection starts or ends inside a word.
- **Deciding:** `A` accepts (saved as `fixed` when something was edited), `R` rejects, `J` and `K` move between records. Every record can take a note.
- **Filtering:** by review state, issue type (with counts), source file, or a search on the index or the sentence.
- **Saving:** **Save reviewed file** downloads `<name>_reviewed.jsonl` with updated spans, rebuilt anchors and a `review` field (`decision`, `note`, `original_status`) on reviewed records. Decisions are also kept in the browser's local storage, and opening a reviewed file restores them.
- **Short anchors deserve a second look:** a span like `in`, `he` or `1` can sit inside a longer word and still look right. Step 5 catches these, but checking them here saves a pass.

Save regularly during a long session: local storage is only a backup in one browser.

## Step 5: Re-check and write the final dataset

`finalize_annotations.py` re-checks every accepted record after review, because edits made in the page are not checked there. It also checks the auto-accepted records the same way.

```bash
python dataset_construction/4_anchors/finalize_annotations.py build/anchors/reviewed/dev_annotated_reviewed.jsonl build/anchors/final/ --gold build/datapoints_checked/dev/
```

Checks: every subject, relation and object has a valid span; each `anchor_text` matches the text at its span; no span cuts a word; no entity lies inside another while its words also occur on their own; the subject and object do not share a span. Before the checks, each object's `anchor_type` is set from the ontology (`literal` for `xsd:` object types or ranges), and the number of corrections is reported. With `--gold`, the triples and types must also equal the gold data. Undecided records in the problems file list the problems they still have under these rules.

| Output | Contents |
| --- | --- |
| `<name>_final.jsonl` | accepted records that pass every check, with only `index`, `source_file`, `input_text`, `anchors`, `triplets` and `annotation_source` (`auto`, `human_accepted` or `human_fixed`); rejected records are left out |
| `<name>_problems.jsonl` | accepted records that fail a check, and flagged records never decided; their old decision is cleared |
| `<name>_summary.json` | counts: input statuses, review decisions, final records by source, relation cues, split relations, problems by type |

If the problems file is not empty, build a review page from it, fix the records and run this step again on the newly reviewed file. Then combine the final files of all passes:

```bash
cat build/anchors/final/dev_annotated_final.jsonl build/anchors/final/dev_annotated_problems_final.jsonl > build/anchors/final/dev_final.jsonl
```

The summary also splits your review decisions by whether a record passed or failed the automatic checks of step 3, which gives the accuracy of the automatic part.

## Design decisions

Each choice below came from a failure mode we wanted to rule out, so the LLM does as little as possible and code does the rest.

| Decision | Why |
| --- | --- |
| Reverse mention detection: the gold triples are given, the LLM only locates them | Grounding is a different task from extraction; the gold triples, types and ontology stay untouched |
| Fill in `annotate_here` blanks in a skeleton | Anything the LLM changes outside the blanks is caught by a strict field-by-field comparison |
| All triples of a record in one prompt | Shared entities and phrases get identical anchors, relations between the same pair get distinct phrases, and the context helps choose the right occurrence |
| Anchor types filled in by code from the ontology | Subject and relation types are fixed, and the object is `literal` when its type or the relation's range is a datatype; asking the LLM would only add errors |
| Anchor words plus an `occurrence` index, spans computed in code | LLMs count characters badly; string matching gives exact offsets, and the index separates repeated names |
| Occurrences count whole words only | Counting matches inside words sent short anchors into longer words (`in` inside `ingredient`): 18 such spans in dev passed both the checks and the review |
| No null annotations: implicit relations are grounded to a structural cue | Every relation has evidence in the text; `relation_cue` keeps the lexical versus structural distinction for analysis |
| Descriptions per triple, with domain and range | The LLM reads exactly the definitions it needs to separate similar relations |
| A generic inference script | The same script runs any ChatML prompts, and failed requests are retried on a re-run |
| One shared module of checks for steps 3 and 5 | Edits made in the review page are judged by exactly the rules the automatic step used |
| Nesting allowed only when the words occur nowhere else | A name inside a longer one is often right (`1856` in `09/22/1856`); it is wrong when the same words also stand on their own |
| Human review of flagged records, then a final re-check | Only records that pass every check reach the dataset |

## Reproduce end to end

These commands take one gold folder (here `dev/`) to the final dataset. Repeat them for every split, changing only the folder name.

```bash
pip install -U openai
export OPENAI_API_KEY=sk-...

# 1. Prompts: one fill-in-the-blank ChatML prompt per record
python dataset_construction/4_anchors/build_anchor_prompts.py build/datapoints_checked data/go-kgc/annotation/anchors/descriptions.json prompts/

# 2. LLM answers (re-run the same command to retry failures)
MODEL=gpt-6-luna CONCURRENCY=16 python dataset_construction/4_anchors/run_openai_inference.py \
    --input_file data/go-kgc/annotation/anchors/prompts/dev_prompts.jsonl --output_dir data/go-kgc/annotation/anchors/gpt-6-luna_answers/ --json --temperature -1

# 3. Spans and automatic checks
python dataset_construction/4_anchors/add_anchor_spans.py build/datapoints_checked/dev data/go-kgc/annotation/anchors/gpt-6-luna_answers/dev.jsonl build/anchors/flagged/

# 4. Human review: open the page, fix flagged records, Save reviewed file
python dataset_construction/4_anchors/build_review_page.py data/go-kgc/annotation/anchors/checked/dev.jsonl -o dev_review.html
#    -> save dev_annotated_reviewed.jsonl into build/anchors/reviewed/

# 5. Re-check and write the final dataset
python dataset_construction/4_anchors/finalize_annotations.py data/go-kgc/annotation/anchors/reviewed/dev.jsonl build/anchors/final/ --gold build/datapoints_checked/dev/

# Second pass, when build/anchors/final/dev_annotated_problems.jsonl is not empty
python dataset_construction/4_anchors/build_review_page.py build/anchors/final/dev_annotated_problems.jsonl -o dev_problems_review.html
#    -> save dev_annotated_problems_reviewed.jsonl into build/anchors/reviewed/
python dataset_construction/4_anchors/finalize_annotations.py data/go-kgc/annotation/anchors/reviewed/dev_second_pass.jsonl build/anchors/final/ --gold build/datapoints_checked/dev/

# Combine the passes into one file for the split if needed

```

## Results: dev split

The dev split is reviewed: all 990 records have a decision and none was rejected. A re-check with the stricter rules leaves 965 records ready and 25 to fix before the split is final.

| Measure | Dev |
| --- | --- |
| Records | 990 |
| Triplets | 1,919 |
| Review decisions | 951 accepted unchanged, 39 fixed, 0 rejected |
| First finalize | 985 final, 5 to fix |
| Re-check with the new rules | 965 final (1,853 triplets), 25 to fix |
| Object anchor types corrected | 6 (`season` objects typed `xsd:gYear`) |
| Relation cues in the 965 | 1,787 lexical, 66 structural |
| Split relations in the 965 | 169 |

| Problem in the 25 | Records | Example |
| --- | --- | --- |
| Span cuts a word | 18 | `in` inside `ingredient`, `he` inside `the`, `b` inside `Abel` |
| Wrong occurrence inside a longer name | 3 | `1` in `ALV X-1`, `V8` in `Aston Martin V8`, `Isidro Metapán` in `A.D. Isidro Metapán` |
| Subject and object share a span | 2 | `Aurakles is also known as Aurakles` |
| Correct nesting, only needs accepting | 2 | `1856` in `09/22/1856`, `chicken` in `Fried chicken` |

The 18 cut-word spans had passed both the automatic checks and the review: the old occurrence count included matches inside words, and such a span looks right on screen. Occurrences now count whole words only, and in the cases checked the same answers resolve to the intended words (`b` in `(b Spain)`, `in` before `the United States`), so test and train should need far fewer fixes.

Open item: re-run `finalize_annotations.py` on `dev_annotated_reviewed.jsonl` to get how many records the automatic checks originally flagged, and the accuracy of the automatic part.

## Notes for reporting results

- **Auto-accepted records were not seen by a person.** In dev every record was reviewed; for test and train, review a random sample of 100 to 200 auto-accepted records and report how many were correct. The summary's `decisions_by_check_result` gives the same figure when every record is reviewed.
- **Report the human effort** from `_summary.json`: how many flagged records were fixed, accepted unchanged or rejected, and how many records came from each `annotation_source`.
- **Dev used the old occurrence count.** Its prompts counted matches inside words; the 25 records the stricter checks found go through a second review pass. Test and train use whole-word counting from step 1, so state the rule per split.
- **Answers are not deterministic.** `gpt-6-luna` does not accept a temperature, so the same prompt can get different anchors on another run. To measure consistency, run a sample of about 100 prompts twice and compare the anchors.
- **`relation_cue` is a heuristic.** It marks punctuation, a possessive `'s` or a relation anchor overlapping the subject or object as `structural`; it does not name the construction (parenthetical, apposition, modifier).
- **Literal versus entity follows the ontology.** The object is `literal` when its type or the relation's range is a datatype; finalize corrects older files and reports how many changed.
- **A split relation's later pieces are searched after the first one.** Unusual word orders may need a manual fix.
- **Name the model and the date of the run.** The model is part of every responses file name, which keeps runs with different models apart.
