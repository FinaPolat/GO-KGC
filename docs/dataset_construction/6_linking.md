# Gold entity links and Wikipedia candidates

This folder does two things for our dataset (`train_full.jsonl`, `dev_full.jsonl`,
`test_full.jsonl`):

1. **Gold labels.** It maps the gold DBpedia links to English Wikipedia page IDs and Wikidata IDs,
   and writes one gold-labelled row per entity mention.
2. **Candidates.** It generates 50 Wikipedia candidates per mention, measures how often the gold
   entity is among them, and builds a description dictionary for all candidates.
3. **Linking prompts.** It compiles one entity-linking prompt per mention (top 10 candidates with
   descriptions), with the gold page ID or "None of the candidates" as the target.

## Contents

| File | What it is |
|---|---|
| `map_dbpedia_to_wikipedia.py` | Maps DBpedia URIs to Wikipedia/Wikidata, flags doubtful mappings, applies manual fixes, writes the mention files |
| `review_annotator.html` | Browser page for reviewing the flagged mappings and exporting `overrides.tsv` |
| `add_links_to_data.py` | Writes copies of the data files with Wikipedia/Wikidata IDs added to `entity_links` and entity anchors, without `completion` and `messages` |
| `generate_wikipedia_candidates.py` | Searches Wikipedia for each mention, saves ranked candidates (page ID + Wikidata ID), reports recall@k |
| `generate_wp_cand_descriptions.py` | Fetches title, intro text, short description and Wikidata ID for every distinct candidate page |
| `run_wp_cand_descriptions.sh` | Slurm job for `generate_wp_cand_descriptions.py` (CPU, resumable) |
| `compile_linking_prompts.py` | Builds one linking prompt per mention from candidates + descriptions, plus a report |

A rebuild writes to `build/` (`build/wiki_maps/`, `build/candidates/`, `build/kb/`,
`build/prompts/linking/`); the inputs it reads are in the dataset release, `data/go-kgc/`.
Run every command from the repository root.

## Background

Each record has `entity_links`: a list of `{entity_label, URI}` pairs, where `URI` is a DBpedia
resource such as `http://dbpedia.org/resource/AIDAstella`. The DBpedia version behind the dataset
(WebNLG-style, roughly 2015–2016) is about ten years old. Most resource names are still the
Wikipedia title of the same entity, but some pages have since been renamed, merged into other
articles, turned into disambiguation pages, or deleted. So the mapping can't be done by name alone
without checks.

## Pipeline

### 1. Automatic mapping

For each distinct URI, the script:

1. Turns the URI into a Wikipedia title (`Juan_Per%C3%B3n` → `Juan Perón`).
2. Asks the Wikipedia API (50 titles per request) for the page ID and Wikidata ID, following
   redirects.
3. Flags results that may be wrong (see [Flags](#flags)).
4. Cross-checks the risky ones against DBpedia's own Wikidata link (SPARQL endpoint). Only risky
   URIs are checked by default, because DBpedia is slow. Answers are cached in
   `data/go-kgc/annotation/wikipedia_mapping/dbpedia_cache.json`.
5. Resolves merged Wikidata items, so an outdated ID is not reported as a mismatch.

Each URI gets a status: `ok`, `unverified` (soft warning), `needs_review`, or after manual review
`manual` / `manual_nil`.

### 2. Manual review

All URIs that are not `ok` go to `data/go-kgc/annotation/wikipedia_mapping/needs_review.tsv`, sorted by number of occurrences.
They were reviewed with `review_annotator.html`, and the decisions were saved in
`data/go-kgc/annotation/wikipedia_mapping/overrides.tsv`. The script applies that file on every run.

### 3. Mention files

For every entity anchor in every record, the script writes one row with the gold page ID and
Wikidata ID (see [Mention files](#mention-files)).

## Results

| | URIs |
|---|---|
| Distinct DBpedia URIs (train + dev + test) | 2,349 |
| Mapped automatically (`ok`) | 2,282 |
| Fixed by hand to an entity (`manual`) | 30 |
| No entity in the KB (`manual_nil`) | 36 |
| Decided per sentence (`Labour_Party`) | 1 |

| Split | Records | Entity mentions | Unreviewed mappings |
|---|---|---|---|
| train | 7,080 | 17,950 | 0 |
| dev | 990 | 2,502 | 0 |
| test | 2,101 | 5,547 | 0 |

Before review, the flagged URIs covered 473 train, 70 dev and 78 test mentions.

Candidate generation with the gold (coreference-resolved) names, 50 candidates per mention,
recall over mentions with a gold page:

| Split | Linkable mentions | NIL mentions | R@1 | R@5 | R@10 | R@20 | R@50 |
|---|---|---|---|---|---|---|---|
| train | 17,593 | 357 | 0.898 | 0.977 | 0.981 | 0.987 | 0.990 |
| dev | 2,446 | 56 | 0.899 | 0.980 | 0.987 | 0.990 | 0.994 |
| test | 5,444 | 103 | 0.885 | 0.961 | 0.977 | 0.986 | 0.988 |

These are close to an upper bound: the gold names are usually the Wikipedia titles themselves.
Recall with the model's predicted names will be lower. 20 candidates lose only 0.2–0.4 points
compared to 50.

## Usage

Full run (queries Wikipedia and DBpedia):

```bash
python dataset_construction/6_linking/map_dbpedia_to_wikipedia.py \
  --input_files build/full/train_full.jsonl build/full/dev_full.jsonl build/full/test_full.jsonl \
  --output_folder build/wiki_maps
```

Re-apply edited overrides without querying anything (takes seconds):

```bash
python dataset_construction/6_linking/map_dbpedia_to_wikipedia.py \
  --input_files build/full/train_full.jsonl build/full/dev_full.jsonl build/full/test_full.jsonl \
  --output_folder build/wiki_maps \
  --uri_map data/go-kgc/annotation/wikipedia_mapping/dbpedia_uri_to_wikipedia.json
```

Options:

| Option | Meaning |
|---|---|
| `--input_files` | One or more dataset `.jsonl` files. They share one URI map, so each URI is looked up and reviewed once. |
| `--output_folder` | Where outputs go (default `wiki_maps`). |
| `--uri_map` | Reuse an existing `dbpedia_uri_to_wikipedia.json` instead of querying. |
| `--overrides` | Path to manual fixes (default `<output_folder>/overrides.tsv`). |
| `--cross_check` | `risky` (default), `all` or `none`: which URIs to check against DBpedia. |

Requirements (all scripts): `requests`, `tqdm`.

## Outputs

All in the output folder (`build/wiki_maps/`; the release has them in `annotation/wikipedia_mapping/`):

| File | Content |
|---|---|
| `dbpedia_uri_to_wikipedia.json` | URI → Wikipedia title, page ID, Wikidata ID, flags, status. Manually fixed URIs keep the script's original answer under `automatic`; per-sentence fixes are under `per_record`. |
| `needs_review.tsv` | URIs still to review, with occurrences per file, an example sentence and `decided_records` (e.g. `2/10`). Empty now. |
| `overrides.tsv` | Manual decisions (input to the script; written by the review page). |
| `entity_mentions_<split>.jsonl` | One row per entity mention with gold IDs. **Use these as gold labels.** |
| `dbpedia_cache.json` | Cached DBpedia answers. |

### Mention files

One row per anchor with `anchor_type == "entity"`:

| Field | Meaning |
|---|---|
| `index` | Record index from the dataset |
| `anchor_text` | Surface form in the sentence, e.g. `it`, `LA` |
| `span` | Character offsets of the anchor |
| `mention` | Canonical entity name, resolved through the triplets (see [Coreference](#coreference)) |
| `is_coreferent` | `true` if `mention` differs from `anchor_text` |
| `URI` | Gold DBpedia URI |
| `gold_pageid` | English Wikipedia page ID, or `null` |
| `gold_wikidata_id` | Wikidata ID, or `null` |
| `mapping_status` | `ok`, `manual`, `manual_nil`, … |

Use these files rather than `dbpedia_uri_to_wikipedia.json` for gold labels, because one URI
can be split per sentence (see `Labour_Party` below).

## Flags

| Flag | Meaning | Usually |
|---|---|---|
| `not_found_on_wikipedia` | Title no longer exists (article deleted) | NIL, or a Wikidata item only |
| `disambiguation_page` | Title is now a disambiguation page; the IDs belong to the list page | Wrong; pick the right entry |
| `redirects_to_section` | Title redirects to a section of a bigger article (merged entity); the IDs belong to the bigger article | Wrong for the entity itself |
| `wikidata_differs_from_dbpedia` | Wikipedia's Wikidata ID differs from DBpedia's | Confirms one of the above; DBpedia often keeps the old, entity-specific item |
| `pageid_differs_from_dbpedia` | Wikipedia's page ID differs from DBpedia's | (never fired, see [Known limitations](#known-limitations)) |
| `no_wikidata_id` | Page exists but has no Wikidata item | Check |
| `unverified_no_dbpedia_info` | Renamed page; DBpedia had nothing to compare | Usually fine |
| `dbpedia_request_failed` | DBpedia did not answer | Rerun |

## Manual decisions (`overrides.tsv`)

Tab-separated:

```
dbpedia_uri	index	wikipedia_pageid	wikidata_id	wikipedia_title	note
http://dbpedia.org/resource/Harry_Carey		835672	Q1344801	Harry Carey (actor)
http://dbpedia.org/resource/Cyril_Bruce		NIL	NIL		NIL
http://dbpedia.org/resource/Labour_Party	1_Artist_train_2	19279158	Q9630	Labour Party (UK)
```

- **Empty `index`:** the fix applies to every occurrence of the URI.
- **Filled `index`:** the fix applies to that record only, and overrides a URI-wide fix.
- **`NIL` or empty ID:** the entity has no page / no item. Both NIL means the entity is NIL. A row
  can have a Wikidata ID but no page ID (e.g. `Allen_Forrest`: deleted article, item still exists).
- Deleting a line and rerunning restores the automatic result.

### Decisions worth knowing

- **Disambiguation pages** were resolved from the sentences, e.g. `Ardmore_Airport` → Ardmore
  Airport (New Zealand), `Harry_Carey` → Harry Carey (actor), `Patrick_Allen` → Patrick Allen
  (governor-general), `3Arena` → 3Arena (Dublin), `Asphalt` → Asphalt concrete (runway surface).
- **`Labour_Party` refers to two entities in the dataset**: the UK Labour Party (Manchester
  sentences, 2 records) and the Labour Party of Argentina (Juan Perón sentences, 8 records). It is
  decided per record.
- **`Pontiac_`** (trailing underscore) is a typo in the dataset; mapped to Pontiac (automobile).
- **Deleted articles** (minor musicians, record labels, albums) are NIL.

### Convention: entities without their own article

An entity is never linked to a related or bigger article. If its article was merged into another
one, or it never had one, the page ID is `NIL` and the Wikidata ID is the entity's own item, or
`NIL` if it has none. That way neither ID names anything other than the entity in the sentence.

| Link | Page ID | Wikidata ID | Note |
|---|---|---|---|
| `Aenir` | NIL | Q15032962 | Novel; article merged into *The Seventh Tower* |
| `Mid-Atlantic_Regional_Spaceport_Launch_Pad_0` | NIL | Q6840641 | Article merged into *Mid-Atlantic Regional Spaceport* |
| `Bedford_Aerodrome` | NIL | Q16983955 | Article merged into *Bedford Autodrome* |
| `Mantecorp` | NIL | NIL | Company acquired by Hypera Pharma; no own item found |
| `Southern_sludge` | NIL | NIL | Subgenre merged into *Sludge metal*; no own item found |
| `Allen_Forrest`, `Crucial_Blast`, `Valer-Daniel_Breaz`, `Taquirari` | NIL | own item | Deleted or no English article |

The Wikidata IDs of the first three come from DBpedia and should be checked once on Wikidata.

Renamed entities are linked to their current article (same entity, new name), e.g.
`Northrop_Grumman_Innovation_Systems` → Orbital ATK, `Uruguayan_Primera_División` → Liga AUF
Uruguaya, `Coupé` → Coupe.

## Linked data files

`add_links_to_data.py` writes a copy of each data file with the IDs added:

```bash
python dataset_construction/6_linking/add_links_to_data.py \
  --input_files build/full/train_full.jsonl build/full/dev_full.jsonl build/full/test_full.jsonl \
  --uri_map data/go-kgc/annotation/wikipedia_mapping/dbpedia_uri_to_wikipedia.json \
  --output_folder build/linked
```

- Every item in `entity_links`, and every anchor with `anchor_type == "entity"` (pronouns
  included), gets `wikipedia_pageid`, `wikidata_id`, `wikipedia_title` and `link_status`
  (`ok`, `manual`, `manual_nil`, or `no_uri` where the dataset has no URI).
- Per-record decisions are applied, so `Labour_Party` gets the UK or the Argentine party depending
  on the record.
- The keys `completion` and `messages` are dropped (`--drop_keys` changes which keys; pass it with
  nothing after it to keep everything). Nothing else changes, and the script refuses to overwrite
  the original files.
- Rerun it after any change to `overrides.tsv` (and the mapping rerun), so the linked files stay in
  sync.

## Review page (`review_annotator.html`)

Open the file in a browser (no installation needed).

1. **Load needs_review.tsv** from `build/wiki_maps/`.
2. **Load data .jsonl**: the original dataset files (`train_full.jsonl`, `dev_full.jsonl`,
   `test_full.jsonl`), not the `entity_mentions_*` outputs. The header shows which data is loaded.
3. For each link: read the sentences (the words referring to the entity are highlighted, including
   pronouns), look up the right entity in the *Disambiguation entries*, *Wikipedia search* or
   *Wikidata search* tab, and click **use**.
4. Save with **Save manual mapping** (`Ctrl+Enter`), **Accept automatic** (`a`) or **Mark NIL**
   (`n`). Decisions apply to the ticked sentences; to split a link, tick one group, save, then tick
   the next.
5. **Export overrides.tsv**, save it as `data/go-kgc/annotation/wikipedia_mapping/overrides.tsv`, rerun the script with `--uri_map`.

Progress is kept in the browser between visits. To continue elsewhere, load the exported
`overrides.tsv` with **Load overrides.tsv**.

## Coreference

Some entity anchors are pronouns or other coreferent forms (`it`, `he`, `LA`, `Israeli`). The
dataset already resolves them: each triplet's `subject_grounding` / `object_grounding` points to
the anchor, and `subject` / `object` holds the canonical name, which always matches an
`entity_label`. The mention files use this to give every anchor its gold entity (`mention`,
`is_coreferent`).

At inference time there are no gold links or coreference annotations. The plan is to use the
model's own predicted triplets: the model is trained to write the resolved name in
`subject`/`object`, so candidate generation searches with those names, not the anchor text.
Pronoun anchors then inherit the link of their antecedent. Coreference accuracy can be measured
on dev by comparing the predicted names for pronoun anchors with the gold ones.

## Candidate generation

Candidates come from **Wikipedia full-text search**, and each candidate's Wikidata ID is saved
too, so results can be evaluated on either ID.

Why Wikipedia rather than Wikidata search:

- The gold entities come from DBpedia, which is extracted from Wikipedia; 98% of the links still
  have an English Wikipedia page.
- Wikipedia search ranks by article text and popularity and matches through redirects (aliases).
  Wikidata's name search mostly matches the start of names and returns many near-duplicates
  (disambiguation items, scholarly articles, items without an article).
- The same request returns each candidate's Wikidata ID, so nothing is lost.

Wikidata remains useful later, e.g. to filter candidates by type ("instance of") using the
predicted entity types.

### Step 1: candidates per mention

```bash
python dataset_construction/6_linking/generate_wikipedia_candidates.py \
  --mention_files data/go-kgc/annotation/wikipedia_mapping/entity_mentions_train.jsonl data/go-kgc/annotation/wikipedia_mapping/entity_mentions_dev.jsonl data/go-kgc/annotation/wikipedia_mapping/entity_mentions_test.jsonl \
  --output_folder build/candidates --num_candidates 50
```

- Searches with the `mention` field (the coreference-resolved name). Each distinct query is
  searched once, however often it occurs.
- `--query_field anchor_text` searches the text as written instead (results go to separate
  files). Not needed for our pipeline, because the extraction model always predicts the resolved
  name.
- `--fuzzy` adds Wikipedia's `~` fuzzy operator. `--workers` sets parallel requests (default 4;
  keep it small).
- Results are cached in `search_cache_<query_field>.json`; an interrupted or partly failed run
  continues where it stopped when you rerun the same command.

Output `build/candidates/candidates_<split>.jsonl` (in the release: `candidates/`): one row per mention, i.e. the mention row plus

| Field | Meaning |
|---|---|
| `query` | The string that was searched |
| `candidates` | Ranked Wikipedia page IDs (up to 50) |
| `candidate_qids` | Wikidata IDs in the same order (`null` = page has no item) |
| `gold_rank` | 1-based rank of `gold_pageid` in `candidates`, or `null` if absent |
| `search_failed` | `true` if the search failed on every attempt (rerun to retry) |

The script prints recall@1/5/10/20/50 per split, overall and separately for coreferent and
non-coreferent mentions, and saves it to `recall_summary_<query_field>.json`.

**NIL mentions get candidates too**, because at inference time it is unknown which mentions are
NIL, and the linker has to learn to answer "none of these". They are left out of the recall numbers
(no correct page exists) and counted separately. This includes the seven entities that have only a
Wikidata item, which Wikipedia search cannot return.

### Step 2: candidate descriptions

```bash
python dataset_construction/6_linking/generate_wp_cand_descriptions.py \
  --cand_files data/go-kgc/candidates/candidates_train.jsonl data/go-kgc/candidates/candidates_dev.jsonl data/go-kgc/candidates/candidates_test.jsonl \
  --output_file build/kb/cand_descriptions_wp.json
# the release's KB format (title, long_description, sameAs, is_disambiguation):
python dataset_construction/7_release/convert_kb.py build/kb/cand_descriptions_wp.json build/kb/entities.json
```

Collects the distinct page IDs of all candidate files and fetches each page once. Output:

```json
{
  "3533585": {
    "wikipedia_title": "Ardmore Airport (New Zealand)",
    "wikipedia_summary": "<intro section as plain text>",
    "short_description": "<Wikipedia short description>",
    "wikidata_id": "Q2791673",
    "disambiguation": false
  },
  "12345": null
}
```

`null` means the page no longer exists. The run ends with counts of missing pages, empty
summaries, disambiguation pages and pages without a Wikidata ID. Pages already in the output file
are not fetched again, so a rerun only fetches what is missing.

On the cluster, run it as a Slurm job (CPU partition, no GPU needed), from the folder that
contains the script:

```bash
sbatch dataset_construction/6_linking/run_wp_cand_descriptions.sh candidates data/go-kgc/kb/entities.json
```

The job uses every `candidates_*.jsonl` in the folder, stops right away if the node cannot reach
Wikipedia, and ends with `[Check] N of N candidate pages fetched`. If pages are missing (time limit,
failed requests), resubmit the same command; it continues where it stopped. A handful of missing
pages can also be fetched by running the Python command directly on the login node.

Result: **96,715 distinct candidate pages**, all fetched. 3,451 are disambiguation pages (dropped
from the prompts), 181 have an empty intro (the short description is used instead), 82 have no
Wikidata ID.

Fixed compared to the earlier version of this script:

- The API returns at most 20 intro extracts per request. The old version asked for 50 at a time,
  so about 30 of every 50 summaries came back empty without an error. Batches are now 20, and API
  continuation is followed.
- Pages were fetched per mention, so frequent candidates were downloaded many times; now each page
  is fetched once.
- Retries never happened (errors were caught inside the decorated function); they do now.
- The Wikidata ID and short description are stored as well.

## Linking prompts

`compile_linking_prompts.py` builds one prompt per entity mention. Run it once per split:

```bash
python dataset_construction/6_linking/compile_linking_prompts.py \
  --candidates   data/go-kgc/candidates/candidates_train.jsonl \
  --data         build/linked/train_full.jsonl \
  --descriptions data/go-kgc/kb/entities.json \
  --output       build/prompts/linking/train.jsonl \
  --shuffle-candidates
```

(dev and test the same way with their files.) `--data` only needs `index`, `input_text` and the
`triplets` (anchor spans and types), so the `build/full/` files work too. `--descriptions` takes either format of the KB.

### Prompt design

- **System prompt:** the same knowledge-graph-construction system prompt as the extraction task,
  with entity linking added.
- **One mention per prompt.** A text with several mentions gives several prompts, each with only
  that occurrence marked; this includes repeated mentions of the same entity and pronouns.
- **Mention marker `[[ … ]]`**, inserted at the anchor's character span (not by string search, so
  the right occurrence is marked). `[[ ]]` has a distinct start and end, is Wikipedia's own link
  syntax (so models associate it with "this refers to an entity"), and occurs in none of our
  texts. To change it, edit `MARK_OPEN`/`MARK_CLOSE` and the instruction text together.
- **Mention as written + "Refers to"** (the resolved name), so pronoun mentions such as "it" can be
  linked, and the **entity type**. Both come from the gold triplets here; for end-to-end
  evaluation they must come from the extraction model's predicted triplets. Types are assigned per
  triplet, so one anchor can have several (e.g. "Paulo Sousa" is SoccerManager in the `manager`
  triplet and SoccerPlayer in the `club` triplet). All of them are shown, in order of first
  appearance, as `SoccerManager / SoccerPlayer`, and the instructions explain that they describe
  the same entity.
- **Candidates:** the top 10 search results after removing disambiguation pages (so the list can
  reach search rank 11–12), each as `ID: <page ID> | <title> | <short description>. <first
  sentences of the intro, up to 300 characters>`.
- **Answer:** the Wikipedia page ID copied from the list, or exactly `None of the candidates`.
  The instructions make this an explicit choice: pick the candidate that *is* the entity, never one
  that is only related or shares the name; otherwise answer None. Using page IDs directly means no
  mapping from list numbers back to IDs.
- **Shuffling** (`--shuffle-candidates`): the candidate order is shuffled, deterministically per
  mention (`--seed`), so the model learns from the descriptions instead of from the position (the
  first search result is correct ~89% of the time).

Options: `--top-k` (default 10), `--desc-chars` (300), `--keep-disambiguation`,
`--shuffle-candidates`, `--seed` (13), `--full-output` (extra file with all fields for error
analysis), `--report` (report path stem).

### Output

The `--output` file (in the release: `prompts/linking/<split>.jsonl`), one row per mention:

| Field | Meaning |
|---|---|
| `index` | Record index |
| `mention_id` | `<index>@<start>-<end>`, unique per mention |
| `messages` | System + user message |
| `completion` | Target: gold page ID (string) or `None of the candidates` |
| `correct_answer` | Same value as `completion` |
| `label_type` | `in_candidates`, `nil_entity` (no Wikipedia page) or `gold_not_retrieved` (gold page exists but is not in the top 10) |
| `gold_pageid` | Gold Wikipedia page ID as a string, or `null` (kept for `gold_not_retrieved` rows) |
| `gold_wikidata_id` | Gold Wikidata ID, or `null` |
| `candidates` | Shown page IDs (strings), in prompt order |
| `candidate_qids` | Their Wikidata IDs, same order |

Page IDs are strings, matching the model's answer; compare predictions as strings.

Each run also writes a report to `reports/` next to the output: `<output stem>_report.txt` (exactly
what was printed) and `<output stem>_report.json` (settings and counts): label types, how many prompts have fewer than
10 or no candidates, and the position of the correct candidate in the shown list.

### Results

All three splits were compiled with `--shuffle-candidates`, top 10, 300 characters:

| | train | dev | test |
|---|---|---|---|
| Prompts | 17,950 | 2,502 | 5,547 |
| Gold among the 10 shown (`in_candidates`) | 96.4% | 96.6% | 96.3% |
| NIL entity (`nil_entity`) | 2.0% | 2.2% | 1.9% |
| Gold not retrieved (`gold_not_retrieved`) | 1.6% | 1.2% | 1.9% |
| Target `None of the candidates` | 3.6% | 3.4% | 3.8% |
| Prompts with fewer than 10 candidates | 315 | 54 | 44 |
| Prompts with no candidates | 6 | 0 | 0 |
| Anchors with several types (shown as `A / B`) | 88 | 11 | 44 |

No mentions were skipped, no candidate lacked a description, and no entity type was unknown. The
correct candidate is spread evenly over positions 1–10, so the shuffling works.

### Things to keep in mind

- **Dev and test are shuffled too.** That tests disambiguation from text and descriptions alone,
  consistent with training, but drops Wikipedia's ranking, a real signal at inference. Report the
  "take the first search result" baseline (R@1 ≈ 0.89–0.90 in `recall_summary_mention.json`) next
  to the model; it cannot be computed from shuffled files. Compile dev/test without
  `--shuffle-candidates` to evaluate with the search order instead.
- **"None of the candidates" is rare (3.4–3.8%).** Always choosing a candidate already scores ~96%
  accuracy, so report precision and recall of `None of the candidates` separately, and per
  `label_type`. If the model rarely predicts None, oversample those rows in training.
- **Six train prompts have no candidates** (target None). Probably failed or empty searches: check
  `search_failed` in `data/go-kgc/candidates/candidates_train.jsonl`, rerun the candidate script (it only
  retries those) and recompile train.

## Known limitations

- **`dbpedia_pageid` is always empty.** The DBpedia query for `dbo:wikiPageID` returns nothing, so
  only the Wikidata comparison works. Not yet investigated.
- **Agreement with DBpedia does not prove a mapping is right.** Today's DBpedia is rebuilt from
  today's Wikipedia, so for some disambiguation pages both sources agree on the wrong ID. Only the
  `disambiguation_page` flag caught those.
- **Only risky URIs are cross-checked** by default. A title that now belongs to a completely
  different entity, without a redirect, would pass as `ok`. Rare; `--cross_check all` checks
  everything.
- **A URI used for several entities is only found if it was flagged.** `Labour_Party` was found
  because its title is a disambiguation page. A URI that maps cleanly to one page but is used for
  different entities in the dataset would not be flagged.
- **Three Wikidata IDs are taken from DBpedia without checking** (`Aenir`, `Bedford_Aerodrome`,
  `Mid-Atlantic_Regional_Spaceport_Launch_Pad_0`, see the convention above).
- **NIL mentions** have `null` gold IDs. Decide whether evaluation excludes them or treats "no
  link" as correct, and report which.
