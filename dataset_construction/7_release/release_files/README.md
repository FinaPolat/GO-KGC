# GO-KGC dataset (v1.0)

**Grounded, ontology-based knowledge graph construction from text.** 10,171 English texts,
each annotated with its gold triples under an ontology aligned to DBpedia. For every
triple, the subject, relation and object are grounded in the text: each anchor has a
character span and a type (entity, relation or literal). Every entity is linked to DBpedia,
Wikipedia and Wikidata, with one record per mention, including coreferent ones ("its",
"the airport"). The dataset comes with an entity knowledge base of 96,715 Wikipedia
pages, 50 retrieved candidates per mention, the training and evaluation prompts, and the
complete annotation record: LLM answers, review decisions and reports.

GO-KGC is an adaptation of the OSKGC benchmark (Wang and Iwaihara, 2025), which is built on
WebNLG. It is the dataset of the paper *GO-KGC: Grounded, Ontology-based Knowledge Graph
Construction with Small, Locally Deployable Language Models* (Polat, Tiddi and Groth,
submitted to ESWC 2027).

| | |
|---|---|
| Version | 1.0 |
| DOI | `<ZENODO DOI>` |
| Code | `<GITHUB URL>` (the pipeline, the evaluation and the scripts that built this dataset) |
| Models | [FinaPolat/Qwen3-8B-GO-KGC-sft-joint-epoch1](https://huggingface.co/FinaPolat/Qwen3-8B-GO-KGC-sft-joint-epoch1), GGUF: [FinaPolat/Qwen3-8B-GO-KGC-joint-gguf](https://huggingface.co/FinaPolat/Qwen3-8B-GO-KGC-joint-gguf) |
| Licence | data CC BY-NC-SA 4.0; code Apache-2.0; Wikipedia text CC BY-SA 4.0 (see `LICENSE`) |
| Language | English |
| Contact | Fina Polat, University of Amsterdam, f.yilmazpolat@uva.nl |

## Contents

| Folder | Contents |
|---|---|
| `data/` | `train.jsonl` (7,080), `dev.jsonl` (990), `test.jsonl` (2,101): one record per text. `summary.json` gives the counts. |
| `documents/<split>/` | multi-sentence documents for end-to-end evaluation, built by joining up to 10 texts of a category (733 train, 124 dev, 237 test). `docs/<category>/*.txt` holds the documents, `ontologies/<category>/` the category's two ontology files, and `documents_source.jsonl` the gold with document offsets. |
| `ontology/` | the 57 category ontologies aligned to DBpedia: `classes/<category>_classes.ttl` (classes, labels, hierarchy) and `relations/<category>_relations.ttl` (relations, domains, ranges; imports the classes file). Also `alignments/` (every original OSKGC IRI → its DBpedia IRI, as `owl:equivalentClass`/`owl:equivalentProperty`), `classes/hierarchy.ttl` (the unified hierarchy), `hierarchy.xml` (the same tree, for the structural-similarity metric) and `corrections/` (the reviewed correction lists). |
| `kb/entities.json` | the entity knowledge base: the 96,715 Wikipedia pages that were candidates for any mention, with title, short and long description, `sameAs` (Wikipedia, Wikidata) and a disambiguation flag. |
| `candidates/candidates_<split>.jsonl` | the top 50 Wikipedia search results for every entity mention, with the gold page's rank |
| `prompts/` | `extraction/<split>.jsonl` and `linking/<split>.jsonl` hold the prompts and targets for fine-tuning and evaluation. `linking/train_sampled.jsonl` (3,000) and `dev_sampled.jsonl` (500) are the linking training sample. |
| `annotation/` | how the annotation was made. `anchors/` holds the LLM prompts, the GPT-6-luna answers, the automatic checks, the review decisions, the final anchors, the review pages and the 12 rejected records. `entity_links/` holds the link review (2,711 decisions) and every changed link. `wikipedia_mapping/` holds the DBpedia → Wikipedia/Wikidata mapping with its manual overrides and the Wikipedia search results. `release_corrections.json` lists 4 fixes made at release. |
| `reports/` | statistics (`STATS.md`) and the report of every construction stage; `check_report.md` is the consistency check of this release |
| `sources/oskgc/` | the OSKGC benchmark files the dataset was built from (with their licence) |
| `MANIFEST.json`, `SHA256SUMS` | version, counts and a checksum per file |

## Record format

One JSON object per line in `data/<split>.jsonl`:

```json
{
 "index": "1_Airport_dev_3", "split": "dev",
 "input_text": "Amsterdam Airport Schiphol is located in Haarlemmermeer.",
 "ontology": {"category": "1_Airport", "classes": ["AdministrativeRegion", "Aircraft", ...],
              "relations": [{"name": "location", "domain": ["ArchitecturalStructure", "Organisation"],
                             "range": ["ArchitecturalStructure", "Place"]}, ...],
              "hierarchy": [["Airport", "ArchitecturalStructure"], ...]},
 "anchors": [{"anchor_text": "Amsterdam Airport Schiphol", "anchor_type": "entity", "span": [[0, 26]]},
             {"anchor_text": "is located in", "anchor_type": "relation", "span": [[27, 40]]},
             {"anchor_text": "Haarlemmermeer", "anchor_type": "entity", "span": [[41, 55]]}],
 "triplets": [{"subject": "Amsterdam Airport Schiphol", "subject_type": "Airport",
               "relation": "location",
               "object": "Haarlemmermeer", "object_type": "City",
               "subject_grounding": {"anchor_text": "Amsterdam Airport Schiphol", "anchor_type": "entity", "span": [[0, 26]]},
               "relation_grounding": {"anchor_text": "is located in", "anchor_type": "relation", "span": [[27, 40]]},
               "object_grounding": {"anchor_text": "Haarlemmermeer", "anchor_type": "entity", "span": [[41, 55]]},
               "relation_cue": "lexical"}],
 "entities": [{"label": "Haarlemmermeer", "URI": "http://dbpedia.org/resource/Haarlemmermeer",
               "sameAs": ["https://en.wikipedia.org/?curid=120142", "http://www.wikidata.org/entity/Q9924"],
               "status": "linked", "reviewed": false,
               "mentions": [{"anchor_text": "Haarlemmermeer", "span": [[41, 55]], "coreferent": false}]}, ...],
 "provenance": {"anchors": "human_accepted", "links_corrected": [], "release_corrections": []}
}
```

| Field | Meaning |
|---|---|
| `ontology` | the category's ontology: every class, every relation with its domain and range (`xsd:` datatypes for literals), and the `[child, parent]` class edges. Names are the `rdfs:label`s of `ontology/`. |
| `anchors` | every text span a triple is grounded in. `span` lists `[start, end)` character offsets. A discontinuous anchor such as "capital of ... is" has one span per part, separated by " ... " in `anchor_text`. 1,883 anchors are discontinuous. |
| `triplets` | the gold triples. `subject`/`object` hold the entity's canonical name; their groundings may be a pronoun or another coreferent phrase. `subject_type`/`object_type` are the most specific class (or an `xsd:` datatype for a literal object). `relation_cue` is `lexical` if a phrase in the text expresses the relation, or `structural` if it follows from the sentence's structure (e.g. apposition). |
| `entities` | one entry per distinct entity. `URI` is its DBpedia resource, or null. `sameAs` gives its Wikipedia page (by page ID, which stays valid when the page is renamed) and Wikidata item. `mentions` are its entity anchors; a mention is `coreferent` if its text differs from the label. |
| `entities.status` | `linked`: DBpedia, Wikipedia and Wikidata. `wikidata_only`: DBpedia and Wikidata, but no Wikipedia page of its own (e.g. merged into another article). `dbpedia_only`: DBpedia only. `nil`: no target in any of the three. What counts as NIL therefore depends on the target KB. |
| `entities.reviewed` | the DBpedia → Wikipedia/Wikidata mapping was decided by hand |
| `provenance.anchors` | `auto`: proposed by GPT-6-luna and passed every automatic check. `human_fixed`: corrected in review. `human_accepted`: reviewed and accepted unchanged. |
| `provenance.links_corrected` | gold DBpedia links of this record that the link review changed (old URI, new value, how decided) |
| `provenance.release_corrections` | fixes made at release (see below) |

The prompts in `prompts/` are those of the GO-KGC models. `extraction/` gives the system
and user messages and the target JSON (anchors and triplets without spans). `linking/`
gives the prompt for one marked mention with its top 10 candidates, the answer (a page ID
or "None of the candidates"), the label type (`in_candidates`, `gold_not_retrieved`,
`nil_entity`) and the candidate IDs.

## Statistics

| | train | dev | test | total |
|---|---|---|---|---|
| texts | 7,080 | 990 | 2,101 | 10,171 |
| gold triples | 13,757 | 1,918 | 4,088 | 19,763 |
| distinct entities per text, summed | 17,637 | 2,469 | 5,453 | 25,559 |
| — linked (DBpedia, Wikipedia, Wikidata) | 17,285 | 2,413 | 5,352 | 25,050 |
| — Wikidata only | 81 | 24 | 16 | 121 |
| — DBpedia only | 169 | 24 | 39 | 232 |
| — NIL | 102 | 8 | 46 | 156 |
| entity mentions | 17,952 | 2,502 | 5,547 | 26,001 |
| — coreferent | 1,898 | 251 | 626 | 2,775 |
| anchors: GPT-6-luna, passed checks | 6,795 | – | 2,004 | 8,799 |
| anchors: reviewed and fixed | 285 | 60 | 97 | 442 |
| anchors: reviewed and accepted | – | 930 | – | 930 |
| texts with a corrected gold link | 2,802 | 361 | 842 | 4,005 |

The texts have 1 to 3 triples (OSKGC's sizes; mean 1.9) and 14 words on average.
4,354 triples (22%) have a literal object. The 57 categories are 19 domains × 3 sizes
(e.g. `1_Airport`, `2_Airport`, `3_Airport`: texts of 1, 2 and 3 triples). The ontologies
have 18–62 classes (474 distinct) and 15–72 relations (567 distinct). 36% of the classes
and 50% of the relations are DBpedia terms; the rest are local terms without a DBpedia
match.

For linking, the gold page is among the top 10 Wikipedia search results for 97.7% of the
linkable test mentions, and among the top 50 for 98.8% (`reports/linking/candidate_recall.json`).
`reports/STATS.md` has detailed statistics of the ontologies and the data; it describes the
data before the anchor review (10,183 texts, see below).

## How it was made

Every step is a script, and every decision is a stored list. The scripts are in the code
repository (`dataset_construction/`). One command rebuilds this release from `sources/`,
`annotation/` and the DBpedia ontology file, and checks that every rebuilt file equals the
released one byte for byte.

1. **Ontology alignment.** Each class and relation of the 57 OSKGC ontologies was matched to
   the DBpedia ontology by name. A match was accepted only after a check (the term exists;
   object vs datatype property agrees).
   - Two broken IRIs were repaired: Urdu labels used as IRIs for Film and Fungus.
   - 29 relations whose values are names or codes (e.g. runwayName) were made text-valued.
   - 9 class and domain/range corrections were applied, 60 times across the files.
   - Repeated domains and ranges were merged into `owl:unionOf`.
   - OSKGC's own domains and ranges for DBpedia properties are kept in the relations files, so the
     classes files state nothing about DBpedia's terms that DBpedia does not.
   - The alignment matched 76 local classes and 1,582 local relation entries to DBpedia terms.
2. **Datapoints.** Each OSKGC entry became one record. Objects of text-valued relations
   became literals (1,064 triples). Every triple was checked against its relation's domain
   and range; no violations remain.
3. **Gold entity links.** Every gold DBpedia link was checked against DBpedia (existence,
   redirects, disambiguation pages) and then decided by hand: 2,711 decisions.
   - 4,027 links were corrected, 98.6% of them to another entity. For example, Austin became Austin, Texas,
     and English became English language.
   - 901 missing links were recovered.
   - 45 links were set to none (no DBpedia page).
   - Afterwards, 99.4% of the gold entities have a DBpedia resource.
4. **Anchors.** For every triple, GPT-6-luna (OpenAI Responses API) filled in where its
   subject, relation and object occur in the text. The prompt was fill-in-the-blank: the
   model could choose only the anchor text and its occurrence, while triples, types and
   anchor types were fixed.
   - The run used 17.8 million tokens and cost US$4.43.
   - Automatic checks then verified every answer:
     - the model changed nothing outside the blanks and filled in every blank;
     - every anchor is found in the text as whole words, at the given occurrence, and no anchor cuts a word;
     - subject and object do not share a span;
     - an entity found inside a longer entity does not also occur on its own, which would point to the wrong occurrence.
   - The flagged records (all of dev; 295 train, 99 test) were reviewed by hand.
   - 12 records whose anchors could not be placed unambiguously were rejected: 10 train, 2 test
     (`annotation/anchors/rejected.jsonl`).
5. **Wikipedia and Wikidata.** Every DBpedia link was mapped to its English Wikipedia page
   and Wikidata item. Uncertain mappings were decided by hand (76 overrides), such as redirects to a section of
   another page or disambiguation pages. For every mention, the top 50
   Wikipedia search results became the candidates. Their descriptions (title, short
   description, introduction) make up `kb/entities.json`, retrieved from Wikipedia on
   `<RETRIEVAL DATE>`.
6. **Release.** A consistency check of all records (`reports/check_report.md`) found 3
   records where one entity anchor span grounded two different entities. These were fixed (`provenance.release_corrections`):
   - Two nationality triples were grounded on the wrong occurrence of "Polish" or "Spanish".
   - One gold triple (AIDS academicDiscipline HIV) cannot be grounded in its text, which names only HIV/AIDS, so it was removed.

All manual decisions were made by one annotator, the first author.

## Quality and limitations

- **Anchors without human review.** 6,795 train and 2,004 test records passed the
  automatic checks and were not reviewed by hand. Dev was reviewed in full: of the dev
  records that had passed the checks, 2% still needed a fix, an estimate of the remaining
  anchor error rate in train and test.
- **One annotator.** All manual decisions were made by one person, so no inter-annotator
  agreement can be reported.
- **Closed knowledge base.** `kb/entities.json` holds the candidates retrieved for the
  dataset's own mentions, train, dev and test, so it contains the gold page of 99.5% of the
  linkable test mentions. Linking against it is easier than linking against all of
  Wikipedia. The GO-KGC pipeline can also link against the live Wikipedia API.
- **Literal datatypes.** 153 literal objects are typed `xsd:string` where their relation's
  range is `xsd:date`, `xsd:gYear` or `xsd:decimal`. Some of those ranges are themselves too
  narrow: ISBN and ISSN numbers are not decimals. The values are kept as in OSKGC.
- **Overlap with train.** OSKGC reuses entities and triples across splits: 78% of the
  distinct test entities and 59% of the distinct test triples also occur in train, while
  only 2 test texts do (`reports/STATS.md`, section 3).
- **Relation name.** DBpedia's `youthClub` replaces OSKGC's `youthclub` throughout this
  release. The data annotated with the original name was renamed afterwards; see
  `dataset_construction/README.md` in the code repository.
- **Domain.** The texts are short, encyclopaedic English (WebNLG), on 19 domains.

## Changes compared with OSKGC

| Change | Count |
|---|---|
| Local classes and relations replaced by DBpedia IRIs | 76 class and 1,582 relation entries, 12 hierarchy classes |
| Broken DBpedia IRIs repaired | Film and Fungus, in 8 files and the hierarchy |
| Relations made text-valued; their entity objects written as literals | 29 relations; 1,064 objects |
| Class, domain and range corrections | 9, applied 60 times |
| Gold entity links corrected / recovered / set to none | 4,027 / 901 / 45 |
| Anchors with character spans | for every subject, relation and object (all 19,763 triples) |
| Wikipedia page IDs and Wikidata IDs | for every entity, where they exist |
| Records removed | 12 (anchors could not be placed unambiguously) |
| Gold triples removed | 1 (cannot be grounded in its text) |

Every change is traceable: `ontology/alignments/` maps every original IRI,
`annotation/entity_links/changes.csv` lists every changed link, and `reports/` has a report
per stage.

## Using the data

```python
import json
records = [json.loads(line) for line in open("data/test.jsonl", encoding="utf-8")]
for r in records[:1]:
    for t in r["triplets"]:
        s, e = t["subject_grounding"]["span"][0]
        print(t["subject"], t["relation"], t["object"], "| subject read from:", r["input_text"][s:e])
```

Evaluation with the GO-KGC code repository, given predictions in its format:

```bash
python evaluation/evaluate.py --source data/test.jsonl --predictions <predictions.jsonl> \
    --linking_gold prompts/linking/test.jsonl --linking_predictions <linking_predictions.jsonl> \
    --hierarchy_xml ontology/hierarchy.xml --output_dir results/
```

## Licence

The data is CC BY-NC-SA 4.0, as an adaptation of OSKGC and WebNLG, which are non-commercial.
The code is Apache-2.0. The Wikipedia text in `kb/entities.json` is CC BY-SA 4.0. The full
terms and attributions are in `LICENSE`. DBpedia is CC BY-SA 3.0, and Wikidata is CC0.

GO-KGC is not endorsed by, or affiliated with, the authors of OSKGC.

## Citation

```bibtex
@inproceedings{polat2027gokgc,
  title     = {{GO-KGC}: Grounded, Ontology-based Knowledge Graph Construction with Small, Locally Deployable Language Models},
  author    = {Polat, Fina and Tiddi, Ilaria and Groth, Paul},
  booktitle = {The Semantic Web -- ESWC 2027},
  note      = {Submitted},
  year      = {2027}
}

@dataset{polat2027gokgc_data,
  title     = {{GO-KGC} dataset},
  author    = {Polat, Fina and Tiddi, Ilaria and Groth, Paul},
  version   = {1.0},
  publisher = {Zenodo},
  doi       = {<ZENODO DOI>},
  year      = {2027}
}
```

Please also cite OSKGC: Dali Wang and Mizuho Iwaihara, *OSKGC: A benchmark for Ontology
Schema-based Knowledge Graph Construction from Text*, 2025, https://doi.org/10.5281/zenodo.15297020.

## Acknowledgements

This work is funded by the European Union's Horizon Europe research and innovation
programme within the ENEXA project (grant agreement no. 101070305).

## Authors

Fina Polat (University of Amsterdam), Ilaria Tiddi (Vrije Universiteit Amsterdam),
Paul Groth (University of Amsterdam).
