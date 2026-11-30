# OSKGC data preparation pipeline

Last updated: 2026-11-10

## Overview

The pipeline turns the OSKGC benchmark into DBpedia-aligned ontologies and one JSON line per text, ready to fill extraction and entity-linking prompts. Every change to the original release is made by a script from a reviewable list, and every script writes a report of what it changed.

**Inputs**

- **OSKGC category ontologies** (e.g. 1_Airport, 1_Artist): classes mostly dbo: IRIs plus some local `cls:` classes; all relations local `rel:` terms.
- **The unified OSKGC hierarchy** (`hierarchy.ttl`): one class tree over all categories.
- **OSKGC data files**, in dev, train and test folders: one data entry per text, with gold triples (subject, predicate, object and both types) and gold DBpedia resource IRIs.
- **The DBpedia ontology** as the reference: `dbo-snapshots.ttl` from DBpedia's ontology-tracker repository on GitHub (790 classes, 2,891 properties). A file rather than the live service keeps the alignment reproducible.

**Outputs**

- Aligned ontologies that use DBpedia IRIs wherever DBpedia has the term, with OSKGC's own domains and ranges in separate constraint files.
- Alignment files that map every original OSKGC IRI to its new IRI.
- Datapoints: one JSON line per text with the text, the category's classes, relations and hierarchy, the gold triples and the gold entity links.
- Reports for every stage, listing what changed and what still needs a decision.

Three scripts do the work: `align_ontology.py` (stages 1–4), `build_datapoints.py` (stage 5) and `check_entity_links.py` with its review page (stage 6); `count_link_changes.py` summarizes the corrected links for the paper. All decisions live in two plain-text files, `literal_relations.txt` and `class_corrections.txt`.

## Pipeline at a glance

```mermaid
flowchart LR
    I["Inputs<br/>OSKGC ontologies, hierarchy<br/>OSKGC data: dev, train, test<br/>DBpedia ontology file"]
    C["Correction files<br/>literal_relations.txt<br/>class_corrections.txt"]
    A["align_ontology.py<br/>stages 1–4"]
    O["Aligned ontologies<br/>classes/, relations/,<br/>alignments/, reports"]
    B["build_datapoints.py<br/>stage 5"]
    K["check_entity_links.py<br/>stage 6: check, review, apply"]
    F["Checked datapoints<br/>dev, train, test"]
    I --> A
    C --> A
    A --> O --> B --> K --> F
    B -. "violations" .-> C
    K -. "new string-valued relations" .-> C
```

The stages run in order; when the datapoint check finds violations or the review marks new string-valued relations, the correction files are updated and stages 1–5 are re-run.

## Stage 1: Align the category ontologies to DBpedia

Each class and relation is matched to the DBpedia ontology by name, and a match is accepted only after a check. The numbers are from the full run over all 57 category files (`alignment_report.md`); a term counts once per file it appears in.

**Classes**

1. Classes that are already dbo: IRIs are checked to exist in DBpedia.
2. Broken dbo: IRIs are repaired through their English label. The source files used DBpedia's Urdu labels as IRIs for two classes: `dbo:فلم` became `dbo:Film` and `dbo:پھُپھُوندی` became `dbo:Fungus`, in 8 category files and the hierarchy.
3. Local `cls:` classes are matched to a dbo: class by name, first exactly, then ignoring case.

**Relations**

1. Each local `rel:` relation is matched to a dbo: property by name.
2. A match is accepted only if both sides agree on the kind: entity-valued (`owl:ObjectProperty`) or text-valued (`owl:DatatypeProperty`). Disagreements are reported, not aligned; stage 2 resolves them.
3. Relations with no match stay local. The report suggests a dbp: IRI for them, which is not checked.

| All 57 category files | Already dbo: | Matched to dbo: | Kind disagreement | Kept local |
| --- | --- | --- | --- | --- |
| Class entries (2,255) | 1,841 | 76 | 0 | 324 |
| Relation entries (1,865), first run | 0 | 1,528 | 66 | 271 |
| Relation entries (1,865), after the text-valued list | 0 | 1,582 | 12 | 271 |

The other 14 class entries are the 8 repaired Urdu IRIs and the 6 files where `dbo:Family` became local (stage 2). For 1_Artist alone: 41 classes already dbo:, 3 matched (Band, Instrument, NationalAnthem), 2 kept local (Background, CapitalCity); 43 relations matched, 1 kept local (elevationAboveTheSeaLevel).

The first run found 66 kind disagreements (21 distinct relations): OSKGC relations made entity-valued where DBpedia defines them as text-valued. Stage 2 resolves 16 of them. The re-run leaves 12 entries in the 5 relations kept on purpose (representative, course, cuisine, mascot, certification; stage 2), as expected.

## Stage 2: Corrections applied before the alignment

Three kinds of correction fix modelling errors in the original ontologies. They live in two plain-text files, are applied to every category ontology and to the hierarchy, and each applied change is logged in `corrections_report.md`.

**Text-valued relations** (`literal_relations.txt`)

A relation whose value is a name, code or title rather than a thing becomes `owl:DatatypeProperty` with range `xsd:string`. The test: could the object have facts of its own? Haarlemmermeer can (population, mayor); "04/22 Oostbaan" is what a runway is called. The list combines relations DBpedia defines as text-valued and relations whose name says they hold a name or code:

| Relations | Reason | Added |
| --- | --- | --- |
| runwayName, nativeName | a name | first list |
| longName, alternativeName | a name; text-valued in DBpedia | first list |
| iataLocationIdentifier, icaoLocationIdentifier, locationIdentifier | a code (OSKGC typed these objects as `cls:Code`) | first list |
| leaderTitle, background | a title or description; text-valued in DBpedia | first list |
| demonym | text-valued in DBpedia ("Tejano" as a word, not a people) | first list |
| areaCode, postalCode, imdbId, cosparId, gridReference | a code (e.g. 2005-040A); text-valued in DBpedia | after the full run |
| birthName, formerName, latinName, abbreviation | a name (e.g. asteroid designations such as 1928_PC); text-valued in DBpedia | after the full run |
| title, chairmanTitle, office, address, transmission, status, fate | a title or free text (e.g. 101 Ukrop Way, 5-speed manual); text-valued in DBpedia | after the full run |
| codenCode, nickname, fullName | a code or a name; no dbo: counterpart (only `dbp:` infobox properties); marked string in the review (20 of 20, 16 of 19 and 11 of 76 objects) | after the entity-link review |

The list now holds 29 relations. fullName is text-valued because a full name is a name, even when it matches a DBpedia page title; this turned 65 linked objects into literals. Five relations that DBpedia defines as text-valued are deliberately not on the list:

- **representative, course**: same name as a dbo: property with another meaning (in DBpedia, a number). OSKGC means a person and a meal course, so they stay local and entity-valued.
- **cuisine, mascot, certification**: kept entity-valued. The review marked none of their objects as string, so they link to DBpedia entities.

These relations now align to their dbo: versions, which resolves 16 of the 21 kind disagreements found in stage 1.

**Class corrections** (`class_corrections.txt`)

| Correction | Before | After | Why |
| --- | --- | --- | --- |
| `parent Architect Person` | Architect under Scientist | under Person | DBpedia: Person |
| `parent Economist Person` | Economist under Scientist | under Person | DBpedia: Person |
| `parent Hospital Building` | Hospital under Organisation | under Building | DBpedia: building (see stage 3) |
| `parent Project UnitOfWork` | Project under Work | under UnitOfWork | DBpedia: UnitOfWork |
| `local Family` | `dbo:Family` under PlantType | local `cls:Family` under PlantType | `dbo:Family` is a family of people; the data means the plant rank (Poaceae) |
| `add AthleticFunction PersonFunction 1_Athlete` | not declared in 1_Athlete | local `cls:AthleticFunction` under PersonFunction, as in the hierarchy | 4 triples in 1_Athlete use it, with a wrong namespace (`structure#AthleticFunction`) |

A new parent that a category lacks is declared with whatever sits above it in the OSKGC hierarchy, not DBpedia's full chain, so prompts do not gain classes such as Animal or Eukaryote.

**Domain and range corrections** (also in `class_corrections.txt`)

The Hospital and Project fixes left three relations expecting the old parents: the datapoint check found 4 domain and 14 range violations, all on Hospital or ResearchProject. Each relation was fixed against DBpedia's own definition:

| Correction | Before | After | Violations fixed |
| --- | --- | --- | --- |
| `domain bedCount Hospital` | Organisation | Hospital (as in DBpedia) | 4 |
| `range deathPlace Place ArchitecturalStructure` | Organisation \| Place | Place \| ArchitecturalStructure (as birthPlace) | 1 |
| `range discoverer Person Place Work Project` | Person \| Place \| Work | adds Project | 13 |

**Where the corrections landed** (full run, `corrections_report.md`)

| Correction | Category files changed |
| --- | --- |
| parent Architect Person | 8 (Building, Monument, University categories) + hierarchy |
| parent Economist Person | 3 (Scientist) + hierarchy |
| parent Hospital Building | 4 (Building, 1_Politician) + hierarchy |
| parent Project UnitOfWork | 3 (CelestialBody) + hierarchy |
| local Family | 6 (Airport, Food) + hierarchy |
| domain bedCount | 3 (Building) |
| range discoverer | 3 (CelestialBody) |
| range deathPlace | 24 |
| add AthleticFunction | 1 (1_Athlete) |

The deathPlace range is applied wherever the relation occurs, although only 1_Politician had a violation. Most of those files had range Place alone, so they now also accept ArchitecturalStructure; this keeps deathPlace the same in every category, matching birthPlace. No correction matched nothing.

## Stage 3: Align and check the unified hierarchy

After the corrections, every subClassOf edge between dbo: classes in the hierarchy (146) agrees with DBpedia's class tree, and no DBpedia class sits under a local class.

1. The hierarchy goes through the same class matching and corrections as the category files, so the two agree. 12 local hierarchy classes now use dbo: IRIs; 60 stay local (e.g. Runway, Code, PlantType, CapitalCity).
2. Equivalences between hierarchy classes and their per-category copies (e.g. `cls:Runway` = `1_Airport/class#Runway`) move to `hierarchy_alignment.ttl` (73 links). Where both sides became the same dbo: IRI, the link is dropped.
3. Every edge is checked against DBpedia. Before the corrections, 142 agreed, 4 were not in DBpedia and 1 put a DBpedia class under a local one (stage 2).

One edge needed a rule of its own: DBpedia's parent for Hospital is `dbo:building`, lowercase, which is not a defined class. The check accepts a parent that differs only in letter case and notes it in `hierarchy_report.md`.

## Stage 4: Output files

The aligned ontologies use dbo: IRIs. Each category is written as two files: a classes file and a relations file that imports it. The class files state about DBpedia's classes only what DBpedia agrees with; all domains and ranges, OSKGC's own for dbo: relations included, are in the relations files. The original OSKGC files are never modified. A rebuild writes them to `build/alignment/`; the release has them in `ontology/`.

| Folder or file | Contents |
| --- | --- |
| `classes/<category>_classes.ttl` | The ontology header, class declarations, labels and the class hierarchy (`rdfs:subClassOf`), each matched class replaced by its dbo: IRI; unmatched classes keep their local IRI. No equivalence statements. |
| `classes/hierarchy.ttl` | The unified hierarchy with the same replacements and corrections. |
| `relations/<category>_relations.ttl` | The relation declarations (object / datatype), labels, domains and ranges, each matched relation replaced by its dbo: IRI. Declares its own ontology (`<ontology>/relations`) that `owl:imports` the classes ontology. (`--split_constraints`, the earlier layout, is ignored.) |
| `alignments/<category>_dbpedia_alignment.ttl` | `owl:equivalentClass` / `owl:equivalentProperty` from each original OSKGC IRI to its dbo: IRI. |
| `alignments/hierarchy_alignment.ttl` | Hierarchy classes to dbo: and to their per-category copies. |
| `alignment_report.md`, `hierarchy_report.md`, `corrections_report.md` | Status of every term and edge, and every correction applied. |

**Duplicate domains and ranges.** Some relations were declared several times with different domains or ranges, which RDF reads as "all of them at once" (birthPlace would have to be both a Place and an ArchitecturalStructure). With `--union_domain_range` they are merged into one `owl:unionOf` class, read as "any of these". This applies to 177 relation entries.

**Why domains and ranges are in a separate file.** Stating new facts about another vocabulary's terms ("ontology hijacking") is a Linked Data anti-pattern. Keeping OSKGC's domains and ranges in a relations file that imports the classes file leaves DBpedia's terms in the classes file as DBpedia defines them, while the prompts and checks read both files.

## Stage 5: Build the datapoints

`build_datapoints.py` writes one JSON line per data entry, for the dev, train and test folders in one run, keeping each folder's name and structure (`build/datapoints/dev/1_Airport.jsonl`, …).

| Key | Contents |
| --- | --- |
| `index`, `category`, `input_text` | The entry's id (e.g. `1_Airport_dev_3`), its category and its text |
| `classes` | Every class of the category ontology, by name |
| `relations` | Every relation with its domain and range as lists (an `owl:unionOf` becomes a list; datatypes as `xsd:decimal`) |
| `hierarchy` | The category's own subClassOf edges as [child, parent] pairs |
| `triples` | The gold triples: subject, subject_type, relation, object, object_type |
| `entity_links` | Every distinct entity with its gold DBpedia URI, or null when the gold entity is not a DBpedia resource |

**What the script changes on the way**

1. **Original IRIs are translated** to the aligned names, in three steps: the IRI itself, then the alignment files, then the same name in the aligned ontology. Anything still unresolved is listed under "not in ontology".
2. **Objects of text-valued relations become literals.** `res:04/22_Oostbaan` becomes `"04/22 Oostbaan"` with object_type `xsd:string`, and is left out of `entity_links`. This applies only to relations declared text-valued alone: a relation declared as both kinds keeps its entity objects. `season` (SportsTeam) is one, with objects that are either DBpedia season entities ("2014–15 … season") or years.
3. **Entity names come from the gold IRIs**, URL-decoded with underscores as spaces (`dbr:San_Sebasti%C3%A1n_de_los_Reyes` → "San Sebastián de los Reyes"); literals keep their value.
4. **Every triple is checked** against its relation's domain and range, through the class hierarchy (a City passes a Place domain).

`report.md` gives totals per folder and per file, the triples written as literals per relation, the domain and range violations, the triples whose terms are not in the ontology, and the entities that are not DBpedia resources.

**Final run** (with the 29-relation list and the both-kinds rule)

| Split | Entries | Triples |
| --- | --- | --- |
| dev | 990 | 1,919 |
| train | 7,090 | 13,779 |
| test | 2,103 | 4,094 |
| total | 10,183 | 19,792 |

These are the full splits over all categories. The in-domain and out-of-domain experiments train on a subset of the train categories (4,357 records in the earlier SFT set) and hold the remaining categories out.

- **Domain and range violations: 0.** The first build found 4 domain and 14 range violations, all fixed by the stage 2 corrections.
- **Objects written as literals: 1,064** (553 with the first 10-relation list, 949 with 26). The largest: leaderTitle (182), office (143), alternativeName (90), runwayName (83), abbreviation (78), background (77), fullName (76) and demonym (69). In all, 4,364 objects are literals.
- **Not in ontology: 4 triples** (1_Athlete). The source data gives the object type as `structure#AthleticFunction`, a wrong namespace, and 1_Athlete did not declare the class. The `add AthleticFunction` correction (stage 2) declares it, and the builder then matches the 4 triples by name; the next run should report 0.
- **Entities that are not DBpedia resources** (counted per subject and object position): 1,405 (885 subjects, 520 objects), down from 1,630 in the first run.
    - Most are names with punctuation (`' , : & ( ) . + /`) or non-ASCII letters, such as Washington,_D.C., Alison_O'Donnell, Atatürk_Monument, Paraná and Springer_Science+Business_Media. OSKGC seems to have put such names in its own namespace instead of a DBpedia IRI; even plain United_States occurs.
    - Stage 6 resolves them: see its results.

## Stage 6: Verify the gold entity links

Every gold link is checked against DBpedia, then decided by a person; nothing changes without a decision. One review covers all three splits.

1. **Automatic check** (`check_entity_links.py check`): for each entity, does `dbr:<label>` exist on the DBpedia SPARQL endpoint, and is it a redirect or a disambiguation page? Plus the top 5 candidates from DBpedia Lookup. With `--check_all`, existing links are also checked to exist (airport codes such as `dbr:KACY` likely do not). Answers are cached; failed requests are retried on the next run.
2. **Human review** in an HTML page: the sentences with the entity highlighted, clickable candidates, and how often and in which splits the entity occurs. Each entity is decided as one of:
    - a DBpedia URI (a candidate or one typed in);
    - **none**: an entity, but without a DBpedia page; it stays an entity with URI null, a case where the model should abstain;
    - **string**: a value such as a runway name, not an entity; the object becomes an `xsd:string` literal and leaves `entity_links`.
3. **Apply** (`check_entity_links.py apply`) writes corrected copies of all splits, `report.md` and `changes.csv`. It also lists the relations whose objects were marked string; those relations go into `literal_relations.txt` and stages 1–5 are re-run.

**Review unit.** A review row is an entity name, its current URI and its type in the triples, so "English" as a Language and as an EthnicGroup, or "Georgia" as a Country and as a Town, are decided separately. A row whose sentences still mean different things (several Albanys, all Cities) is decided per record. Earlier decisions carry over, except for split or ambiguous rows, which are confirmed again. Rows are sorted by link count, with a test-only filter.

**Results** (`build/datapoints_checked/report.md`; every change in `changes.csv`)

2,711 decisions: 2,551 per entity and type, 160 per record; 14 rows marked string. After the review, 99.4% of the gold entity links point to a DBpedia resource.

| Split | Entries | Entity links | With DBpedia URI | Null (none) | Changed |
| --- | --- | --- | --- | --- | --- |
| dev | 990 | 2,470 | 2,462 (99.7%) | 8 | 449 |
| train | 7,090 | 17,674 | 17,572 (99.4%) | 102 | 3,491 |
| test | 2,103 | 5,464 | 5,418 (99.2%) | 46 | 1,033 |
| total | 10,183 | 25,608 | 25,452 (99.4%) | 156 | 4,973 |

| Change | Links |
| --- | --- |
| Unchanged | 20,635 |
| DBpedia URI → another URI (corrected) | 4,027 |
| Null → DBpedia URI (recovered) | 901 |
| DBpedia URI → null (none) | 45 |

Almost all corrections change the entity, not only its spelling (`count_link_changes.py`, `link_changes.md`):

| Split | Corrected links | Encoding only | Another entity |
| --- | --- | --- | --- |
| dev | 362 | 8 | 354 |
| train | 2,772 | 43 | 2,729 |
| test | 893 | 7 | 886 |
| total | 4,027 | 58 (1.4%) | 3,969 (98.6%) |

The 58 encoding-only changes are all one entity, Adolfo Suárez Madrid–Barajas Airport (`%C3%A1` and `%E2%80%93` decoded). The 3,969 entity changes cover 445 distinct pairs. The most frequent: English → English_language (145), Native_Americans → Native_Americans_in_the_United_States (97), Abraham_A._Ribicoff → Abraham_Ribicoff (71), Al_Asad_Airbase → Al-Asad_Airbase (56) and Austin → Austin,_Texas (56); most are disambiguation pages resolved to one sense, or redirects followed to the canonical page.

Of about 1,012 links that were null before the review, 901 were recovered. 156 links (37 distinct names) remain null, as entities without a DBpedia page; the most frequent are A.C. Cesena (34), (66391) 1999 KW4 (23) and Ruth Ribicoff (9). These are the cases where the model should abstain. The review marked no further relations as string, so the ontology and the annotation agree.

## Changes compared with the original OSKGC release

All changes are additive or corrective, made by script and traceable: the alignment files map every original IRI to its new one, and `changes.csv` lists every changed gold link. Counts are from the final run over 57 category files and 10,183 entries.

| Change | Where | Count | Reported in |
| --- | --- | --- | --- |
| Local classes and relations replaced by dbo: IRIs | ontologies, hierarchy | 76 class and 1,582 relation entries; 12 hierarchy classes | `alignment_report.md`, `hierarchy_report.md` |
| Broken dbo: IRIs (Urdu labels) repaired | ontologies, hierarchy | 2 classes (Film, Fungus) in 8 files + hierarchy | `alignment_report.md` |
| Relations made text-valued | ontologies | 29 | `literal_relations.txt` |
| Entity objects of those relations written as literals | data | 1,064 | `report.md` |
| subClassOf edges changed to DBpedia's parent | ontologies, hierarchy | 4 classes, in 18 files + hierarchy | `corrections_report.md` |
| `dbo:Family` made a local class | ontologies, hierarchy | 6 files + hierarchy | `corrections_report.md` |
| Domains and ranges corrected | ontologies | 3 relations, in 30 files; 18 gold triples fixed, 0 violations left | `corrections_report.md`, `report.md` |
| Duplicate domains and ranges merged into `owl:unionOf` | ontologies | 177 relation entries | `alignment_report.md` |
| Domains and ranges of dbo: relations moved to constraint files | ontologies | per file, printed by the run | console output |
| Missing class added | ontologies | AthleticFunction in 1_Athlete, for 4 triples with a wrong namespace | `corrections_report.md`, `report.md` |
| Gold entity links corrected | data | 4,027 links: 3,969 to another entity, 58 encoding only | `build/datapoints_checked/report.md`, `changes.csv`, `link_changes.md` |
| Gold entity links recovered (null → DBpedia URI) | data | 901 links | `build/datapoints_checked/report.md`, `changes.csv` |
| Gold entity links set to none | data | 45 links | `build/datapoints_checked/report.md`, `changes.csv` |
| Gold entity links with a DBpedia URI after the review | data | 25,452 of 25,608 (99.4%); test 99.2% | `build/datapoints_checked/report.md` |

Every system (the fine-tuned model, AEVS and any API model) is evaluated on this corrected version, so the comparison stays fair.

## How to reproduce

Run the steps in order; only the entity-link check needs internet. The scripts need Python 3 and rdflib (`pip install rdflib`); `check_entity_links.py` uses only the standard library and needs `review_page.py` beside it.

1. Download the DBpedia ontology:

```bash
curl -L -o dbo.ttl https://raw.githubusercontent.com/dbpedia/ontology-tracker/master/databus/dbpedia/ontology/dbo-snapshots/dbo-snapshots.ttl
```

2. Align the ontologies and the hierarchy (stages 1–4):

```bash
python dataset_construction/1_ontology/align_ontology.py --ontologies data/go-kgc/sources/oskgc/ontology/rdf --hierarchy data/go-kgc/sources/oskgc/hierarchy.ttl \
    --dbpedia dbo.ttl --out_dir build/alignment --union_domain_range \
    --literal_relations dataset_construction/1_ontology/literal_relations.txt --class_corrections dataset_construction/1_ontology/class_corrections.txt
```

3. Build the datapoints (stage 5):

```bash
python dataset_construction/2_datapoints/build_datapoints.py --data data/go-kgc/sources/oskgc/data_rdf/dev data/go-kgc/sources/oskgc/data_rdf/train data/go-kgc/sources/oskgc/data_rdf/test \
    --classes build/alignment/classes --alignments build/alignment/alignments \
    --relations build/alignment/relations --out_dir build/datapoints
```

4. Check the entity links and review them (stage 6):

```bash
python dataset_construction/3_entity_links/check_entity_links.py check --datapoints build/datapoints/dev build/datapoints/train build/datapoints/test \
    --out build/links_review.csv --check_all
```

To carry earlier decisions into a new check, add `--previous data/go-kgc/annotation/entity_links/links_review_decisions.csv`.

5. Review pages. The check writes `links_review.html` (with `links_review.records.json` for per-record decisions); this rebuilds the page from the CSV without querying DBpedia again:

```bash
python dataset_construction/3_entity_links/check_entity_links.py html --review build/links_review.csv
```

Open `links_review.html` in a browser, decide each entity, and click Save decisions; it downloads `links_review_decisions.csv`.

6. Apply the decisions:

```bash
python dataset_construction/3_entity_links/check_entity_links.py apply --datapoints build/datapoints/dev build/datapoints/train build/datapoints/test \
    --review data/go-kgc/annotation/entity_links/links_review_decisions.csv --out_dir build/datapoints_checked
```

This writes `build/datapoints_checked/report.md` and `build/datapoints_checked/changes.csv`. If apply lists new text-valued relations, or `report.md` shows new violations, update the two correction files and re-run from step 2.

7. Count the links changed:

```bash
python dataset_construction/3_entity_links/count_link_changes.py build/datapoints_checked/changes.csv > build/datapoints_checked/link_changes.md
```

It splits the corrected links into encoding-only changes and changes to another entity, per split. Without the `>` redirect it only prints the table.

8. Compute the ontology and dataset statistics:
```bash
python dataset_construction/2_datapoints/dataset_stats.py --classes build/alignment/classes --relations build/alignment/relations \
    --datapoints build/datapoints_checked/dev build/datapoints_checked/train build/datapoints_checked/test --out build/STATS.md