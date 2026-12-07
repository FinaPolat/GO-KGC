# GO-KGC on Text2KGBench (Wikidata-TekGen)

[Text2KGBench](https://github.com/cenguix/Text2KGBench) tests ontology-driven knowledge graph
construction from text. Its Wikidata-TekGen part has 10 Wikidata ontologies (movie, music,
sport, book, military, computer, space, politics, nature, culture) and 4,062 test sentences
from Wikipedia, with gold triples. GO-KGC was trained on DBpedia ontologies, so this tests it
on new domains and a new ontology vocabulary. The scores come from Text2KGBench's own
evaluation script, unchanged: precision, recall and F1 of the triples, ontology conformance,
and subject, relation and object hallucination.

Only the Wikidata-TekGen part is used. Text2KGBench's other part, DBpedia-WebNLG, is built
from WebNLG, as GO-KGC's data is, and overlaps with it too much to test GO-KGC fairly (see
[Why not DBpedia-WebNLG](#why-not-dbpedia-webnlg)).

## Steps

From the repository root, with the Text2KGBench repository next to it:

```bash
git clone https://github.com/cenguix/Text2KGBench.git ../Text2KGBench
T=../Text2KGBench/data/wikidata_tekgen

# 1. the prompts: one per test sentence, with the sentence's ontology as GO-KGC's schema
python benchmarks/text2kgbench/tekgen_prompts.py --tekgen $T --out tekgen
#   -> tekgen/prompts/tekgen_test.jsonl (4,062 prompts), tekgen/schemas/, tekgen/report.md

# 2. the model's answers: the same server and client as the component evaluation
M=FinaPolat/Qwen3-8B-GO-KGC
S=$(sbatch --parsable -t 02:00:00 serving/vllm/serve_vllm.sh $M)
C=$(sbatch --parsable --dependency=after:$S evaluation/component/batch_client_inference.sh \
      tekgen/prompts predictions/tekgen_Qwen3-8B-GO-KGC server_registry/server_info_$S.json)
sbatch -p rome -n 1 -c 1 --mem=1G -t 00:05:00 --dependency=afterany:$C --wrap "scancel $S"
#   -> predictions/tekgen_Qwen3-8B-GO-KGC/tekgen_test_predictions.jsonl

# 3. the answers in Text2KGBench's format, and its evaluation config
python benchmarks/text2kgbench/tekgen_to_t2k.py \
    --predictions predictions/tekgen_Qwen3-8B-GO-KGC/tekgen_test_predictions.jsonl \
    --tekgen $T --schemas tekgen/schemas --out tekgen/Qwen3-8B-GO-KGC
#   -> tekgen/Qwen3-8B-GO-KGC/llm_responses/, eval_config.json, conversion.md

# 4. Text2KGBench's own evaluation
bash benchmarks/text2kgbench/run_tekgen_eval.sh tekgen/Qwen3-8B-GO-KGC ../Text2KGBench

# 5. the ceiling (the gold triples scored as a system), and the table next to
#    Text2KGBench's baselines (Vicuna-13B, Alpaca-LoRA-13B)
python benchmarks/text2kgbench/tekgen_to_t2k.py --oracle --tekgen $T --schemas tekgen/schemas --out tekgen/oracle
bash benchmarks/text2kgbench/run_tekgen_eval.sh tekgen/oracle ../Text2KGBench
python benchmarks/text2kgbench/tekgen_report.py --tekgen $T \
    --system "GO-KGC 8B"=tekgen/Qwen3-8B-GO-KGC --system "Gold (ceiling)"=tekgen/oracle \
    --out tekgen/results.md
```

The 4,062 prompts are short (at most about 1,500 tokens), so step 2 takes well under an hour
on one A100.

**A GGUF version** (served with llama.cpp, as the other GGUF runs): start
`serving/llamacpp/serve_gguf.sh` with the GGUF repo and quantization instead of
`serve_vllm.sh` in step 2; the client and steps 3–5 are the same, with another output name.

**The ceiling.** `tekgen_to_t2k.py --oracle` writes the gold triples as the system output.
Scored the same way, it shows the highest scores the evaluation can give: the 142 test
sentences without gold triples score 0 whatever a system does, and some gold triples use
relations that are not in their ontology (e.g. `occupation` in music, `distribution format`
in computer).

**The unseen sentences** that the Text2KGBench authors wrote themselves: `--split unseen` in
steps 1 and 3.

## Results

GO-KGC 8B ([FinaPolat/Qwen3-8B-GO-KGC](https://huggingface.co/FinaPolat/Qwen3-8B-GO-KGC)) with
its own prompt, zero-shot: it was trained on DBpedia ontologies and has seen no TekGen data.
Text2KGBench's baselines are its published runs (`baselines/` of its repository), which were
prompted with one example per sentence, the most similar TekGen training sentence and its
triple. Scores in %; P, R, F1 and OC (ontology conformance): higher is better; SH, RH, OH
(subject, relation, object hallucination): lower is better.

| System | F1 all | P | R | OC | SH | RH | OH | F1 verified |
|---|---|---|---|---|---|---|---|---|
| Vicuna-13B (Text2KGBench) | 35 | 38 | 35 | 84 | 17 | 13 | 17 | 39 |
| Alpaca-LoRA-13B (Text2KGBench) | 27 | 32 | 26 | 88 | 19 | 12 | 18 | 29 |
| GO-KGC 8B | 32 | 32 | 34 | 87 | 6 | 13 | 12 | 39 |
| Gold (ceiling) | 95 | 95 | 95 | 98 | 26 | 2 | 6 | 93 |

F1 per ontology, all test sentences:

| System | movie | music | sport | book | military | computer | space | politics | nature | culture |
|---|---|---|---|---|---|---|---|---|---|---|
| Vicuna-13B | 25 | 32 | 52 | 26 | 24 | 35 | 66 | 33 | 25 | 31 |
| Alpaca-LoRA-13B | 17 | 22 | 45 | 19 | 21 | 29 | 55 | 21 | 27 | 15 |
| GO-KGC 8B | 31 | 33 | 23 | 33 | 22 | 30 | 52 | 24 | 30 | 37 |
| Gold (ceiling) | 100 | 100 | 100 | 100 | 80 | 100 | 100 | 75 | 92 | 100 |

- **F1.** GO-KGC is 3 points below Vicuna-13B on all test sentences and equal on the manually
  verified ones; it is ahead on movie, book, nature and culture and behind on sport, space
  and politics. Much of the gold is not stated in its sentence ([The TekGen gold](#the-tekgen-gold)),
  which limits every system that extracts what the text states; sport's gold, for example,
  is dominated by relations the sentence implies ("a basketball player" → *sport:
  Basketball*, *occupation: basketball player*).
- **Hallucination.** GO-KGC's subjects and objects come from the sentence: 6% subject and 12%
  object hallucination, against 17% and 17% for Vicuna-13B. The gold itself scores 26%
  subject hallucination, because it often names the subject differently from the sentence.
- **Relations outside the ontology.** About 12% of GO-KGC's triples use a relation that is
  not in the TekGen ontology, almost all DBpedia relations from its training (`birthDate`,
  `nationality`, `elevation`, `discoverer`), used where the ontology has no relation for a
  fact the sentence states (the space ontology has no discovery relation, nature none for
  elevation). They do not change F1 (see below), but they lower OC.
- **The ceiling** is 95 F1, not 100: 142 test sentences have no gold triples and score 0
  whatever a system does, and some gold relations are not in their ontology.

## How the ontologies and answers are converted

- **Schema.** Concepts become types in PascalCase (`film production company` →
  `FilmProductionCompany`) under one root type `Thing`, since TekGen ontologies have no
  hierarchy. Relations become camelCase relations (`country of origin` → `countryOfOrigin`)
  with the types of their domain and range; a domain or range that is not one of the
  ontology's concepts becomes `Thing`. In TekGen an empty range does not mean a literal (e.g.
  `performer`, `record label`), so it becomes `xsd:date` for date relations (`inception`,
  `start time`, `publication date`, `spacecraft docking/undocking date`), `xsd:decimal` for
  `cost`, and `Thing|xsd:string` otherwise. `tekgen/report.md` lists every such choice.
- **Prompts.** GO-KGC's own system and extraction prompts, as in training; one sentence per
  prompt, no windows.
- **Answers.** Subject and object are the model's canonical values (`--anchors`: the words in
  the text); the relation is mapped back to TekGen's label, with underscores for spaces as
  `run_eval.py` expects; a relation the ontology does not have is kept as written, so it
  counts as a relation hallucination. Dates of date relations are rewritten in the format of
  TekGen's gold (`1923-05-08` → `08 May 1923`, a year alone → `01 January 1923`);
  `--keep_dates` turns this off. A sentence without a usable answer gets no triples and
  scores 0. `conversion.md` counts all of this.

## What the scores mean

`run_eval.py` scores each sentence and averages the sentences of each ontology, then the ten
ontologies ("global"). Before precision and recall, it keeps only the system triples whose
relation is one of the sentence's gold relations, so precision is measured on those
relations only. Subject and object hallucination: the share of triples whose subject or
object (stemmed) is not in the sentence or the ontology's concept labels. Relation
hallucination: the share of triples whose relation is not in the ontology (1 − ontology
conformance); a sentence without system triples counts as fully conformant with no
hallucination, so read OC and the hallucination rates together with the number of sentences
without triples (`conversion.md`). The gold was made by distant supervision and is incomplete (often one triple
per sentence), so correct extra triples are not rewarded; the manually verified sentences
(`selected_test_cases`) are reported separately.

## The TekGen gold

TekGen's sentences were paired with Wikidata triples automatically, so a gold triple is a fact
Wikidata has about the sentence's entities, which the sentence may or may not state. For
example, "Keyboard Cat's original form was a video originally made in 1984 by Charlie Schmidt
of his cat Fatso ..." has the gold triples *(Keyboard Cat, director, Charlie Schmidt)* and
*(Keyboard Cat, cast member, Fatso the Cat)*, and "Bleach: Hell Verse ... is a 2010 Japanese
animated film" has *(Bleach: Hell Verse, publication date, 01 January 2010)*.
`tekgen_gold_check.py` counts the gold triples whose subject or object does not occur in
their sentence (as a substring, lowercased, letters and digits only):

```bash
python benchmarks/text2kgbench/tekgen_gold_check.py --tekgen $T --out tekgen/gold_check.md
```

| Gold triples | Subject not found | Object not found | Either | Object not found, a date |
|---|---|---|---|---|
| all test sentences (7,232) | 27% | 13% | 38% | 11% |
| manually verified sentences (1,586) | 18% | 14% | 31% | 13% |

Some of these are stated in other words (a pronoun, a short name), but none can be matched
exactly by taking the words from the sentence. Most objects not found are dates: Wikidata
writes them as day, month and year (`01 January 2010` for the year 2010), which a sentence
rarely does. The report lists the counts per ontology and examples. Exact matching against
this gold rewards Wikidata's conventions as well as extraction, and caps the recall of a
system that extracts only what the text states.

Examples from the manually verified test sentences (`gold_check.md` lists more):

| Sentence | Gold triple | Why it cannot be extracted |
|---|---|---|
| "Directed by Noriyuki Abe, the film was released December 13, 2008 in Japan, later to be released in the US." | (Bleach: Fade to Black, director, Noriyuki Abe) | the subject is not named ("the film") |
| "The series was created by writer/illustrator Trudy Cooper and co-writer Danny Murphy." | (Platinum Grit, author, Danny Murphy) | the subject is not named ("the series") |
| "Following the death of Islam Karimov in 2016, the second president, Shavkat Mirziyoyev, started a new course, ..." | (Uzbekistan, head of state, Shavkat Mirziyoyev) | the subject is not named |
| "Spirited Away (...) is a 2001 Japanese animated fantasy film ..." | (Spirited Away, publication date, 20 July 2001) | Wikidata's date; the sentence gives the year only |
| "Soyuz TMA-18M was a 2015 Soyuz spaceflight to the International Space Station." | (Soyuz TMA-18M, spacecraft docking/undocking date, 04 September 2015) | Wikidata's date; the sentence gives the year only |
| "Veterinary Record was established in 1888." | (Veterinary Record, inception, 01 January 1888) | Wikidata writes a year alone as 1 January |
| "Libelloides coccajus, the "owly sulphur", is an owlfly species belonging to the family Ascalaphidae, subfamily Ascalaphinae." | (Libelloides coccajus, taxon synonym, Ascalaphus libelluloides) | the object is not in the sentence; the fact is not stated |
| "Guy Scott served briefly as interim president until new elections were held on 20 January 2015, in which Edgar Lungu was elected as the sixth President." | (Zambia, head of state, Guy Scott) | the subject is not named; the fact comes from Wikidata |

**Scores on the sentences the gold supports.** `tekgen_supported.py` scores the systems again,
with Text2KGBench's `run_eval.py` unchanged, on the test sentences whose every gold triple
passes two checks on the gold and the sentence only: the gold subject and object are found in
the sentence (as a substring, by a word of four or more letters, or as initials), and a gold
date's day and month are given in it. Gold triples judged by hand not to be stated in their
sentence can be dropped as well (`--exclude`). All systems are scored on the same sentences;
the result is a diagnostic next to the official scores, not a replacement.

```bash
python benchmarks/text2kgbench/tekgen_supported.py --t2k ../Text2KGBench --baselines \
    --system "Qwen3-8B (GO-KGC prompt)"=tekgen/Qwen3-8B \
    --system "GO-KGC 8B"=tekgen/Qwen3-8B-GO-KGC --system "Gold (ceiling)"=tekgen/oracle \
    --out tekgen/supported
```

`tekgen/Qwen3-8B` holds the answers of the base model, Qwen3-8B without fine-tuning, given
GO-KGC's prompt zero-shot (steps 2 and 3 with `Qwen/Qwen3-8B` as the model); it shows the
effect of the fine-tuning with the prompt held fixed, not the base model's best score on
TekGen. Scores on the kept test sentences, in %:

| System | F1 | P | R | OC | SH | RH | OH |
|---|---|---|---|---|---|---|---|
| Vicuna-13B (Text2KGBench) | 42 | 45 | 42 | 82 | 9 | 15 | 14 |
| Alpaca-LoRA-13B (Text2KGBench) | 34 | 39 | 32 | 83 | 11 | 17 | 17 |
| Qwen3-8B (GO-KGC prompt) | 33 | 33 | 37 | 83 | 2 | 17 | 6 |
| GO-KGC 8B | 44 | 44 | 48 | 90 | 3 | 10 | 10 |
| Gold (ceiling) | 100 | 100 | 100 | 97 | 12 | 3 | 3 |

On these sentences GO-KGC 8B is 2 F1 points above Vicuna-13B (no significance test), against
3 points below on all test sentences: it gains 12 points from the filter, Vicuna-13B and
Alpaca-LoRA-13B 7 each, as a system that extracts only what the sentence states loses most to
gold the sentence does not support. With the same prompt, the fine-tuning adds 11 F1 points
over the base model. The gold still has 12% subject hallucination here, since the check keeps
subjects found by a word or by initials, which the hallucination measure (the stemmed subject
in the sentence) does not.

The checks keep 2,665 of the 4,062 test sentences (4,162 of 7,232 gold triples): 658 are
dropped for a gold entity not found in the sentence, 597 for a date whose day and month the
sentence does not give, and 142 have no gold triples. On the kept sentences the gold scores 100
F1. The entity check also drops Wikidata labels the sentence words differently ("athletics
competitor" for "track and field athlete"), and it cannot catch gold triples whose entities
occur in the sentence but which the sentence does not support (*member of sports team* for
"Domingo coached RCD Espanyol"); `--exclude` is for those.

## Why not DBpedia-WebNLG

Text2KGBench's DBpedia-WebNLG part has 19 ontologies, one per WebNLG category (Airport,
Building, Food, ...), and 2,014 test sentences from WebNLG. GO-KGC's data comes from WebNLG
too (through OSKGC), with ontologies for the same DBpedia categories, so this part tests GO-KGC
on sentences and facts it was largely trained on. `webnlg_overlap.py` measures it:

```bash
python benchmarks/text2kgbench/webnlg_overlap.py --webnlg ../Text2KGBench/data/dbpedia_webnlg
```

| Text2KGBench DBpedia-WebNLG test sentences (2,014) | Count |
|---|---|
| the sentence is in GO-KGC's train split | 672 (33%) |
| the sentence is in any GO-KGC split (train, dev or test) | 972 (48%) |
| at least one gold triple is a triple of GO-KGC train | 1,453 (72%) |
| all gold triples are triples of GO-KGC train | 666 (33%) |
| no overlap at all (neither the sentence nor any triple) | 319 (16%) |

Text2KGBench writes entities as DBpedia IDs (`Arion_(comicsCharacter)`) and GO-KGC as text
(`Arion`), so the triple counts are lower bounds. WebNLG also states the same facts several
times in different words, so a sentence that is new on the surface often states facts GO-KGC
was trained on. Scores on this part would overstate how GO-KGC does on new text; even the 319
sentences without overlap are in GO-KGC's training domains and relations.