# In-domain and out-of-domain experiments

Train without some domains, then score the test set twice: on the domains the model was
trained on (in-domain) and on the held-out ones (out-of-domain). Comparing the held-out
domains' scores with those of the released model, which saw every domain, gives the cost of
not having seen a domain.

OSKGC's 57 categories are the 19 WebNLG domains in three sizes (`1_Airport`, `2_Airport`,
`3_Airport`). A domain is always held out with all three sizes.

## The split

The default is the split of the WebNLG+ 2020 challenge, whose test set had three unseen
categories: **Film, MusicalWork and Scientist** (Castro Ferreira et al., 2020). Any other
set of domains can be given as well.

| Setting | Held out |
|---|---|
| `webnlg2020` | Film, MusicalWork, Scientist (WebNLG+ 2020 unseen categories) |
| `webnlg2017` | Artist, Athlete, CelestialBody, MeanOfTransportation, Politician (WebNLG 2017 unseen categories) |
| a list, e.g. `Film:CelestialBody` | those domains (separated by `:`; `,` and spaces work outside `--export`) |

What `webnlg2020` leaves for training (from `training/domain_split.py`):

| File | Kept of the release |
|---|---|
| `extraction/train.jsonl` | 6,712 of 7,080 |
| `extraction/dev.jsonl` | 940 of 990 |
| `linking/train_sampled.jsonl` | 3,000 (re-sampled from the 17,042 kept mentions) |
| `linking/dev_sampled.jsonl` | 500 (re-sampled from the 2,374 kept mentions) |

The linking sample is drawn again from the kept mentions with `sample_linking_train.py` and
the release's settings (3,000 rows, at most 3 per entity, seed 13; the same command
reproduces the release's sample from all mentions), so the training mix of extraction and
linking stays as in the released model.

How much of the held-out test data the kept training data covers (`split.json`):

| Held out | Test texts | Relations seen in training | Types seen | Entities seen |
|---|---|---|---|---|
| Film | 36 | 40% | 64% | 6% |
| MusicalWork | 41 | 77% | 83% | 11% |
| Scientist | 36 | 91% | 85% | 19% |
| all | 113 (of 2,101) | 70% of 208 test triples | | |

To look at a split before training (no GPU, a few seconds):

```bash
python training/domain_split.py --hold_out webnlg2020 --out build/domain_split/preview
cat build/domain_split/preview/split.json
```

## Training

Give the domains to the training job; everything else is as for the released model:

```bash
sbatch --export=ALL,HOLD_OUT=webnlg2020,RUN_NAME=Qwen3-8B-GO-KGC-sft-joint-heldout-webnlg2020 \
    training/run_sft.sh
```

- `HOLD_OUT=webnlg2020`, `HOLD_OUT=Film:MusicalWork:Scientist`, or `TRAIN_DOMAINS=...` to
  train only on the listed domains. Domains are separated by `:` because `--export`
  separates its settings with commas. The same works for `run_sft_joint_fsdp.sh` (14B, 32B).
- The job writes the split to `build/domain_split/<RUN_NAME>/` (the filtered files,
  `split.json`, and the test categories of each side) and trains on it. Its log says
  `Domains held out: Film MusicalWork Scientist`, under the linking file names, which
  point into that folder.
- A misspelled domain stops the job before it starts, with the list of domain names.
- Give a `RUN_NAME` of its own: it names the checkpoints and the Hugging Face repo
  (`FinaPolat/Qwen3-8B-GO-KGC-sft-joint-heldout-webnlg2020-epoch1`).
- The validation loss is on the kept domains' dev data. The extraction sanity check renders
  the first rows of `build/full/dev_full.jsonl` (Airport), which is in-domain.

## Evaluation

Score each model on the whole test set, then split the scores with `evaluate.py`:

- `--exclude_domains webnlg2020` (or a list): the in-domain side;
- `--domains webnlg2020` (or a list): the out-of-domain side.

Both work for extraction predictions (`--predictions`), linking predictions
(`--linking_predictions`) and pipeline runs (`--run_dir`). The report's header names the
domains scored, and `scores.json` has them under `settings`. `by_domain` in `scores.json`
also has every domain's own scores.

**Components** (extraction and linking on the gold prompts; `docs/component_inference.md`):

```bash
M=Qwen3-8B-GO-KGC-sft-joint-heldout-webnlg2020-epoch1
sbatch serving/vllm/serve_vllm.sh FinaPolat/$M                  # -> server_info_<JOB>.json
mkdir -p eval_inputs
ln -sf ../data/go-kgc/prompts/extraction/test.jsonl eval_inputs/test_extraction.jsonl
ln -sf ../data/go-kgc/prompts/linking/test.jsonl    eval_inputs/test_linking.jsonl
sbatch --dependency=after:<JOB> evaluation/component/batch_client_inference.sh eval_inputs predictions/$M server_registry/server_info_<JOB>.json

for side in "--exclude_domains webnlg2020 in" "--domains webnlg2020 out"; do
  set -- $side
  python evaluation/evaluate.py \
      --predictions predictions/$M/test_extraction_predictions.jsonl --source data/go-kgc/data/test.jsonl \
      --linking_predictions predictions/$M/test_linking_predictions.jsonl \
      --linking_gold data/go-kgc/prompts/linking/test.jsonl \
      --hierarchy_xml data/go-kgc/ontology/hierarchy.xml $1 $2 --output_dir results/$M/test_$3
done
```

Run the same with the released model's predictions
(`M=Qwen3-8B-GO-KGC-sft-joint-epoch1`) for the comparison:

| | In-domain (16 domains) | Out-of-domain (Film, MusicalWork, Scientist) |
|---|---|---|
| Released model (all domains) | A | B |
| Held-out model | C | D |

B − D is the cost of not having seen the domains. A − C shows how much of it comes from
having 5% less training data rather than from the unseen domains.

**Pipeline** (end to end on the test documents): run the whole test split as usual
(`scripts/slurm/run_gokgc.sh --split data/go-kgc/documents/test ...` or
`scripts/run_split.py`), then score each side from the same run:

```bash
for side in "--exclude_domains webnlg2020 in" "--domains webnlg2020 out"; do
  set -- $side
  python evaluation/evaluate.py --run_dir kg_out/test_heldout \
      --source data/go-kgc/documents/test/documents_source.jsonl \
      --hierarchy_xml data/go-kgc/ontology/hierarchy.xml $1 $2 --output_dir results/test_heldout_pipeline_$3
done
```

To run only the held-out categories, give the job
`CATEGORIES="$(tr '\n' ' ' < build/domain_split/<RUN_NAME>/test_categories_out.txt)"`.

## What to report

- **The held-out domains share much with the others.** The domains are DBpedia categories,
  so their relations and types overlap: 70% of the held-out test triples use a relation the
  kept domains also have (Film 40%, MusicalWork 77%, Scientist 91%). The experiment tests
  new texts, entities and category ontologies more than unseen relations; the per-domain
  scores show the effect of the overlap.
- **The knowledge base is shared.** The closed KB holds the candidates of every split,
  including the held-out domains, so held-out linking is not harder for lack of KB entries,
  as when a user supplies their own KB. Few held-out entities occur in training (6–19%), so
  linking is on mostly new entities.
- **The held-out test set is small** (113 texts, 208 triples): report per-domain numbers with
  that in mind.

Reference for the split:

```bibtex
@inproceedings{castro-ferreira-etal-2020-2020,
    title = "The 2020 Bilingual, Bi-Directional {W}eb{NLG}+ Shared Task: Overview and Evaluation Results ({W}eb{NLG}+ 2020)",
    author = "Castro Ferreira, Thiago and Gardent, Claire and Ilinykh, Nikolai and van der Lee, Chris and
              Mille, Simon and Moussallem, Diego and Shimorina, Anastasia",
    booktitle = "Proceedings of the 3rd International Workshop on Natural Language Generation from the Semantic Web ({W}eb{NLG}+)",
    month = dec, year = "2020", address = "Dublin, Ireland (Virtual)",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2020.webnlg-1.7/", pages = "55--76",
}
```