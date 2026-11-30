# Using your own knowledge base

With `--kb dictionary --dictionary <file>`, GO-KGC links entity mentions to a local
knowledge base (KB) instead of Wikipedia. It needs no network. Candidates are retrieved
with BM25, and the fine-tuned model picks one of the top 10, or answers
"None of the candidates".

## Format

One JSON object keyed by entity ID, or JSONL with one entity per line and an `"id"` key:

```json
{
  "303": {
    "title": "Alabama",
    "short_description": "U.S. state",
    "long_description": "Alabama is a state in the Southeastern and Deep Southern regions of the United States. ...",
    "sameAs": ["https://en.wikipedia.org/?curid=303", "http://www.wikidata.org/entity/Q173"],
    "is_disambiguation": false
  },
  "acme:widget-42": {
    "title": "Widget 42",
    "short_description": "Product of the ACME company",
    "long_description": "Widget 42 is ...",
    "sameAs": ["http://www.wikidata.org/entity/Q42"],
    "aliases": ["W-42"]
  }
}
```

| Key | Required | Used for |
|---|---|---|
| ID (object key, or `"id"` in JSONL) | yes | the entity's identifier. If it is an IRI (`https://...`, `urn:...`, or any `scheme:...`), it becomes the entity's IRI in the graph. A plain number is read as a Wikipedia page ID (the graph gets its DBpedia and Wikipedia IRIs from the title). Anything else becomes `<base>kb/<id>`. |
| `title` | yes | retrieval (BM25 title field, with the aliases) and the candidate line in the prompt |
| `short_description` | recommended | retrieval and the prompt: the model sees "title \| short description. first sentence(s) of the long description" |
| `long_description` | recommended | retrieval (its first 300 characters) and the prompt, up to 300 characters in all |
| `sameAs` | no | IRIs of the same entity in other KBs. Written as `owl:sameAs` in the graph. A Wikidata IRI also gives the entity's QID. |
| `is_disambiguation` | no | `true` removes the entry from the candidates (as for Wikipedia disambiguation pages) |
| `aliases` | no | other names. They are indexed with the title, and an exact alias match ranks first. |

The model was trained on Wikipedia candidates, so it works best when the descriptions
look like Wikipedia's: a short type description plus a sentence or two of definition.

## The GO-KGC KB

The released KB (`kb/entities.json` in the dataset) has this format. It holds the 96,715
Wikipedia pages that were candidates for any entity mention of the dataset: the top 50 of
a Wikipedia search per mention, over train, dev and test. 3,451 of them are disambiguation
pages. It contains the gold page of 99.5% of the linkable test mentions, so it is a
*closed* KB setting: retrieval is easier than over all of Wikipedia. For the open setting,
use `--kb wikipedia`.

`dataset_construction/7_release/convert_kb.py` writes this format from the earlier
`cand_descriptions_wp.json`. Its `--check` verifies that the linking prompts stay
byte-identical. The loader still reads the earlier keys (`wikipedia_title`,
`wikipedia_summary`, `wikidata_id`, `disambiguation`).
