# GO-KGC test split (documents)

The pipeline's input for the test split of the GO-KGC dataset, included here so the test
split can be run without downloading the whole release: per category, the documents
(`docs/`) and the category's ontology (`ontologies/`), the gold in `documents_source.jsonl`
and the list of categories in `categories.txt`. The files are the same as
`documents/test/` in the release.

The knowledge base (`kb/entities.json`), the other splits and everything else are in the
full release: Zenodo, [10.5281/zenodo.24691470](https://doi.org/10.5281/zenodo.24691470).

**Licence.** These files are part of the GO-KGC dataset, not of the code: they are under the
dataset's licence, CC BY-NC-SA 4.0, and the Wikipedia text in them under CC BY-SA 4.0. The
repository's Apache-2.0 licence does not apply to them. Please cite the dataset (see the
repository's README).
