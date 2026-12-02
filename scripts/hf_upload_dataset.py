#!/usr/bin/env python3
"""
Put the GO-KGC dataset release on the Hugging Face Hub, as a copy of the Zenodo release.

    python scripts/hf_upload_dataset.py                        # check the files, write the card, show the plan
    python scripts/hf_upload_dataset.py --apply                # upload
    python scripts/hf_upload_dataset.py --card_only --out README_hf.md   # only write the card

1. Checks every file of the release folder against its SHA256SUMS (stops on any difference).
2. Writes the Hub dataset card: the release README with a metadata header (licence, tags, and the
   dataset-viewer parts below, with column types read from the full files, so the viewer does not
   have to guess them), a note that this is the Zenodo copy, and a "loading with datasets" section.
3. Uploads exactly the files in SHA256SUMS plus SHA256SUMS itself, with the new card as README.md.

Needs `datasets` (for the column types) and a write token (`huggingface-cli login`).
"""
import argparse
import hashlib
import json
import re
import sys
import tempfile
from pathlib import Path

REPO = "FinaPolat/GO-KGC"
DOI = "10.5281/zenodo.24691470"

# viewer parts: (name, files per split); a part's splits must share their columns
PARTS = [
    ("texts", {s: f"data/{s}.jsonl" for s in ("train", "dev", "test")}),
    ("documents", {s: f"documents/{s}/documents_source.jsonl" for s in ("train", "dev", "test")}),
    ("extraction_prompts", {s: f"prompts/extraction/{s}.jsonl" for s in ("train", "dev", "test")}),
    ("linking_prompts", {s: f"prompts/linking/{s}.jsonl" for s in ("train", "dev", "test")}),
    ("linking_prompts_sampled", {s: f"prompts/linking/{s}_sampled.jsonl" for s in ("train", "dev")}),
    ("candidates", {s: f"candidates/candidates_{s}.jsonl" for s in ("train", "dev", "test")}),
]

MIRROR_NOTE = f"""This is the Hugging Face copy of the [Zenodo release](https://doi.org/{DOI})
(v1.0), with the same files. Cite the Zenodo DOI. Only `README.md` differs: this one adds the
Hub metadata, so its checksum is not the one in `SHA256SUMS`.

"""

LOADING = f"""## Using the data

With 🤗 `datasets`; the parts below can also be browsed in the dataset viewer:

```python
from datasets import load_dataset
texts = load_dataset("{REPO}", "texts")                 # train / dev / test
docs = load_dataset("{REPO}", "documents", split="test")  # multi-sentence documents
```

| Config | Splits | Contents |
|---|---|---|
| `texts` (default) | train, dev, test | one text per record (`data/`) |
| `documents` | train, dev, test | the multi-sentence evaluation documents (`documents/<split>/documents_source.jsonl`) |
| `extraction_prompts` | train, dev, test | extraction prompts and targets |
| `linking_prompts` | train, dev, test | linking prompts and targets |
| `linking_prompts_sampled` | train, dev | the linking training sample (3,000 / 500) |
| `candidates` | train, dev, test | the 50 Wikipedia candidates per mention |

The knowledge base, the ontologies, the annotation record and the reports are files, not
viewer tables. To get everything, as the GO-KGC code expects it:

```bash
huggingface-cli download {REPO} --repo-type dataset --local-dir data/go-kgc
```

With the files directly:
"""


def listed_files(release):
    out = []
    for line in (release / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        if line.strip():
            digest, name = line.split(None, 1)
            out.append((digest, name.strip()))
    return out


def check(release):
    bad = []
    files = listed_files(release)
    for digest, name in files:
        p = release / name
        if not p.is_file():
            bad.append(f"missing: {name}")
            continue
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        if h.hexdigest() != digest:
            bad.append(f"changed: {name}")
    extra = sorted({str(p.relative_to(release)).replace("\\", "/") for p in release.rglob("*") if p.is_file()}
                   - {n for _, n in files} - {"SHA256SUMS", "SHA256SUMS.bak"})
    return files, bad, extra


PLACEHOLDERS = ["<ZENODO DOI>", "<GITHUB URL>", "<RETRIEVAL DATE>", "ESWC", "inproceedings"]
PRIVATE_PATH = re.compile(r"(/gpfs/|/home\d*/|/scratch|/Users/|[A-Z]:\\\\Users)")


def check_metadata(release):
    """Problems that should not be published: placeholders, the paper citation, a broken
    CITATION.cff, folder paths of a personal machine."""
    problems = []
    for name in ("README.md", "CITATION.cff", "croissant.json"):
        text = (release / name).read_text(encoding="utf-8") if (release / name).is_file() else ""
        for ph in PLACEHOLDERS:
            if ph in text:
                problems.append(f"{name}: contains '{ph}'")
    cff = (release / "CITATION.cff").read_text(encoding="utf-8") if (release / "CITATION.cff").is_file() else ""
    if "@" in cff and "{" in cff:
        problems.append("CITATION.cff: contains a BibTeX block (not valid CFF)")
    m = re.search(r'^doi:\s*"?([^"\n]+)"?', cff, re.M)
    if not m or not m.group(1).startswith("10."):
        problems.append(f"CITATION.cff: doi is '{m.group(1) if m else ''}', not a DOI like 10.5281/zenodo.24691470")
    for p in release.rglob("*"):
        if p.is_file() and p.suffix in (".md", ".json", ".txt", ".cff") and p.stat().st_size < 5_000_000:
            hit = PRIVATE_PATH.search(p.read_text(encoding="utf-8", errors="ignore"))
            if hit:
                problems.append(f"{p.relative_to(release)}: contains a machine path ('{hit.group(0)}...')")
    return problems


def rehash(release):
    """Rewrite SHA256SUMS from the files at hand (as assemble_release.py writes it)."""
    sums = []
    for p in sorted(release.rglob("*")):
        rel = p.relative_to(release).as_posix()
        if p.is_file() and rel not in ("SHA256SUMS", "SHA256SUMS.bak") and not rel.startswith(".cache/"):
            h = hashlib.sha256()
            with open(p, "rb") as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    h.update(chunk)
            sums.append(f"{h.hexdigest()}  {rel}")
    (release / "SHA256SUMS").write_text("\n".join(sums) + "\n", encoding="utf-8")
    return len(sums)


def header(release):
    import yaml
    from datasets import Dataset
    configs, infos = [], []
    for name, files in PARTS:
        rows, counts = [], []
        for split, path in files.items():
            with open(release / path, encoding="utf-8") as f:
                part = [json.loads(line) for line in f if line.strip()]
            rows += part
            counts.append({"name": split, "num_examples": len(part)})
        feats = Dataset.from_list(rows).features      # one schema over all rows of all splits
        configs.append({"config_name": name, "data_files": [{"split": s, "path": p} for s, p in files.items()],
                        **({"default": True} if name == "texts" else {})})
        infos.append({"config_name": name, "features": feats._to_yaml_list(), "splits": counts})
        print(f"  {name}: {len(rows)} records", file=sys.stderr)
    meta = {
        "license": "cc-by-nc-sa-4.0", "language": ["en"], "pretty_name": "GO-KGC",
        "size_categories": ["10K<n<100K"], "task_categories": ["text-generation"],
        "tags": ["knowledge-graph", "knowledge-graph-construction", "information-extraction",
                 "relation-extraction", "entity-linking", "ontology", "dbpedia", "wikidata", "webnlg"],
        "configs": configs, "dataset_info": infos,
    }
    return "---\n" + yaml.safe_dump(meta, sort_keys=False, allow_unicode=True, width=1000) + "---\n\n"


def body(release):
    text = (release / "README.md").read_text(encoding="utf-8")
    for anchor, new in (("## Contents\n", MIRROR_NOTE + "## Contents\n"),
                        ("## Using the data\n", LOADING)):
        if text.count(anchor) != 1:
            sys.exit(f"README.md: expected one '{anchor.strip()}' section")
        text = text.replace(anchor, new)
    return text


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--release", default="data/go-kgc", help="the unpacked Zenodo release (default data/go-kgc)")
    ap.add_argument("--repo", default=REPO)
    ap.add_argument("--private", action="store_true", help="create the dataset repo as private")
    ap.add_argument("--card_only", action="store_true", help="only write the card (to --out)")
    ap.add_argument("--out", default=None, help="where to write the card (default: a temporary file)")
    ap.add_argument("--apply", action="store_true", help="upload (default: only check and show the plan)")
    ap.add_argument("--rehash", action="store_true",
                    help="rewrite SHA256SUMS to match the files at hand (to publish your version as it is); "
                         "the old list is kept as SHA256SUMS.bak")
    ap.add_argument("--allow_paths", action="store_true",
                    help="upload even if a file contains a machine path (e.g. /gpfs/...)")
    a = ap.parse_args()
    release = Path(a.release)
    if not (release / "SHA256SUMS").is_file():
        sys.exit(f"{release}/SHA256SUMS not found: give the unpacked release with --release")

    problems = check_metadata(release)
    fatal = [p for p in problems if a.allow_paths is False or "machine path" not in p]
    for p in problems:
        print(("STOP: " if p in fatal else "note: ") + p)
    if fatal:
        sys.exit("Fix these first (the corrected release has none of them); --allow_paths lets machine paths through.")

    if a.rehash:
        bak = release / "SHA256SUMS.bak"
        if not bak.exists():
            bak.write_bytes((release / "SHA256SUMS").read_bytes())
        print(f"Rewrote SHA256SUMS from the files at hand: {rehash(release)} files (old list: {bak.name}, not uploaded)")

    print(f"Checking {release} against SHA256SUMS ...")
    files, bad, extra = check(release)
    if bad:
        sys.exit("The release differs from its SHA256SUMS:\n  " + "\n  ".join(bad[:20])
                 + "\nUse the release as published, or --rehash to publish the files at hand as they are.")
    print(f"  {len(files)} files OK" + (f"; {len(extra)} other files will NOT be uploaded: "
                                         f"{', '.join(extra[:5])}{' ...' if len(extra) > 5 else ''}" if extra else ""))

    print("Writing the dataset card (reading every record for the column types) ...")
    card = header(release) + body(release)
    out = Path(a.out) if a.out else Path(tempfile.mkdtemp()) / "README.md"
    out.write_text(card, encoding="utf-8")
    print(f"  -> {out}")
    if a.card_only:
        return

    upload = [n for _, n in files if n != "README.md"] + ["SHA256SUMS"]
    size = sum((release / n).stat().st_size for n in upload) / 1e6
    print(f"{'' if a.apply else '[would] '}upload {len(upload)} files ({size:.0f} MB) + README.md "
          f"to https://huggingface.co/datasets/{a.repo}" + (" (private)" if a.private else ""))
    if not a.apply:
        print("\nNothing uploaded. Look at the card, then run again with --apply.")
        return

    from huggingface_hub import HfApi
    api = HfApi()
    api.create_repo(a.repo, repo_type="dataset", private=a.private, exist_ok=True)
    api.upload_folder(repo_id=a.repo, repo_type="dataset", folder_path=str(release), allow_patterns=upload,
                      commit_message="GO-KGC v1.0 (copy of the Zenodo release)")
    api.upload_file(path_or_fileobj=str(out), path_in_repo="README.md", repo_id=a.repo, repo_type="dataset",
                    commit_message="Dataset card")
    print(f"https://huggingface.co/datasets/{a.repo}")


if __name__ == "__main__":
    main()