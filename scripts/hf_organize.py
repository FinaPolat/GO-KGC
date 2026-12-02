#!/usr/bin/env python3
"""
Organize the GO-KGC models on the Hugging Face Hub: list them, rename the recommended model,
and build two collections (models for users; checkpoints to reproduce the experiments).

    python scripts/hf_organize.py --list            # what is on your account now (read only)
    python scripts/hf_organize.py                   # show what would change (read only)
    python scripts/hf_organize.py --apply           # do it

Needs a write token: `huggingface-cli login` (or HF_TOKEN). Edit the settings below first.
Missing repos are skipped with a note, so the plan can list models you have not made yet.
"""
import argparse
import sys

from huggingface_hub import HfApi
from huggingface_hub.utils import HfHubHTTPError

USER = "FinaPolat"

# Optional: rename the recommended model. None keeps the name. The Hub redirects old names
# (do not create a new repo under the old name later, or the redirect breaks).
RENAME = ("Qwen3-8B-GO-KGC-sft-joint-plus1-cont-epoch2", "Qwen3-8B-GO-KGC")

# Optional: make these private. Empty list changes nothing.
MAKE_PRIVATE = []

E = "Qwen3-8B-GO-KGC-sft-joint-plus1-cont-epoch{}"
COLLECTIONS = [
    {
        "title": "GO-KGC",                                                              # max 60 characters
        "description": ("Qwen3 models that build ontology-conformant, grounded knowledge graphs with "
                        "entity linking. Code: github.com/FinaPolat/GO-KGC"),          # max 150
        "private": False,
        "items": [
            ("Qwen3-8B-GO-KGC", "Recommended. Qwen3-8B, 4 epochs: best development-set scores of 1-7 "
                                "epochs. Extraction and entity linking in one model."),
            ("dataset:GO-KGC", "The GO-KGC dataset: 10,171 texts with grounded triples, DBpedia-aligned "
                               "ontologies, entity links, KB and prompts. Copy of Zenodo 10.5281/zenodo.24691470."),
            ("Qwen3-14B-GO-KGC-sft-joint-epoch1", "Qwen3-14B, 1 epoch."),
            ("Qwen3-32B-GO-KGC-sft-joint-epoch1", "Qwen3-32B, 1 epoch. Needs 2 x 40 GB GPUs in bf16."),
            ("Qwen3-8B-GO-KGC-joint-gguf", "GGUF (Q8_0, Q6_K, Q4_K_M) of Qwen3-8B-GO-KGC, for Ollama and "
                                           "llama.cpp; used by the GO-KGC apps. The earlier 1-epoch GGUFs are "
                                           "kept under the tag epoch1."),
            ("Qwen3-14B-GO-KGC-joint-gguf", "GGUF (Q8_0, Q6_K, Q4_K_M) of the 14B model."),
            ("Qwen3-32B-GO-KGC-joint-gguf", "GGUF (Q8_0, Q6_K, Q4_K_M) of the 32B model; Q4_K_M fits one "
                                            "40 GB GPU."),
        ],
    },
    {
        "title": "GO-KGC: experiments",
        "description": ("Checkpoints to reproduce the GO-KGC experiments: Qwen3-8B after 1-7 training "
                        "epochs, and models trained without three domains."),
        "private": False,
        "items": [
            ("Qwen3-8B-GO-KGC-sft-joint-epoch1", "Epochs: 1 in total."),
            ("Qwen3-8B-GO-KGC-sft-joint-plus1-epoch1", "Epochs: 2 in total (1 + 1 more)."),
            (E.format(1), "Epochs: 3 in total (2 + 1st epoch of a 5-epoch continued run)."),
            ("Qwen3-8B-GO-KGC", "Epochs: 4 in total (2 + 2nd epoch of the continued run). Best on the "
                                "development set; published as Qwen3-8B-GO-KGC."),
            (E.format(3), "Epochs: 5 in total (2 + 3rd epoch of the continued run)."),
            (E.format(4), "Epochs: 6 in total (2 + 4th epoch of the continued run)."),
            (E.format(5), "Epochs: 7 in total (2 + 5th epoch of the continued run)."),
            ("Qwen3-8B-GO-KGC-joint-plus1-gguf", "GGUF of the 2-epoch model."),
            ("Qwen3-8B-GO-KGC-sft-joint-heldout-webnlg2020-epoch1",
             "Held-out domains: Qwen3-8B, 1 epoch, trained without Film, MusicalWork and Scientist (the "
             "WebNLG 2020 unseen categories) to measure out-of-domain performance."),
            ("Qwen3-14B-GO-KGC-sft-joint-heldout-webnlg2020-epoch1", "Held-out domains: as above, Qwen3-14B."),
            ("Qwen3-32B-GO-KGC-sft-joint-heldout-webnlg2020-epoch1", "Held-out domains: as above, Qwen3-32B."),
        ],
    },
]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true", help="only list your GO-KGC models")
    ap.add_argument("--apply", action="store_true", help="make the changes (default: only show them)")
    a = ap.parse_args()
    api = HfApi()

    mine = {m.id.split("/", 1)[1]: m for m in api.list_models(author=USER, search="GO-KGC", full=True)}
    mine.update({"dataset:" + d.id.split("/", 1)[1]: d for d in api.list_datasets(author=USER, search="GO-KGC")})
    if a.list:
        print(f"{len(mine)} GO-KGC repos of {USER} (datasets marked dataset:):")
        for name, m in sorted(mine.items()):
            planned = {n for col in COLLECTIONS for n, _ in col["items"]} | set(MAKE_PRIVATE) | set(dict([RENAME]) if RENAME else {})
            listed = "in plan" if name in planned else "NOT in plan"
            print(f"  {'private' if getattr(m, 'private', False) else 'public ':7} {listed:11} {name}")
        return

    do = "" if a.apply else "[would] "
    rename = dict([RENAME]) if RENAME else {}

    # 1. rename
    for old, new in rename.items():
        if old not in mine:
            print(f"skip rename: {USER}/{old} not found")
            continue
        print(f"{do}rename {USER}/{old} -> {USER}/{new}")
        if a.apply:
            api.move_repo(f"{USER}/{old}", f"{USER}/{new}")

    # 2. visibility
    for name in MAKE_PRIVATE:
        if name not in mine:
            print(f"skip private: {USER}/{name} not found")
        elif mine[name].private:
            print(f"already private: {USER}/{name}")
        else:
            print(f"{do}make private {USER}/{name}")
            if a.apply:
                api.update_repo_settings(f"{USER}/{name}", private=True)

    # 3. collections
    renamed = set(rename.values())
    for col in COLLECTIONS:
        print(f"{do}collection '{col['title']}' ({'private' if col['private'] else 'public'})")
        slug = None
        if a.apply:
            slug = api.create_collection(title=col["title"], namespace=USER, description=col["description"],
                                         private=col["private"], exists_ok=True).slug
        for name, note in col["items"]:
            name = rename.get(name, name)
            if name not in mine and name not in renamed:
                print(f"  skip: {USER}/{name} not found (add it later by running again)")
                continue
            kind, repo = ("dataset", name[8:]) if name.startswith("dataset:") else ("model", name)
            print(f"  {do}add {kind} {USER}/{repo}")
            if a.apply:
                try:
                    api.add_collection_item(slug, item_id=f"{USER}/{repo}", item_type=kind, note=note,
                                            exists_ok=True)
                except HfHubHTTPError as e:
                    print(f"    failed: {e}", file=sys.stderr)
        if a.apply:
            print(f"  https://huggingface.co/collections/{slug}")
    if not a.apply:
        print("\nNothing changed. Run again with --apply to do it.")


if __name__ == "__main__":
    main()