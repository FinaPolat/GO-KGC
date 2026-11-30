"""
fix_relation_name.py -- rename a relation in GO-KGC data files, so the data uses the
ontology's name.

The aligned ontologies use dbo:youthClub (the DBpedia property), but the datapoints use
`youthclub`: in the gold triplets, in each record's schema ("relations"), and in the
prompts and targets built from them. The pipeline shows the model the ontology's name,
the model answers `youthClub`, and the gold says `youthclub`, so a correct triple is
scored as wrong. This script renames the relation in the data instead.

Every string in every row is searched for the old name as a whole word, case-sensitive:
`youthclub` becomes `youthClub`, while `youth club` in a text and `youthClub` are left
alone. That covers the triplets, the schema, the verbalized schema inside prompts
("messages") and the JSON answers inside "target" or the assistant message alike.

  # see what would change
  python dataset_construction/5_extraction_prompts/fix_relation_name.py --dry_run build/full build/linked

  # change the files (each original is kept as <file>.orig)
  python dataset_construction/5_extraction_prompts/fix_relation_name.py build/full build/linked

Arguments are .jsonl / .json files or folders (searched recursively for them). A file
that already has a <file>.orig next to it is skipped, so running twice does not overwrite
the first backup. --old / --new default to youthclub / youthClub.
"""

import argparse
import json
import os
import re
import sys
from collections import Counter


def find_files(paths):
    out = []
    for p in paths:
        if os.path.isdir(p):
            for root, _, files in os.walk(p):
                out += [os.path.join(root, f) for f in sorted(files) if f.endswith((".jsonl", ".json"))]
        elif os.path.exists(p):
            out.append(p)
        else:
            sys.exit(f"not found: {p}")
    return sorted(out)


def rename(value, pattern, new, counts, field):
    """Rename in every string of a JSON value; counts replacements per top-level field."""
    if isinstance(value, str):
        result, n = pattern.subn(new, value)
        if n:
            counts[field] += n
        return result
    if isinstance(value, list):
        return [rename(v, pattern, new, counts, field) for v in value]
    if isinstance(value, dict):
        return {rename(k, pattern, new, counts, field) if isinstance(k, str) else k:
                rename(v, pattern, new, counts, field) for k, v in value.items()}
    return value


def fix_file(path, pattern, new, dry_run):
    counts, rows_changed = Counter(), 0
    if path.endswith(".jsonl"):
        out_lines = []
        with open(path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    out_lines.append(line)
                    continue
                row = json.loads(line)
                before = sum(counts.values())
                if isinstance(row, dict):
                    row = {k: rename(v, pattern, new, counts, k) for k, v in row.items()}
                else:
                    row = rename(row, pattern, new, counts, "(row)")
                if sum(counts.values()) > before:
                    rows_changed += 1
                    out_lines.append(json.dumps(row, ensure_ascii=False) + "\n")
                else:
                    out_lines.append(line if line.endswith("\n") else line + "\n")
        text = "".join(out_lines)
    else:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        data = rename(data, pattern, new, counts, "(file)")
        rows_changed = int(bool(counts))
        text = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    if counts and not dry_run:
        os.replace(path, path + ".orig")
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
    return rows_changed, counts


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", help="data files (.jsonl/.json) or folders with them")
    ap.add_argument("--old", default="youthclub", help="name in the data (default: youthclub)")
    ap.add_argument("--new", default="youthClub", help="the ontology's name (default: youthClub)")
    ap.add_argument("--dry_run", action="store_true", help="only report what would change")
    a = ap.parse_args()
    pattern = re.compile(rf"(?<![\w]){re.escape(a.old)}(?![\w])")

    total, changed_files = Counter(), 0
    for path in find_files(a.paths):
        if path.endswith(".orig"):
            continue
        if os.path.exists(path + ".orig") and not a.dry_run:
            print(f"skip   {path}  (already has {os.path.basename(path)}.orig: fixed before)")
            continue
        rows, counts = fix_file(path, pattern, a.new, a.dry_run)
        if counts:
            changed_files += 1
            total.update(counts)
            fields = ", ".join(f"{k} {v}" for k, v in counts.most_common())
            print(f"{'would fix' if a.dry_run else 'fixed'}  {path}: {rows} rows, {sum(counts.values())} "
                  f"replacements ({fields})")
    verb = "would change" if a.dry_run else "changed"
    print(f"\n{a.old} -> {a.new}: {verb} {changed_files} files, {sum(total.values())} replacements"
          + (f" ({', '.join(f'{k} {v}' for k, v in total.most_common())})" if total else ""))
    if changed_files and not a.dry_run:
        print("Originals kept as <file>.orig. Fix the name where the data is built too "
              "(grep -rn youthclub dataset_construction/), so the next build keeps it.")


if __name__ == "__main__":
    main()
