"""
Split the "corrected" gold links in changes.csv (written by check_entity_links.py apply) into
links whose URI only changed its encoding and links that now point to another entity.

    python count_link_changes.py datapoints_checked/changes.csv

  encoding only      the same IRI once %-escapes are decoded
                     (San_Sebasti%C3%A1n_de_los_Reyes -> San_Sebastián_de_los_Reyes)
  another entity     a different resource (a redirect target, a disambiguated sense, ...)

Prints a Markdown table per split, plus the most frequent examples of each kind.
Standard library only.
"""

import csv
import sys
from collections import Counter, defaultdict
from urllib.parse import unquote


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    per_split = defaultdict(Counter)
    examples = defaultdict(Counter)
    with open(sys.argv[1], encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            old, new = r["old_uri"].strip(), r["new"].strip()
            if not old or not new.startswith("http"):
                continue                       # recovered (null -> URI), none or string: not a correction
            kind = "encoding only" if unquote(old) == unquote(new) else "another entity"
            per_split[r["split"]][kind] += 1
            examples[kind][(unquote(old), unquote(new))] += 1

    order = sorted(per_split, key=lambda s: ["dev", "train", "test"].index(s) if s in ("dev", "train", "test") else 9)
    tot = Counter()
    print("| split | corrected links | encoding only | another entity |\n|---|---|---|---|")
    for s in order:
        c = per_split[s]
        tot.update(c)
        n = c["encoding only"] + c["another entity"]
        print(f"| {s} | {n} | {c['encoding only']} | {c['another entity']} |")
    n = tot["encoding only"] + tot["another entity"]
    print(f"| total | {n} | {tot['encoding only']} ({100 * tot['encoding only'] / max(n, 1):.1f}%) | "
          f"{tot['another entity']} ({100 * tot['another entity'] / max(n, 1):.1f}%) |")
    for kind in ("encoding only", "another entity"):
        print(f"\n{kind}, most frequent ({len(examples[kind])} distinct):")
        for (o, w), k in examples[kind].most_common(10):
            print(f"  {k:5d}  {o.replace('http://dbpedia.org/resource/', 'dbr:')}  ->  "
                  f"{w.replace('http://dbpedia.org/resource/', 'dbr:')}")


if __name__ == "__main__":
    main()
