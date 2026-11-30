"""Verbalize a detailed ontology schema into the $schema_block of the KG prompt.

Expected schema shape (key aliases are accepted, see _ALIASES below):

    {
        "entity_types": [
            {"name": "Place", "description": "...", "parent": None},
            {"name": "City", "description": "...", "parent": "Settlement"},
            {"name": "xsd:date", "description": "A calendar date."},
            ...
        ],
        "relations": [
            {
                "name": "location",
                "description": "...",
                "domain": "Place",                 # str or list of str
                "range": "Place",                  # str or list of str
                "domain_description": "...",       # optional
                "range_description": "...",        # optional
            },
            ...
        ],
        # optional; if absent, the hierarchy is built from each type's "parent"
        "hierarchy": {"City": ["Settlement"], ...}   # child -> parent(s)
    }

`entity_types` and `relations` can also be dicts keyed by name, e.g.
{"City": {"description": "...", "parent": "Settlement"}} or {"City": "description"}.
"""

from collections import defaultdict

_ALIASES = {
    "entity_types": ["entity_types", "types", "concepts", "classes"],
    "relations": ["relations", "properties", "predicates"],
    "hierarchy": ["hierarchy", "type_hierarchy", "subclass_of"],
    "name": ["name", "label", "id", "qid", "pid", "type", "relation"],
    "description": ["description", "desc", "definition", "comment"],
    "parent": ["parent", "parents", "super_type", "supertype", "subClassOf", "subclass_of"],
    "domain": ["domain", "domains"],
    "range": ["range", "ranges"],
    "domain_description": ["domain_description", "domain_desc"],
    "range_description": ["range_description", "range_desc"],
}


def _get(d, key, default=None):
    for k in _ALIASES[key]:
        if k in d and d[k] not in (None, "", []):
            return d[k]
    return default


def _as_list(x):
    if x is None:
        return []
    return [x] if isinstance(x, str) else list(x)


def _normalize_items(items):
    """List of dicts, or dict keyed by name -> dict or description string."""
    if isinstance(items, dict):
        out = []
        for name, v in items.items():
            v = {"description": v} if isinstance(v, str) else dict(v or {})
            v.setdefault("name", name)
            out.append(v)
        return out
    return [{"name": x} if isinstance(x, str) else x for x in (items or [])]


def _clean(text):
    return " ".join(str(text).split()).rstrip(".") + "." if text else ""


def _is_literal(t):
    return t.startswith("xsd:") or t.startswith("rdf:") or t.lower() in {"literal", "string"}


def _build_parents(types, schema):
    parents = defaultdict(list)
    explicit = _get(schema, "hierarchy")
    if isinstance(explicit, list):
        # list of IsA edges, e.g. {"id": "IsA", "label": "IsA", "domain": child, "range": parent}
        # or [child, parent] pairs
        for h in explicit:
            if isinstance(h, (list, tuple)):
                child, parent = h[0], h[1]
            else:
                child, parent = h.get("domain"), h.get("range")
            if child and parent and parent not in parents[child]:
                parents[child].append(parent)
    elif explicit:
        for child, ps in explicit.items():
            parents[child].extend(p for p in _as_list(ps) if p not in parents[child])
    else:
        for t in types:
            for p in _as_list(_get(t, "parent")):
                if p not in parents[t["name"]]:
                    parents[t["name"]].append(p)
    return parents


def _render_hierarchy(names, parents):
    children = defaultdict(list)
    for child, ps in parents.items():
        for p in ps:
            children[p].append(child)
    for p in children:
        children[p].sort()

    all_nodes = set(names) | set(parents) | set(children)
    roots = sorted(n for n in all_nodes if not parents.get(n) and not _is_literal(n))
    lines = []

    def walk(node, depth, path):
        lines.append("  " * depth + f"- {node}")
        for c in children.get(node, []):
            if c not in path:  # guard against cycles
                walk(c, depth + 1, path | {c})

    for r in roots:
        walk(r, 0, {r})
    return lines


def _side(label, types, explicit_desc):
    types = _as_list(types)
    if not types:
        return None
    line = f"  {label}: {' or '.join(types)}"
    if explicit_desc:
        line += f" — {_clean(explicit_desc)}"
    return line


def _hierarchy_lines(names, parents):
    """'Parent: child1, child2' lines in depth-first order, then types with no
    parent and no subtypes on a single 'Other types' line."""
    children = defaultdict(list)
    for child, ps in parents.items():
        for p in ps:
            children[p].append(child)
    nodes = set(names) | set(parents) | set(children)
    roots = sorted(n for n in nodes if not parents.get(n) and not _is_literal(n))
    lines, seen = [], set()

    def walk(n):
        if n in seen:
            return
        seen.add(n)
        kids = sorted(children.get(n, []))
        if kids:
            lines.append(f"{n}: {', '.join(kids)}")
            for k in kids:
                walk(k)

    for r in roots:
        walk(r)
    isolated = [r for r in roots if not children.get(r)]
    if isolated:
        lines.append(f"Other types: {', '.join(isolated)}")
    return lines


def _verbalize_compact(types, relations, parents, grouped):
    entity_types = sorted(t["name"] for t in types if not _is_literal(t["name"]))
    literal_types = sorted(t["name"] for t in types if _is_literal(t["name"]))
    alt = lambda xs: "|".join(_as_list(xs)) or "?"

    out = ["### Types (Parent: subtypes; a subtype satisfies its ancestors' domain/range)"]
    out += _hierarchy_lines(entity_types, parents)
    if literal_types:
        out.append(f"Literals: {', '.join(literal_types)}")
    described = [t for t in types if _get(t, "description")]
    if described:
        out += ["", "### Type descriptions"]
        out += [f"- {t['name']}: {_clean(_get(t, 'description'))}"
                for t in sorted(described, key=lambda t: t["name"])]

    if grouped:
        out += ["", "### Relations (domain -> range: relations)"]
        groups = defaultdict(list)
        for r in relations:
            groups[(alt(_get(r, "domain")), alt(_get(r, "range")))].append(r["name"])
        for (d, rg), names in sorted(groups.items()):
            out.append(f"- {d} -> {rg}: {', '.join(sorted(names))}")
    else:
        out += ["", "### Relations (name: domain -> range)"]
        for r in sorted(relations, key=lambda r: r["name"]):
            line = f"- {r['name']}: {alt(_get(r, 'domain'))} -> {alt(_get(r, 'range'))}"
            desc = _clean(_get(r, "description"))
            out.append(line + (f" — {desc}" if desc else ""))
    return "\n".join(out)


def verbalize_schema(schema, style="full", include_hierarchy=True, include_type_parent=True):
    """style:
      "full"    – sections for entity types, literal types, relations and an indented tree
      "compact" – hierarchy as 'Parent: subtypes' lines (doubles as the type list),
                  one 'name: domain -> range' line per relation
      "grouped" – like compact, but relations sharing a domain/range are listed together
                  (relation descriptions are not shown in this style)
    """
    types = _normalize_items(_get(schema, "entity_types", []))
    relations = _normalize_items(_get(schema, "relations", []))
    parents = _build_parents(types, schema)

    # Literal types used as ranges but never declared still get listed.
    declared = {t["name"] for t in types}
    for r in relations:
        for t in _as_list(_get(r, "range")) + _as_list(_get(r, "domain")):
            if t not in declared:
                types.append({"name": t})
                declared.add(t)

    if style in ("compact", "grouped"):
        return _verbalize_compact(types, relations, parents, grouped=(style == "grouped"))
    if style != "full":
        raise ValueError(f"Unknown style {style!r}; use 'full', 'compact' or 'grouped'")

    entity_types = sorted((t for t in types if not _is_literal(t["name"])), key=lambda t: t["name"])
    literal_types = sorted((t for t in types if _is_literal(t["name"])), key=lambda t: t["name"])

    def type_line(t):
        line = f"- {t['name']}"
        desc = _clean(_get(t, "description"))
        if desc:
            line += f": {desc}"
        ps = parents.get(t["name"])
        if include_type_parent and ps:
            line += f" (subtype of {', '.join(ps)})"
        return line

    has_desc = any(_get(t, "description") for t in types)

    out = ["### Entity types"]
    if has_desc:
        out += [type_line(t) for t in entity_types] or ["- (none)"]
    else:  # names only: a compact list; parents are shown in the hierarchy section
        out.append(", ".join(t["name"] for t in entity_types) or "(none)")

    if literal_types:
        out += ["", "### Literal types"]
        if has_desc:
            out += [type_line(t) for t in literal_types]
        else:
            out.append(", ".join(t["name"] for t in literal_types))

    out += ["", "### Relations"]
    for r in sorted(relations, key=lambda r: r["name"]):
        desc = _clean(_get(r, "description"))
        dom, rng = _as_list(_get(r, "domain")), _as_list(_get(r, "range"))
        if not desc and not _get(r, "domain_description") and not _get(r, "range_description"):
            # nothing to explain beyond the types: one compact line
            parts = []
            if dom:
                parts.append(f"domain: {' or '.join(dom)}")
            if rng:
                parts.append(f"range: {' or '.join(rng)}")
            out.append(f"- {r['name']}" + (f" ({'; '.join(parts)})" if parts else ""))
            continue
        out.append(f"- {r['name']}" + (f": {desc}" if desc else ""))
        for side in (
            _side("Domain (subject)", _get(r, "domain"), _get(r, "domain_description")),
            _side("Range (object)", _get(r, "range"), _get(r, "range_description")),
        ):
            if side:
                out.append(side)

    if include_hierarchy and parents:
        out += ["", "### Type hierarchy (each type is indented under its parent; "
                    "a subtype satisfies any domain or range stated for its ancestors)"]
        out += _render_hierarchy([t["name"] for t in entity_types], parents)

    return "\n".join(out)


def build_user_prompt(text, schema, template):
    """template is your USER_PROMPT_TEMPLATE (a string.Template)."""
    return template.substitute(text=text, schema_block=verbalize_schema(schema))


if __name__ == "__main__":
    demo = {
        "entity_types": [
            {"name": "Place", "description": "A physical location."},
            {"name": "PopulatedPlace", "description": "A place inhabited by people.", "parent": "Place"},
            {"name": "Settlement", "description": "A community where people live.", "parent": "PopulatedPlace"},
            {"name": "City", "description": "A large, permanent settlement.", "parent": "Settlement"},
            {"name": "CapitalCity", "description": "The city where a country's government sits.", "parent": "City"},
            {"name": "Country", "description": "A nation with its own government.", "parent": "PopulatedPlace"},
            {"name": "Infrastructure", "description": "Facilities serving a community.", "parent": "Place"},
            {"name": "Airport", "description": "A place where aircraft take off and land.", "parent": "Infrastructure"},
            {"name": "Organisation", "description": "A group of people with a shared purpose."},
            {"name": "Company", "description": "A business organisation.", "parent": "Organisation"},
            {"name": "xsd:decimal", "description": "A decimal number."},
        ],
        "relations": [
            {"name": "location", "description": "Where the subject is located.",
             "domain": "Place", "range": "Place",
             "domain_description": "the thing that is located",
             "range_description": "the place where it is located"},
            {"name": "operatingOrganisation", "description": "The organisation that operates the subject.",
             "domain": "Airport", "range": "Organisation"},
            {"name": "runwayLength", "description": "Length of a runway in metres.",
             "domain": "Airport", "range": "xsd:decimal"},
            {"name": "country", "description": "The country the subject belongs to.",
             "domain": "PopulatedPlace", "range": "Country"},
        ],
    }
    print(verbalize_schema(demo))
