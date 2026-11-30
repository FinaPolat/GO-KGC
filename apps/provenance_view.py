"""Explain a GO-KGC run from its provenance: which words of the text each triple comes from,
how they were resolved, typed and linked. Used by kg_demo.py's Provenance tab.

    run = ProvRun.load("my_kg")                  # a kg_app.py / pipeline.py output folder
    run = ProvRun.load_files("prov.ttl", "kg.ttl", ontology=["onto.ttl"])
    run.documents()                              # [(doc_id, text)]
    run.statements(doc_id)                       # the triples found in that document
    run.document_html(doc_id, selected)          # the text with its anchors highlighted
    run.card_html(statement)                     # "why is this triple here?"
    run.rdf_of(statement)                        # its part of prov.ttl, in Turtle

Where each part comes from, as the views say too:
  prov.ttl, kg.ttl   the document text, every anchor (nif:Phrase with offsets), the entity
                     and class an entity anchor denotes (itsrdf:taIdentRef/taClassRef), every
                     triple (rdf:Statement) with one evidence node per place it was found
                     (subject/relation/object anchors), the run (prov:Activity); from kg.ttl
                     the entities' labels, types and owl:sameAs. Read with SPARQL (the
                     queries are in this file and shown in the demo).
  the ontology       type paths and the domain/range check, computed by the demo
                     (prov.ttl does not record checks).
  pipeline records   optional, not in prov.ttl: extraction_predictions.jsonl (the window the
                     model saw and its raw answer) and linking_predictions.jsonl (the
                     candidates shown, the model's answer, the link status).
"""
import html
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import unquote

from rdflib import Graph, Literal, URIRef
from rdflib.namespace import OWL, PROV, RDF, RDFS

from go_kgc.chunking import Chunker
from go_kgc.ontology import load_ontology

NIF = "http://persistence.uni-leipzig.org/nlp2rdf/ontologies/nif-core#"
PREFIXES = f"""PREFIX nif: <{NIF}>
PREFIX prov: <http://www.w3.org/ns/prov#>
PREFIX rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#>
PREFIX itsrdf: <http://www.w3.org/2005/11/its/rdf#>
"""

Q_DOCUMENTS = PREFIXES + """
SELECT ?context ?text WHERE {
  ?context a nif:Context ; nif:isString ?text .
}"""

Q_STATEMENTS = PREFIXES + """
SELECT ?statement ?subject ?predicate ?object ?evidence ?role ?phrase WHERE {
  ?statement a rdf:Statement ;
             rdf:subject ?subject ; rdf:predicate ?predicate ; rdf:object ?object ;
             prov:wasDerivedFrom ?evidence .
  ?evidence prov:wasDerivedFrom ?context .
  ?evidence ?role ?phrase .
  ?phrase a nif:Phrase .
  FILTER (?context = ?doc)
}"""

Q_PHRASES = PREFIXES + """
SELECT ?phrase ?words ?begin ?end ?entity ?class WHERE {
  ?phrase a nif:Phrase ; nif:referenceContext ?doc ;
          nif:anchorOf ?words ; nif:beginIndex ?begin ; nif:endIndex ?end .
  OPTIONAL { ?phrase itsrdf:taIdentRef ?entity }
  OPTIONAL { ?phrase itsrdf:taClassRef ?class }
}"""

Q_RUN = PREFIXES + """
SELECT ?run ?property ?value WHERE {
  ?run a prov:Activity ; ?property ?value .
}"""

ROLE_NAMES = ("subject", "relation", "object")
_CHUNKER = None


def split_sentences(text):
    global _CHUNKER
    _CHUNKER = _CHUNKER or Chunker()
    return _CHUNKER.sentences(text)
COLORS = {"entity": "rgba(59,130,246,.22)", "relation": "rgba(245,158,11,.28)", "literal": "rgba(16,185,129,.25)"}
SELECTED = {"subject": "#2563eb", "relation": "#d97706", "object": "#059669"}


def esc(x):
    return html.escape(str(x), quote=True)


def local(iri):
    s = unquote(str(iri))
    for sep in ("#", "/"):
        if sep in s:
            s = s.rsplit(sep, 1)[1] or s
    return s


def short(iri):
    s = str(iri)
    for ns, p in (("http://www.wikidata.org/entity/", "wd:"), ("http://dbpedia.org/resource/", "dbr:"),
                  ("http://dbpedia.org/ontology/", "dbo:")):
        if s.startswith(ns):
            return p + s[len(ns):]
    return s


def doc_id_of(context):
    """<base>doc/<doc_id>#char=0,N -> doc_id."""
    return unquote(str(context).split("#", 1)[0].rstrip("/").rsplit("/", 1)[-1])


def read_jsonl(path):
    p = Path(path)
    if not p.is_file():
        return []
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


class ProvRun:
    def __init__(self, prov, kg, ontology=None, windows=None, links=None, files=None):
        self.prov, self.kg, self.onto = prov, kg, ontology
        self.files = files or {}
        self._sentences, self._statements, self._phrases, self._mentions = {}, {}, {}, None
        self.docs = {doc_id_of(r.context): (r.context, str(r.text)) for r in prov.query(Q_DOCUMENTS)}
        self.windows = defaultdict(list)                      # doc_id -> [extraction rows]
        for w in windows or []:
            self.windows[w.get("doc_id")].append(w)
        self.links = {}                                       # (doc_id, begin, end) -> linking row
        for r in links or []:
            span = r.get("span") or []
            if span:
                self.links[(r.get("doc_id"), span[0][0], span[-1][1])] = r
        if self.onto is not None:
            self.class_name = {URIRef(v): k for k, v in self.onto.class_iri.items()}
            self.rel_name = {URIRef(v): k for k, v in self.onto.relation_iri.items()}
            self.rel_schema = {r["name"]: r for r in self.onto.schema["relations"]}
            self.parent = {c: p for c, p in self.onto.schema["hierarchy"]}

    # ------------------------------------------------------------ loading

    @classmethod
    def load(cls, folder, ontology=None):
        """A kg_app.py / pipeline.py output folder: prov.ttl, kg.ttl and, if there, the
        pipeline's JSONL records. `ontology`: files or folder (default: the run's own,
        as prov.ttl records it, if still there)."""
        folder = Path(folder)
        return cls.load_files(folder / "prov.ttl", folder / "kg.ttl", ontology,
                              folder / "extraction_predictions.jsonl", folder / "linking_predictions.jsonl")

    @classmethod
    def load_files(cls, prov_path, kg_path=None, ontology=None, extraction=None, linking=None):
        prov = Graph()
        prov.parse(str(prov_path), format="turtle")
        kg = Graph()
        if kg_path and Path(kg_path).is_file():
            kg.parse(str(kg_path), format="turtle")
        if ontology is None:                                  # the run's own files, if still there
            used = [unquote(str(v)[len("file://"):]) for r in prov.query(Q_RUN)
                    if local(r.property) == "used" and str(r.value).startswith("file://")
                    for v in [r.value]]
            ontology = [u for u in used if Path(u).is_file()] or None
        onto = None
        if ontology:
            try:
                onto = load_ontology(ontology if isinstance(ontology, (list, tuple)) else [ontology])
            except Exception:                                 # explanations without the ontology part
                onto = None
        files = {"prov": str(prov_path), "kg": str(kg_path) if kg_path else None,
                 "ontology": [str(o) for o in (ontology or [])] if isinstance(ontology, (list, tuple))
                 else ([str(ontology)] if ontology else []),
                 "extraction": str(extraction) if extraction and Path(extraction).is_file() else None,
                 "linking": str(linking) if linking and Path(linking).is_file() else None}
        return cls(prov, kg, onto, read_jsonl(extraction) if extraction else None,
                   read_jsonl(linking) if linking else None, files)

    # ------------------------------------------------------------ run and documents

    def run_info(self):
        info = defaultdict(list)
        for r in self.prov.query(Q_RUN):
            if isinstance(r.value, Literal) or local(r.property) == "used":
                info[local(r.property)].append(str(r.value))
        return dict(info)

    def documents(self):
        return [(d, text) for d, (_, text) in sorted(self.docs.items())]

    def phrases(self, doc_id):
        if doc_id in self._phrases:
            return self._phrases[doc_id]
        context, _ = self.docs[doc_id]
        out = self._phrases[doc_id] = {}
        for r in self.prov.query(Q_PHRASES, initBindings={"doc": context}):
            out[r.phrase] = {"iri": r.phrase, "words": str(r.words), "begin": int(r.begin), "end": int(r.end),
                             "entity": r.entity, "class": r["class"], "roles": set()}
        return out

    def statements(self, doc_id):
        """The triples with evidence in this document: [{id, subject, predicate, object,
        evidence: [{node, subject: [phrase], relation: [...], object: [...]}]}], in text order."""
        if doc_id in self._statements:
            return self._statements[doc_id]
        context, _ = self.docs[doc_id]
        phrases = self.phrases(doc_id)
        st = {}
        g, derived = self.prov, PROV.wasDerivedFrom
        # the same pattern as Q_STATEMENTS, walked from the document (rdflib's SPARQL join is slow here)
        for evidence in g.subjects(derived, context):
            for statement in g.subjects(derived, evidence):
                if (statement, RDF.type, RDF.Statement) not in g:
                    continue
                s = st.setdefault(statement, {"id": statement, "subject": g.value(statement, RDF.subject),
                                              "predicate": g.value(statement, RDF.predicate),
                                              "object": g.value(statement, RDF.object), "evidence": {}})
                ev = s["evidence"].setdefault(evidence, {"node": evidence, "subject": [], "relation": [], "object": []})
                for prop, phrase in g.predicate_objects(evidence):
                    role = local(prop).replace("Anchor", "")
                    ph = phrases.get(phrase)
                    if role in ROLE_NAMES and ph and ph not in ev[role]:
                        ev[role].append(ph)
                        ph["roles"].add(role)
        out = []
        for s in st.values():
            evs = []
            for ev in s["evidence"].values():
                for role in ROLE_NAMES:
                    ev[role].sort(key=lambda p: p["begin"])
                evs.append(ev)
            evs.sort(key=lambda e: min([p["begin"] for r in ROLE_NAMES for p in e[r]] or [0]))
            s["evidence"] = evs
            out.append(s)
        first = lambda s: min([p["begin"] for e in s["evidence"] for r in ROLE_NAMES for p in e[r]] or [0])
        self._statements[doc_id] = sorted(out, key=first)
        return self._statements[doc_id]

    # ------------------------------------------------------------ names, types, links

    def label(self, node):
        """kg.ttl's rdfs:label; without kg.ttl, a minted entity's name (from its IRI) or the
        words a linked entity was mentioned with most often (prov.ttl's nif:anchorOf)."""
        if isinstance(node, Literal):
            return str(node)
        lab = self.kg.value(node, RDFS.label)
        if lab is not None:
            return str(lab)
        if not self.is_linked(node):
            return local(node).replace("_", " ")
        if self._mentions is None:
            self._mentions = defaultdict(Counter)
            q = PREFIXES + "SELECT ?entity ?words WHERE { ?p itsrdf:taIdentRef ?entity ; nif:anchorOf ?words . }"
            for r in self.prov.query(q):
                self._mentions[r.entity][str(r.words)] += 1
        words = self._mentions.get(node)
        if words:                                    # most frequent; among those the longest (a name, not "it")
            top = max(words.values())
            return max((w for w, c in words.items() if c == top), key=len)
        return local(node)

    def types(self, node):
        """kg.ttl's rdf:type; without kg.ttl, the classes prov.ttl gives the entity's anchors."""
        if not isinstance(node, URIRef):
            return []
        found = {local(t) for t in self.kg.objects(node, RDF.type)}
        if not found:
            found = {local(c) for ph in self.prov.subjects(URIRef("http://www.w3.org/2005/11/its/rdf#taIdentRef"), node)
                     for c in self.prov.objects(ph, URIRef("http://www.w3.org/2005/11/its/rdf#taClassRef"))}
        return sorted(found)

    def same_as(self, node):
        return sorted(str(x) for x in self.kg.objects(node, OWL.sameAs))

    def relation_label(self, pred):
        return self.rel_name.get(pred, local(pred)) if self.onto is not None else local(pred)

    def is_linked(self, node):
        """Linked to the knowledge base, or an IRI minted by GO-KGC (<base>entity/<name>)?"""
        s = str(node)
        return isinstance(node, URIRef) and ("wikidata.org/entity/" in s or "/entity/" not in s)

    def class_path(self, class_iri):
        if self.onto is None or class_iri is None:
            return [local(class_iri)] if class_iri is not None else []
        name = self.class_name.get(URIRef(class_iri), local(class_iri))
        path, seen = [name], {name}
        while path[-1] in self.parent and self.parent[path[-1]] not in seen:
            path.append(self.parent[path[-1]])
            seen.add(path[-1])
        return path

    def fits(self, cls, allowed):
        if not allowed:
            return True
        return any(c in allowed for c in self.class_path_by_name(cls))

    def class_path_by_name(self, name):
        path, seen = [name], {name}
        while path[-1] in self.parent and self.parent[path[-1]] not in seen:
            path.append(self.parent[path[-1]])
            seen.add(path[-1])
        return path

    def check(self, s):
        """Domain/range of the triple against the ontology (computed here, not in prov.ttl)."""
        if self.onto is None:
            return None
        rel = self.rel_name.get(s["predicate"])
        if rel is None:
            return {"relation": None}
        r = self.rel_schema.get(rel, {})
        ev = s["evidence"][0] if s["evidence"] else {}
        cls = lambda role: next((p["class"] for p in ev.get(role, []) if p.get("class") is not None), None)
        sc, oc = cls("subject"), cls("object")
        sname = self.class_name.get(sc) if sc is not None else (self.types(s["subject"]) or [None])[0]
        oname = self.class_name.get(oc) if oc is not None else None
        literal = isinstance(s["object"], Literal)
        return {"relation": rel, "domain": r.get("domain", []), "range": r.get("range", []),
                "subject_class": sname, "object_class": oname, "literal": literal,
                "datatype": local(s["object"].datatype) if literal and s["object"].datatype else ("string" if literal else None),
                "domain_ok": sname is not None and self.fits(sname, r.get("domain", [])),
                "range_ok": True if literal else (oname is not None and self.fits(oname, r.get("range", [])))}

    def link_record(self, doc_id, phrase):
        return self.links.get((doc_id, phrase["begin"], phrase["end"]))

    def windows_for(self, doc_id, ev):
        spans = [(p["begin"], p["end"]) for r in ROLE_NAMES for p in ev[r]]
        if not spans:
            return []
        lo, hi = min(b for b, _ in spans), max(e for _, e in spans)
        return [w for w in self.windows.get(doc_id, []) if w.get("start", 0) <= lo and hi <= w.get("end", -1)]

    def sentences(self, doc_id):
        if doc_id not in self._sentences:
            self._sentences[doc_id] = split_sentences(self.docs[doc_id][1])
        return self._sentences[doc_id]

    # ------------------------------------------------------------ views

    def table(self, doc_id):
        """Rows for the triple table: #, subject, relation, object, linked, anchor spans."""
        rows = []
        for i, s in enumerate(self.statements(doc_id), 1):
            linked = [x for x in (s["subject"], s["object"]) if isinstance(x, URIRef)]
            rows.append([i, self.label(s["subject"]), self.relation_label(s["predicate"]), self.label(s["object"]),
                         f"{sum(self.is_linked(x) for x in linked)}/{len(linked)}", self.anchor_spans(s)])
        return rows

    @staticmethod
    def anchor_spans(statement):
        """The words the model wrote for a triple, with their character offsets in the document:
        'S "Abilene Regional Airport" [3-27] · R "runway length" [37-50] · O "2195" [54-58]'.
        One line per distinct anchoring; an anchoring found more than once (overlapping windows)
        gets "(n×)"."""
        seen = {}
        for ev in statement["evidence"]:
            key = tuple((role[0].upper(), p["words"], p["begin"], p["end"])
                        for role in ROLE_NAMES for p in ev[role])
            if key:
                seen[key] = seen.get(key, 0) + 1
        lines = []
        for key, n in seen.items():
            line = " · ".join(f'{r} "{w}" [{b}-{e}]' for r, w, b, e in key)
            lines.append(line + (f" ({n}×)" if n > 1 else ""))
        return "\n".join(lines) or "-"

    def document_html(self, doc_id, selected=None):
        """The document with every anchor highlighted (entity / relation / literal); the
        anchors of the selected triple outlined and marked S, R, O."""
        _, text = self.docs[doc_id]
        phrases = list(self.phrases(doc_id).values())
        statements = self.statements(doc_id)
        for s in statements:                                  # roles of each phrase
            for ev in s["evidence"]:
                for role in ROLE_NAMES:
                    for p in ev[role]:
                        for q in phrases:
                            if q["iri"] == p["iri"]:
                                q["roles"].add(role)
        sel_role = {}
        if selected is not None:
            for ev in selected["evidence"]:
                for role in ROLE_NAMES:
                    for p in ev[role]:
                        sel_role[p["iri"]] = role
        kind = lambda p: ("relation" if "relation" in p["roles"] and p["entity"] is None
                          else "entity" if p["entity"] is not None else "literal")
        cuts = sorted({0, len(text)} | {p["begin"] for p in phrases} | {p["end"] for p in phrases})
        out = []
        for a, b in zip(cuts, cuts[1:]):
            cover = [p for p in phrases if p["begin"] <= a and b <= p["end"]]
            seg = esc(text[a:b]).replace("\n", "<br>")
            if not cover:
                out.append(seg)
                continue
            inner = min(cover, key=lambda p: p["end"] - p["begin"])
            tip = "; ".join(f"{kind(p)} '{p['words']}'" + (f" → {self.label(p['entity'])} ({short(p['entity'])})"
                                                          if p["entity"] is not None else "") for p in cover)
            sel = next((sel_role[p["iri"]] for p in cover if p["iri"] in sel_role), None)
            style = f"background:{COLORS[kind(inner)]};border-radius:3px;padding:0 1px;"
            if sel:
                style += f"outline:2px solid {SELECTED[sel]};font-weight:600;"
            mark = f'<mark style="{style}" title="{esc(tip)}">{seg}</mark>'
            starts = sel and any(p["begin"] == a and p["iri"] in sel_role for p in cover)
            if starts:
                mark += f'<sup style="color:{SELECTED[sel]};font-weight:700">{sel[0].upper()}</sup>'
            out.append(mark)
        legend = " ".join(f'<mark style="background:{c};border-radius:3px;padding:0 4px">{k}</mark>'
                          for k, c in COLORS.items())
        return (f'<div style="font-size:.85em;margin-bottom:.4em">Anchors: {legend} '
                f'<span style="opacity:.7">(hover for what each one denotes)</span></div>'
                f'<div style="line-height:1.9">{"".join(out)}</div>')

    def _sentence_span(self, doc_id, ev):
        """(start, end) of the sentence(s) an evidence node's anchors are in: the gokgc:sentence
        prov.ttl records for it, or (files written before it did) the document split here."""
        for prop, node in self.prov.predicate_objects(ev["node"]):
            if local(prop) == "sentence":
                b = self.prov.value(node, URIRef(NIF + "beginIndex"))
                e = self.prov.value(node, URIRef(NIF + "endIndex"))
                if b is not None and e is not None:
                    return int(b), int(e)
        spans = [(ph["begin"], ph["end"]) for r in ROLE_NAMES for ph in ev[r]]
        if not spans:
            return (0, 0)
        lo, hi = min(b for b, _ in spans), max(e for _, e in spans)
        sents = [(a, b) for a, b in self.sentences(doc_id) if a < hi and b > lo] or [(lo, hi)]
        return sents[0][0], sents[-1][1]

    def _sentence_html(self, doc_id, ev):
        _, text = self.docs[doc_id]
        spans = [(p["begin"], p["end"], role) for role in ROLE_NAMES for p in ev[role]]
        lo, hi = min(b for b, _, _ in spans), max(e for _, e, _ in spans)
        sents = [(s, e) for s, e in self.sentences(doc_id) if s < hi and e > lo] or [(lo, hi)]
        a, b = sents[0][0], sents[-1][1]
        out, pos = [], a
        for s, e, role in sorted(spans):
            if s < pos:
                continue
            out.append(esc(text[pos:s]))
            out.append(f'<b style="color:{SELECTED[role]}">[{esc(text[s:e])}]<sub>{role[0].upper()}</sub></b>')
            pos = e
        out.append(esc(text[pos:b]))
        where = f"characters {lo}–{hi}" + (f", sentence {self.sentences(doc_id).index(sents[0]) + 1}"
                                         if sents[0] in self.sentences(doc_id) else "")
        return f'<blockquote style="margin:.3em 0">“{"".join(out)}”</blockquote><div style="font-size:.8em;opacity:.75">{where}</div>'

    def card_html(self, doc_id, s):
        """Why is this triple in the graph? From prov.ttl/kg.ttl first, then the ontology
        and the pipeline records, each part saying where it comes from."""
        S, P, O = s["subject"], s["predicate"], s["object"]
        o_text = (f'"{esc(O)}"' + (f' <span style="opacity:.7">({local(O.datatype)})</span>' if O.datatype else "")
                  if isinstance(O, Literal) else esc(self.label(O)))
        src = lambda t: f'<span style="font-size:.75em;opacity:.65;font-weight:normal"> — {t}</span>'
        h = [f'<h3 style="margin:.2em 0">{esc(self.label(S))} — <i>{esc(self.relation_label(P))}</i> — {o_text}</h3>']

        # 1. evidence
        n = len(s["evidence"])
        h.append(f'<h4>1. Where it is in the text{src("prov.ttl: evidence nodes and nif:Phrase anchors")}</h4>')
        where = [self._sentence_span(doc_id, ev) for ev in s["evidence"]]
        k = len(set(where))
        times = f"Extracted {n} time{'s' if n != 1 else ''}"
        if k < n:     # overlapping windows: the model saw the sentence more than once
            times += (f", from {k} sentence{'s' if k != 1 else ''} (one evidence node per extraction; the "
                      f"pipeline's windows overlap, so a sentence can be read more than once)")
        h.append(f"<p>{times}. The model wrote the exact words marked S (subject), R (relation) and O (object):</p>")
        for i, ev in enumerate(s["evidence"]):
            if where[i] in where[:i]:
                h.append("<p style='font-size:.8em;opacity:.7;margin:.2em 0'>the same sentence, extracted again "
                         "(anchors as written that time):</p>")
            h.append(self._sentence_html(doc_id, ev))

        # 2. resolution: anchor words -> graph value
        h.append(f'<h4>2. From words to graph values{src("prov.ttl: itsrdf:taIdentRef; kg.ttl: rdfs:label")}</h4><ul>')
        for role, node in (("subject", S), ("object", O)):
            words = sorted({p["words"] for ev in s["evidence"] for p in ev[role]})
            value = self.label(node)
            if isinstance(node, Literal):
                same = words == [str(node)]
                h.append(f"<li>{role}: the words {', '.join(map(repr, words))} → the literal "
                         f"<code>{esc(node)}</code>{' (as written)' if same else ' (normalized by the model)'}</li>")
            else:
                differs = [w for w in words if w.casefold() != value.casefold()]
                note = (f" — the model resolved {', '.join(map(repr, differs))} to the entity it refers to"
                        if differs else "")
                h.append(f"<li>{role}: {', '.join(map(repr, words))} → <b>{esc(value)}</b>{esc(note)}</li>")
        rwords = sorted({p["words"] for ev in s["evidence"] for p in ev["relation"]})
        h.append(f"<li>relation: {', '.join(map(repr, rwords)) or '(no relation words)'} → the ontology relation "
                 f"<code>{esc(self.relation_label(P))}</code> (<code>{esc(short(P))}</code>)</li></ul>")

        # 3. types and the ontology
        chk = self.check(s)
        h.append(f'<h4>3. Types and the ontology{src("types: prov.ttl itsrdf:taClassRef, kg.ttl rdf:type; checks: computed by the demo from the ontology")}</h4><ul>')
        for role, node in (("subject", S), ("object", O)):
            if isinstance(node, Literal):
                h.append(f"<li>{role}: a literal value" + (f" of type <code>{esc(local(node.datatype))}</code>"
                                                           if node.datatype else "") + "</li>")
                continue
            classes = sorted({p["class"] for ev in s["evidence"] for p in ev[role] if p.get("class") is not None},
                             key=str)
            if classes:
                paths = [" → ".join(self.class_path(c)) for c in classes]
                h.append(f"<li>{role}: typed as {', '.join(f'<code>{esc(x)}</code>' for x in paths)}</li>")
            else:
                h.append(f"<li>{role}: types in the graph: {esc(', '.join(self.types(node)) or 'none')}</li>")
        if chk is None:
            h.append("<li><i>Domain and range not checked: the ontology is not available.</i></li>")
        elif chk.get("relation") is None:
            h.append("<li>⚠️ The relation is not in the ontology.</li>")
        else:
            ok = lambda b: "✅ fits" if b else "⚠️ outside"
            h.append(f"<li>Domain of <code>{esc(chk['relation'])}</code>: {esc(' or '.join(chk['domain']) or 'any')} — "
                     f"subject {esc(chk['subject_class'] or '?')}: {ok(chk['domain_ok'])}</li>")
            rng = (f"object is a literal ({esc(chk['datatype'])})" if chk["literal"]
                   else f"object {esc(chk['object_class'] or '?')}: {ok(chk['range_ok'])}")
            h.append(f"<li>Range: {esc(' or '.join(chk['range']) or 'any')} — {rng}</li>")
        h.append("</ul>")

        # 4. linking
        h.append(f'<h4>4. Linking to the knowledge base{src("prov.ttl/kg.ttl: the entity IRI and owl:sameAs; candidates: pipeline record, not in prov.ttl")}</h4><ul>')
        for role, node in (("subject", S), ("object", O)):
            if isinstance(node, Literal):
                continue
            if self.is_linked(node):
                others = self.same_as(node)
                h.append(f"<li>{role} <b>{esc(self.label(node))}</b> → <a href='{esc(node)}' target='_blank'>"
                         f"{esc(short(node))}</a>" + (f" (also {', '.join(esc(short(x)) for x in others)})" if others else "")
                         + "</li>")
            else:
                h.append(f"<li>{role} <b>{esc(self.label(node))}</b>: not linked; it has an IRI minted by GO-KGC "
                         f"(<code>{esc(short(node))}</code>)</li>")
            rec = next((self.link_record(doc_id, p) for ev in s["evidence"] for p in ev[role]
                        if self.link_record(doc_id, p)), None)
            if rec:
                titles = rec.get("candidate_titles") or []
                chosen = (rec.get("link") or {}).get("title")
                status = (rec.get("link") or {}).get("status")
                cands = ", ".join(f"<b>{esc(t)}</b>" if t == chosen else esc(t) for t in titles) or "none"
                h.append(f"<li style='list-style:none'><details><summary>How {esc(self.label(node))} was linked "
                         f"(status: {esc(status)})</summary>The mention “{esc(rec.get('anchor_text'))}”, resolved to "
                         f"“{esc(rec.get('mention'))}” ({esc(rec.get('entity_type'))}), got {len(titles)} candidates: "
                         f"{cands}. The model answered <code>{esc((rec.get('prediction') or '').strip()[-60:])}</code>."
                         f"</details></li>")
        h.append("</ul>")

        # 5. the model's own output for the window
        wins = [w for ev in s["evidence"][:1] for w in self.windows_for(doc_id, ev)]
        if wins:
            h.append(f'<h4>5. What the model saw and answered{src("pipeline record (extraction_predictions.jsonl), not in prov.ttl")}</h4>')
            for w in wins[:2]:
                pred = w.get("prediction") or ""
                pred = re.sub(r"^\s*<think>\s*</think>\s*", "", pred)
                h.append(f"<details><summary>Window {esc(w.get('start'))}–{esc(w.get('end'))} "
                         f"(status: {esc(w.get('status'))})</summary><blockquote>{esc(w.get('text'))}</blockquote>"
                         f"<pre style='white-space:pre-wrap;font-size:.8em;max-height:18em;overflow:auto'>{esc(pred)}</pre>"
                         f"</details>")
        return "\n".join(h)

    def rdf_of(self, s):
        """The statement, its evidence nodes and anchor phrases, as in prov.ttl (Turtle)."""
        g = Graph()
        for prefix, ns in self.prov.namespaces():
            g.bind(prefix, ns)
        g += self.prov.triples((s["id"], None, None))
        for ev in s["evidence"]:
            g += self.prov.triples((ev["node"], None, None))
            for role in ROLE_NAMES:
                for p in ev[role]:
                    g += self.prov.triples((p["iri"], None, None))
        return g.serialize(format="turtle")

    def statement_query(self, s):
        """A SPARQL query that finds this statement's evidence in prov.ttl."""
        return (PREFIXES + "PREFIX gokgc: <" + str(s["id"]).split("/statement/")[0] + "/vocab#>\n"
                "SELECT ?evidence ?role ?words ?begin ?end WHERE {\n"
                f"  <{s['id']}> prov:wasDerivedFrom ?evidence .\n"
                "  ?evidence ?role ?phrase .\n"
                "  ?phrase nif:anchorOf ?words ; nif:beginIndex ?begin ; nif:endIndex ?end .\n"
                "} ORDER BY ?begin")

    # ------------------------------------------------------------ facts for the chat

    def facts(self):
        """Every statement as a numbered fact with its evidence, for answers with citations:
        [{n, line, doc_id, statement, sentence}]."""
        out = []
        for doc_id, text in self.documents():
            for s in self.statements(doc_id):
                ty = lambda x: (self.types(x) or ["?"])[0] if isinstance(x, URIRef) else \
                    (local(x.datatype) if isinstance(x, Literal) and x.datatype else "literal")
                line = (f"{self.label(s['subject'])} [{ty(s['subject'])}] | {self.relation_label(s['predicate'])} | "
                        f"{self.label(s['object'])} [{ty(s['object'])}]")
                ev = s["evidence"][0] if s["evidence"] else None
                sentence = ""
                if ev and any(ev[r] for r in ROLE_NAMES):
                    b, e = self._sentence_span(doc_id, ev)
                    sentence = text[b:e]
                out.append({"n": len(out) + 1, "line": line, "doc_id": doc_id, "statement": s, "sentence": sentence})
        return out