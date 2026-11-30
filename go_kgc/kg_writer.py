"""Write extracted triplets and entity links as RDF: a knowledge graph and its provenance.

    writer = KGWriter(ontology, base="http://example.org/gokgc/", link_target="wikidata",
                      extraction_model="FinaPolat/Qwen3-8B-GO-KGC-sft-joint-epoch2")
    links = {json.dumps(row["span"]): resolve_link(row, answer) for row, answer in linking}
    writer.add_document("doc1", text, merged_triplets, links)
    writer.serialize("kg.ttl", "prov.ttl")
    writer.report        # what was written, skipped or reported

kg.ttl, the knowledge graph:
- one IRI per entity: its knowledge-base IRI when linked (link_target "wikidata": wd:Q31,
  "dbpedia": dbr:Belgium, "wikipedia": https://en.wikipedia.org/wiki/Belgium; a dictionary
  key that is an IRI is used as it is), else a minted IRI <base>entity/<Name>. With
  same_as=True, a linked entity also gets owl:sameAs to its other known IRIs.
- rdf:type with the predicted class IRI(s) and rdfs:label with the canonical name;
- the triples, with ontology IRIs; literal objects typed with their xsd: datatype.

prov.ttl, how each triple was found (NIF 2.0 and PROV-O):
- the document as nif:Context (nif:isString = the text) and every anchor as a nif:Phrase
  (begin and end offset, anchorOf), with itsrdf:taIdentRef for entity anchors;
- every triple as an rdf:Statement, with one evidence node per place it was found
  (subject, relation and object anchors) and prov:wasGeneratedBy the run. Each evidence
  node also gives the text it was read from: gokgc:sentence, the sentence(s) of the
  window that contain its anchors (also prov:wasDerivedFrom), and gokgc:window, the
  window the model was given; both are nif:OffsetBasedString with nif:anchorOf (the
  text), nif:beginIndex, nif:endIndex and nif:referenceContext;
- the run as a prov:Activity: models, ontology files, start time.

Entities are merged within a writer by canonical name (case-insensitive), so a pronoun
resolved to "Belgium" and the name "Belgium" are one entity. If its mentions were linked
to different knowledge-base entities, the most frequent link wins and the conflict is
reported. Mentions answered with "None of the candidates" are NIL: the entity keeps a
minted IRI unless another mention of it was linked.
"""
import collections
import datetime
import hashlib
import json
import re
from urllib.parse import quote

from rdflib import BNode, Graph, Literal, Namespace, URIRef
from rdflib.namespace import OWL, PROV, RDF, RDFS, XSD

NIF = Namespace("http://persistence.uni-leipzig.org/nlp2rdf/ontologies/nif-core#")
ITSRDF = Namespace("http://www.w3.org/2005/11/its/rdf#")
WD = Namespace("http://www.wikidata.org/entity/")
DBR = Namespace("http://dbpedia.org/resource/")
WIKI = "https://en.wikipedia.org/wiki/"
NONE_ANSWER = "None of the candidates"
ROLES = ("subject", "relation", "object")


# ---------------------------------------------------------------- linking answers

def parse_link_answer(text, candidates):
    """The linker's answer -> (shown ID | None for NIL, status), status one of
    "exact", "recovered" (one ID or None found inside other text), "unparseable"
    (no answer or several), "not_a_candidate" (an ID that was not shown)."""
    if not isinstance(text, str):
        return None, "unparseable"
    t, prev = text, None
    while t != prev:                 # wrappers in any order: think block, fences, quotes, "Answer:", "."
        prev = t
        t = re.sub(r"<think>\s*</think>", "", t).strip()
        t = re.sub(r"^```\w*\s*|\s*```$", "", t).strip()
        t = re.sub(r"^answer\s*:\s*", "", t, flags=re.I).strip().strip("\"'`").rstrip(".").strip()
    if t == NONE_ANSWER:
        return None, "exact"
    if t.isdigit():
        return (t, "exact") if t in candidates else (t, "not_a_candidate")
    found = set(re.findall(r"\d+", t)) & set(candidates)
    has_none = NONE_ANSWER.lower() in t.lower()
    if len(found) == 1 and not has_none:
        return found.pop(), "recovered"
    if has_none and not found:
        return None, "recovered"
    return None, "unparseable"


def resolve_link(row, answer_text):
    """A linking row (candidates.linking_prompts) and the linker's answer -> a link:
    {"status", "id", "source", "title", "qid"}; "id" is None for NIL or a failed answer."""
    shown, status = parse_link_answer(answer_text, row["candidates"])
    link = {"status": status, "answer": answer_text, "id": None, "source": None,
            "title": None, "qid": None}
    if shown is not None and status in ("exact", "recovered"):
        i = row["candidates"].index(shown)
        link.update(id=row["id_map"][shown],
                    source=(row.get("candidate_sources") or [row.get("source")] * len(row["candidates"]))[i],
                    title=(row.get("candidate_titles") or [None] * len(row["candidates"]))[i],
                    qid=(row.get("candidate_qids") or [None] * len(row["candidates"]))[i],
                    same_as=(row.get("candidate_same_as") or [[]] * len(row["candidates"]))[i])
    elif status in ("exact", "recovered"):
        link["status"] = "nil"
    return link


# ---------------------------------------------------------------- writer

def _slug(name):
    s = re.sub(r"[^\w\-.]+", "_", str(name).strip(), flags=re.UNICODE).strip("_")
    return s or "entity"


def _title_iri(prefix, title):
    return URIRef(prefix + quote(title.replace(" ", "_"), safe="_()',-.:!*;@&=+$"))


class KGWriter:
    def __init__(self, ontology, base="http://example.org/gokgc/", link_target="wikidata",
                 same_as=True, strict=False, extraction_model=None, linking_model=None,
                 run_id=None):
        if link_target not in ("wikidata", "dbpedia", "wikipedia"):
            raise ValueError("link_target must be wikidata, dbpedia or wikipedia")
        self.onto, self.base = ontology, base.rstrip("/") + "/"
        self.link_target, self.same_as, self.strict = link_target, same_as, strict
        self.EX = Namespace(self.base + "entity/")
        self.V = Namespace(self.base + "vocab#")
        self.kg, self.prov = Graph(), Graph()
        for g in (self.kg, self.prov):
            g.bind("wd", WD)
            g.bind("dbr", DBR)
            g.bind("ex", self.EX)
            g.bind("owl", OWL)
        for pfx, ns in getattr(ontology, "prefixes", {}).items():
            if pfx and pfx not in ("wd", "dbr", "ex", "owl"):
                self.kg.bind(pfx, Namespace(ns))
                self.prov.bind(pfx, Namespace(ns))
        self.prov.bind("nif", NIF)
        self.prov.bind("itsrdf", ITSRDF)
        self.prov.bind("prov", PROV)
        self.prov.bind("gokgc", self.V)
        started = datetime.datetime.now(datetime.timezone.utc).replace(microsecond=0)
        self.run = URIRef(self.base + "run/" + (run_id or started.strftime("%Y%m%dT%H%M%SZ")))
        self.prov.add((self.run, RDF.type, PROV.Activity))
        self.prov.add((self.run, PROV.startedAtTime, Literal(started.isoformat(), datatype=XSD.dateTime)))
        for pred, model in ((self.V.extractionModel, extraction_model), (self.V.linkingModel, linking_model)):
            if model:
                self.prov.add((self.run, pred, Literal(model)))
        for f in getattr(ontology, "files", []):
            self.prov.add((self.run, PROV.used, URIRef("file://" + quote(str(f)))))
        self._entities = {}          # casefolded name -> {"name", "types", "links", "mentions"}
        self._minted = {}            # slug -> name, to keep minted IRIs distinct
        self._docs = []              # (doc_id, text, triplets, links)
        self.report = collections.Counter()
        self.issues = []

    # ---- input

    def add_document(self, doc_id, text, triplets, links=None):
        """triplets: merged triplets with document spans (chunking.merge_triplets) or
        grounded triplets; links: {json.dumps(span): resolve_link(...)} for entity anchors."""
        links = links or {}
        self._docs.append((doc_id, text, triplets, links))
        for t in triplets:
            for side in ("subject", "object"):
                g = t.get(f"{side}_grounding") or {}
                if not self._is_entity(t, side):
                    continue
                e = self._entity(t.get(side))
                if e is None:
                    continue
                if t.get(f"{side}_type"):
                    e["types"].append(t[f"{side}_type"])
                spans = [m[f"{side}_span"] for m in t["mentions"]] if "mentions" in t else [g.get("span")]
                for span in spans:
                    if not span:
                        continue
                    e["mentions"].append((doc_id, span))
                    link = links.get(json.dumps(span))
                    if link and link.get("id"):
                        e["links"].append(link)
                    elif link:
                        e["nil_or_failed"] += 1

    def _is_entity(self, t, side):
        if side == "subject":
            return True
        g = t.get("object_grounding") or {}
        typ = str(t.get("object_type") or "")
        rel = self.onto.relation_name(t.get("relation")) if t.get("relation") else None
        return not (g.get("anchor_type") == "literal" or typ.startswith("xsd:")
                    or (rel and rel in self.onto.datatype_relations))

    def _entity(self, name):
        if not str(name or "").strip():
            return None
        key = " ".join(str(name).split()).casefold()
        return self._entities.setdefault(key, {"name": " ".join(str(name).split()), "types": [],
                                               "links": [], "mentions": [], "nil_or_failed": 0})

    # ---- IRIs

    def _kb_iris(self, link):
        """All IRIs a link gives, the preferred (by link_target) first."""
        cid, src, title, qid = link["id"], link.get("source"), link.get("title"), link.get("qid")
        iris = {}
        if src == "dictionary" and not str(cid).isdigit():
            iris["key"] = URIRef(cid) if re.match(r"^[a-z][\w+.-]*:", str(cid)) else \
                URIRef(self.base + "kb/" + quote(str(cid)))
        if re.fullmatch(r"Q\d+", str(cid)):
            qid = qid or cid
        if qid:
            iris["wikidata"] = WD[qid]
        if title and src in ("wikipedia", "dictionary") and str(cid).isdigit():
            iris["dbpedia"] = _title_iri(str(DBR), title)
            iris["wikipedia"] = _title_iri(WIKI, title)
        for n, iri in enumerate(link.get("same_as") or []):   # the KB entry's own sameAs IRIs
            kind = "wikidata" if "wikidata.org/" in iri else "dbpedia" if "dbpedia.org/resource/" in iri \
                else "wikipedia" if "wikipedia.org/" in iri else f"same_as_{n}"
            iris.setdefault(kind, URIRef(iri))
        order = ["key", self.link_target, "wikidata", "dbpedia", "wikipedia"]
        extra = [k for k in iris if k.startswith("same_as_")]
        return [iris[k] for k in dict.fromkeys(order + extra) if k in iris]

    def _entity_iri(self, e):
        if "iri" in e:
            return e["iri"]
        if e["links"]:
            votes = collections.Counter(l["id"] for l in e["links"])
            best, n = votes.most_common(1)[0]
            if len(votes) > 1:
                self.issues.append(f"entity {e['name']!r}: mentions linked to {dict(votes)}; kept {best}")
                self.report["link_conflicts"] += 1
            link = next(l for l in e["links"] if l["id"] == best)
            iris = self._kb_iris(link)
            if iris:
                e["iri"], e["same_as"] = iris[0], iris[1:]
                self.report["entities_linked"] += 1
                return e["iri"]
        slug = _slug(e["name"])
        base, k = slug, 1
        while self._minted.get(slug, e["name"]) != e["name"]:
            k += 1
            slug = f"{base}_{k}"
        self._minted[slug] = e["name"]
        e["iri"], e["same_as"] = self.EX[quote(slug, safe="_-.()")], []
        self.report["entities_minted"] += 1
        return e["iri"]

    # ---- output

    def _literal(self, value, typ):
        typ = str(typ or "")
        if typ.startswith("xsd:") and typ != "xsd:string":
            lit = Literal(str(value), datatype=XSD[typ[4:]])
            if getattr(lit, "ill_typed", False):
                self.report["ill_typed_literals"] += 1
                self.issues.append(f"literal {value!r} is not a valid {typ}; kept as written")
            return lit
        return Literal(str(value))

    def _domain_range_ok(self, rel, subj_type, obj_type):
        r = next((x for x in self.onto.schema["relations"] if x["name"] == rel), None)
        if r is None:
            return True
        fits = lambda t, allowed: (not allowed or t in allowed
                                   or bool(self.onto.ancestors(t) & set(allowed)))
        return fits(subj_type, r["domain"]) and (obj_type is None or fits(obj_type, r["range"]))

    def build(self):
        """Fill self.kg and self.prov from the added documents (once)."""
        if getattr(self, "_built", False):
            return self.kg, self.prov
        self._built = True
        kg, prov, V = self.kg, self.prov, self.V
        for e in self._entities.values():
            iri = self._entity_iri(e)
            kg.add((iri, RDFS.label, Literal(e["name"], lang="en")))
            for typ in dict.fromkeys(e["types"]):
                c = self.onto.class_name(typ)
                if c and c in self.onto.class_iri:
                    kg.add((iri, RDF.type, URIRef(self.onto.class_iri[c])))
                else:
                    self.report["unknown_types"] += 1
                    self.issues.append(f"type {typ!r} of {e['name']!r} not in the ontology; left out")
            if self.same_as:
                for other in e["same_as"]:
                    kg.add((iri, OWL.sameAs, other))

        for doc_id, text, triplets, links in self._docs:
            doc = URIRef(self.base + "doc/" + quote(str(doc_id), safe=""))
            ctx = URIRef(f"{doc}#char=0,{len(text)}")
            prov.add((ctx, RDF.type, NIF.Context))
            prov.add((ctx, RDF.type, NIF.OffsetBasedString))
            prov.add((ctx, NIF.isString, Literal(text)))
            prov.add((ctx, NIF.beginIndex, Literal(0, datatype=XSD.nonNegativeInteger)))
            prov.add((ctx, NIF.endIndex, Literal(len(text), datatype=XSD.nonNegativeInteger)))

            def text_span(span, sentence=False):
                """The document text at span [start, end], as an offset-based NIF string."""
                s, e_ = span
                n = URIRef(f"{doc}#char={s},{e_}")
                prov.add((n, RDF.type, NIF.OffsetBasedString))
                if sentence:                                   # exactly one sentence
                    prov.add((n, RDF.type, NIF.Sentence))
                prov.add((n, NIF.referenceContext, ctx))
                prov.add((n, NIF.anchorOf, Literal(text[s:e_])))
                prov.add((n, NIF.beginIndex, Literal(s, datatype=XSD.nonNegativeInteger)))
                prov.add((n, NIF.endIndex, Literal(e_, datatype=XSD.nonNegativeInteger)))
                return n

            def phrase(span, role_iri=None, typ=None):
                out = []
                for s, e_ in span or []:
                    p = URIRef(f"{doc}#char={s},{e_}")
                    prov.add((p, RDF.type, NIF.Phrase))
                    prov.add((p, RDF.type, NIF.OffsetBasedString))
                    prov.add((p, NIF.referenceContext, ctx))
                    prov.add((p, NIF.anchorOf, Literal(text[s:e_])))
                    prov.add((p, NIF.beginIndex, Literal(s, datatype=XSD.nonNegativeInteger)))
                    prov.add((p, NIF.endIndex, Literal(e_, datatype=XSD.nonNegativeInteger)))
                    if role_iri is not None:
                        prov.add((p, ITSRDF.taIdentRef, role_iri))
                    if typ is not None:
                        prov.add((p, ITSRDF.taClassRef, typ))
                    out.append(p)
                return out

            for t in triplets:
                rel = self.onto.relation_name(t.get("relation"))
                if rel is None:
                    self.report["skipped_unknown_relation"] += 1
                    self.issues.append(f"{doc_id}: relation {t.get('relation')!r} not in the ontology; "
                                       f"triple skipped")
                    continue
                s_ent = self._entity(t.get("subject"))
                if s_ent is None:
                    self.report["skipped_no_subject"] += 1
                    continue
                s_iri = self._entity_iri(s_ent)
                obj_is_entity = self._is_entity(t, "object")
                if obj_is_entity:
                    o_ent = self._entity(t.get("object"))
                    if o_ent is None:
                        self.report["skipped_no_object"] += 1
                        continue
                    o = self._entity_iri(o_ent)
                else:
                    o = self._literal(t.get("object"), t.get("object_type"))
                subj_type = self.onto.class_name(t.get("subject_type")) or t.get("subject_type")
                obj_type = (self.onto.class_name(t.get("object_type")) or t.get("object_type")) \
                    if obj_is_entity else None
                ok = self._domain_range_ok(rel, subj_type, obj_type)
                if not ok:
                    self.report["domain_range_violations"] += 1
                    self.issues.append(f"{doc_id}: ({t.get('subject')}, {rel}, {t.get('object')}) "
                                       f"{t.get('subject_type')} -> {t.get('object_type')} outside "
                                       f"the relation's domain or range" + ("; skipped" if self.strict else ""))
                    if self.strict:
                        continue
                p_iri = URIRef(self.onto.relation_iri[rel])
                kg.add((s_iri, p_iri, o))
                self.report["triples"] += 1

                st = URIRef(self.base + "statement/" + hashlib.sha1(
                    f"{s_iri}|{p_iri}|{o.n3()}".encode()).hexdigest()[:16])
                prov.add((st, RDF.type, RDF.Statement))
                prov.add((st, RDF.subject, s_iri))
                prov.add((st, RDF.predicate, p_iri))
                prov.add((st, RDF.object, o))
                prov.add((st, PROV.wasGeneratedBy, self.run))
                mentions = t.get("mentions") or [{f"{r}_span": (t.get(f"{r}_grounding") or {}).get("span")
                                                  for r in ROLES}]
                for k, m in enumerate(mentions):
                    ev = URIRef(f"{st}/evidence/{quote(str(doc_id), safe='')}/{k + 1}")
                    prov.add((st, PROV.wasDerivedFrom, ev))
                    prov.add((ev, RDF.type, PROV.Entity))
                    prov.add((ev, PROV.wasDerivedFrom, ctx))
                    if m.get("sentence_span"):                     # the text the triple was read from
                        sent = text_span(m["sentence_span"], sentence=m.get("sentences") == 1)
                        prov.add((ev, V.sentence, sent))
                        prov.add((ev, PROV.wasDerivedFrom, sent))
                        self.report["evidence_with_sentence"] += 1
                    if m.get("window_span"):                       # the window the model was given
                        prov.add((ev, V.window, text_span(m["window_span"])))
                    s_cls = self.onto.class_iri.get(self.onto.class_name(t.get("subject_type")) or "")
                    for p in phrase(m.get("subject_span"), s_iri, URIRef(s_cls) if s_cls else None):
                        prov.add((ev, V.subjectAnchor, p))
                    for p in phrase(m.get("relation_span")):
                        prov.add((ev, V.relationAnchor, p))
                    o_cls = self.onto.class_iri.get(self.onto.class_name(t.get("object_type")) or "") \
                        if obj_is_entity else None
                    for p in phrase(m.get("object_span"), o if obj_is_entity else None,
                                    URIRef(o_cls) if o_cls else None):
                        prov.add((ev, V.objectAnchor, p))
        return self.kg, self.prov

    def serialize(self, kg_path, prov_path=None, fmt="turtle"):
        self.build()
        self.kg.serialize(kg_path, format=fmt)
        if prov_path:
            self.prov.serialize(prov_path, format=fmt)
        return dict(self.report)
