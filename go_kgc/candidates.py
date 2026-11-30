"""Candidate generation and linking prompts for predicted entity mentions.

Only anchors of type "entity" are linked (prompts.entity_mentions); literal anchors
never get a linking prompt.

Sources (all with the same interface: prefetch, ranked, describe, save):

    WikipediaSource(search_cache, description_cache)   Wikipedia full-text search, as in
        generate_wikipedia_candidates.py, and descriptions as in
        generate_wp_cand_descriptions.py; both caches in those scripts' formats, so the
        existing caches can be reused. Candidate ID: the page ID.
    WikidataSource(cache)       Wikidata name search (wbsearchentities: labels and
        aliases). Candidate ID: the QID; description: the label and Wikidata description.
    CombinedSource([wikipedia, wikidata])   the first source's candidates, then the
        second's that are not already there (same Wikidata ID); for items without an
        English article.
    DictionarySource(path)      BM25 over a knowledge base of entities (docs/local_kb.md):
        JSON {id: {"title", "short_description", "long_description", "sameAs": [IRI, ...],
        "is_disambiguation", "aliases"}}, or JSONL with an "id" and the same keys. The
        earlier keys (wikipedia_title, wikipedia_summary, wikidata_id, disambiguation; also
        label/name, description, summary/abstract) are read as well. A Wikidata IRI in
        sameAs gives the entity's QID; all sameAs IRIs go into the graph as owl:sameAs.

    gen = CandidateGenerator(WikipediaSource(".../search_cache_mention.json",
                                             ".../cand_descriptions_wp.json"))
    rows = linking_prompts("doc1", text, grounded_triplets, gen, shuffle=True)
    answer -> rows[i]["id_map"][answer]      # shown ID -> page ID / QID / dictionary key
    gen.save()

The prompt asks for an ID "copied exactly from the list (digits only)", as in training.
So the shown ID is numeric: a page ID as it is, a QID without its "Q", any other key a
stable number. For WikipediaSource the shown ID is the page ID, and the prompts are
identical to compile_linking_prompts.py's.
"""
import json
import os
import random
import re
import time
import unicodedata
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

from .prompts import entity_mentions, format_candidates, linking_messages, mention_id

USER_AGENT = "GO-KGC/1.0 (contact: your_email@example.com)"   # set a real contact
WIKIPEDIA_API = "https://{lang}.wikipedia.org/w/api.php"
WIKIDATA_API = "https://www.wikidata.org/w/api.php"
DESC_BATCH = 20             # API maximum for intro extracts per request


# ---------------------------------------------------------------- helpers

def _http_get(url, params, user_agent, timeout=30):
    import requests
    r = requests.get(url, params=params, headers={"User-Agent": user_agent}, timeout=timeout)
    if r.status_code == 429:
        raise RuntimeError("rate limited")
    r.raise_for_status()
    data = r.json()
    if "error" in data:
        raise ValueError(data["error"].get("info"))
    return data


def _load(path):
    if path and os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return {}


def _is_kb_format(descs):
    """True for the KB format (title, long_description, sameAs, is_disambiguation)."""
    d = next((v for v in descs.values() if v), None)
    return bool(d) and "wikipedia_title" not in d and any(k in d for k in ("title", "long_description", "sameAs"))


def from_kb_entry(d):
    """A KB-format entry -> the description cache's format (generate_wp_cand_descriptions.py)."""
    same_as = d.get("sameAs") or []
    same_as = [same_as] if isinstance(same_as, str) else list(same_as)
    qid = d.get("wikidata_id") or next((m.group(1) for m in map(WIKIDATA_IRI.search, same_as) if m), None)
    return {"wikipedia_title": d.get("title", ""), "short_description": d.get("short_description", ""),
            "wikipedia_summary": d.get("long_description", ""), "wikidata_id": qid,
            "disambiguation": bool(d.get("is_disambiguation", d.get("disambiguation")))}


def to_kb_entry(pid, d):
    """The description cache's format -> a KB-format entry (as kb/entities.json in the dataset)."""
    same_as = [f"https://en.wikipedia.org/?curid={pid}"] if str(pid).isdigit() else []
    if d.get("wikidata_id"):
        same_as.append(f"http://www.wikidata.org/entity/{d['wikidata_id']}")
    return {"title": d.get("wikipedia_title", ""), "short_description": d.get("short_description", ""),
            "long_description": d.get("wikipedia_summary", ""), "sameAs": same_as,
            "is_disambiguation": bool(d.get("disambiguation"))}


def _save(obj, path):
    if not path:
        return
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    path = str(path)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False)
    os.replace(tmp, path)


def _clean(queries):
    return sorted({(q or "").strip() for q in queries} - {""})


# ---------------------------------------------------------------- Wikipedia

def search_wikipedia(query, limit=50, fuzzy=False, lang="en", tries=4, user_agent=USER_AGENT):
    """Full-text search, as in generate_wikipedia_candidates.py. A ranked list of
    {"pageid", "title", "wikidata_id", "disambiguation"}; [] for a query the API
    rejects; None if every attempt failed (not cached, so a later run retries)."""
    params = {"action": "query", "generator": "search",
              "gsrsearch": f"{query}~" if fuzzy else query, "gsrlimit": limit,
              "gsrnamespace": 0, "prop": "pageprops", "ppprop": "wikibase_item|disambiguation",
              "format": "json", "formatversion": 2}
    for attempt in range(tries):
        try:
            data = _http_get(WIKIPEDIA_API.format(lang=lang), params, user_agent)
            pages = sorted(data.get("query", {}).get("pages", []), key=lambda p: p.get("index", 0))
            return [{"pageid": p["pageid"], "title": p["title"],
                     "wikidata_id": p.get("pageprops", {}).get("wikibase_item"),
                     "disambiguation": "disambiguation" in p.get("pageprops", {})}
                    for p in pages if "pageid" in p]
        except ValueError:
            return []
        except Exception:
            time.sleep(3 * (attempt + 1))
    return None


def fetch_descriptions(page_ids, lang="en", tries=4, user_agent=USER_AGENT):
    """Descriptions of up to 20 pages, as in generate_wp_cand_descriptions.py:
    {page_id: {...} or None for a missing page}, or None if every attempt failed."""
    base = {"action": "query", "pageids": "|".join(map(str, page_ids)),
            "prop": "extracts|pageprops|description", "exintro": 1, "explaintext": 1,
            "exlimit": "max", "ppprop": "wikibase_item|disambiguation",
            "format": "json", "formatversion": 2}
    for attempt in range(tries):
        try:
            pages, cont = {}, {}
            while True:
                data = _http_get(WIKIPEDIA_API.format(lang=lang), {**base, **cont}, user_agent)
                for p in data.get("query", {}).get("pages", []):
                    merged = pages.setdefault(str(p.get("pageid", "")), {})
                    for k, v in p.items():
                        if k == "pageprops":
                            merged.setdefault("pageprops", {}).update(v)
                        elif v not in (None, ""):
                            merged[k] = v
                if "continue" not in data:
                    break
                cont = data["continue"]
            out = {}
            for pid in map(str, page_ids):
                p = pages.get(pid)
                if not p or p.get("missing"):
                    out[pid] = None
                    continue
                props = p.get("pageprops", {})
                out[pid] = {"wikipedia_title": p.get("title", ""),
                            "wikipedia_summary": p.get("extract", ""),
                            "short_description": p.get("description", ""),
                            "wikidata_id": props.get("wikibase_item"),
                            "disambiguation": "disambiguation" in props}
            return out
        except Exception:
            time.sleep(5 * (attempt + 1))
    return None


class WikipediaSource:
    name = "wikipedia"

    def __init__(self, search_cache=None, description_cache=None, num_candidates=50, fuzzy=False,
                 lang="en", offline=False, workers=4, user_agent=USER_AGENT):
        self.search_path, self.desc_path = search_cache, description_cache
        self.cache = {q: c for q, c in _load(search_cache).items()
                      if c.get("limit", 0) >= num_candidates}     # as the batch script does
        descs = _load(description_cache)
        # The description cache may also be a KB file (kb/entities.json in the dataset);
        # it is read as the cache and written back in its own format.
        self.kb_format = _is_kb_format(descs)
        self._kb_entries = descs if self.kb_format else {}
        self.descs = {k: from_kb_entry(v) for k, v in descs.items()} if self.kb_format else descs
        self.num_candidates, self.fuzzy, self.lang = num_candidates, fuzzy, lang
        self.offline, self.workers, self.user_agent = offline, workers, user_agent
        self.stats = Counter()

    def prefetch(self, queries):
        queries = _clean(queries)
        todo = [q for q in queries if q not in self.cache]
        self.stats["queries_cached"] += len(queries) - len(todo)
        if todo and self.offline:
            self.stats["queries_missing_offline"] += len(todo)
        elif todo:
            search = lambda q: search_wikipedia(q, self.num_candidates, self.fuzzy, self.lang,
                                                user_agent=self.user_agent)
            with ThreadPoolExecutor(max_workers=self.workers) as ex:
                for q, res in zip(todo, ex.map(search, todo)):
                    if res is None:
                        self.stats["queries_failed"] += 1
                    else:
                        self.cache[q] = {"limit": self.num_candidates, "candidates": res}
                        self.stats["queries_searched"] += 1
        pids = {pid for q in queries for pid in self.ranked(q)}
        missing = sorted(pids - set(self.descs), key=int)
        if missing and self.offline:
            self.stats["pages_missing_offline"] += len(missing)
        elif missing:
            for i in range(0, len(missing), DESC_BATCH):
                res = fetch_descriptions(missing[i:i + DESC_BATCH], self.lang, user_agent=self.user_agent)
                if res:
                    self.descs.update(res)
                    self.stats["pages_fetched"] += len(res)
                else:
                    self.stats["pages_failed"] += len(missing[i:i + DESC_BATCH])
                time.sleep(0.1)

    def ranked(self, query):
        return [str(c["pageid"]) for c in self.cache.get(query.strip(), {}).get("candidates", [])
                ][:self.num_candidates]

    def describe(self, cid):
        return self.descs.get(str(cid))

    def save(self):
        _save(self.cache, self.search_path)
        if self.kb_format:
            _save({**{k: to_kb_entry(k, v) for k, v in self.descs.items()}, **self._kb_entries},
                  self.desc_path)
        else:
            _save(self.descs, self.desc_path)


# ---------------------------------------------------------------- Wikidata

DISAMBIGUATION_DESCRIPTIONS = {"wikimedia disambiguation page", "wikipedia disambiguation page"}


def search_wikidata(query, limit=50, lang="en", tries=4, user_agent=USER_AGENT):
    """Wikidata name search (labels and aliases). A ranked list of {"qid", "label",
    "description"}; [] for a rejected query; None if every attempt failed."""
    params = {"action": "wbsearchentities", "search": query, "language": lang, "uselang": lang,
              "type": "item", "limit": min(limit, 50), "format": "json"}
    for attempt in range(tries):
        try:
            data = _http_get(WIKIDATA_API, params, user_agent)
            return [{"qid": h["id"], "label": h.get("label") or h.get("match", {}).get("text", ""),
                     "description": h.get("description", "")} for h in data.get("search", [])]
        except ValueError:
            return []
        except Exception:
            time.sleep(3 * (attempt + 1))
    return None


class WikidataSource:
    """Cache format: {query: {"limit", "candidates": [{"qid", "label", "description"}]}}."""
    name = "wikidata"

    def __init__(self, cache=None, num_candidates=50, lang="en", offline=False, workers=4,
                 user_agent=USER_AGENT):
        self.path = cache
        self.cache = {q: c for q, c in _load(cache).items() if c.get("limit", 0) >= min(num_candidates, 50)}
        self.num_candidates, self.lang = num_candidates, lang
        self.offline, self.workers, self.user_agent = offline, workers, user_agent
        self.stats = Counter()
        self._by_qid = {}

    def prefetch(self, queries):
        queries = _clean(queries)
        todo = [q for q in queries if q not in self.cache]
        self.stats["queries_cached"] += len(queries) - len(todo)
        if todo and self.offline:
            self.stats["queries_missing_offline"] += len(todo)
        elif todo:
            search = lambda q: search_wikidata(q, self.num_candidates, self.lang, user_agent=self.user_agent)
            with ThreadPoolExecutor(max_workers=self.workers) as ex:
                for q, res in zip(todo, ex.map(search, todo)):
                    if res is None:
                        self.stats["queries_failed"] += 1
                    else:
                        self.cache[q] = {"limit": min(self.num_candidates, 50), "candidates": res}
                        self.stats["queries_searched"] += 1

    def ranked(self, query):
        hits = self.cache.get(query.strip(), {}).get("candidates", [])[:self.num_candidates]
        for h in hits:
            self._by_qid.setdefault(h["qid"], h)
        return [h["qid"] for h in hits]

    def describe(self, cid):
        h = self._by_qid.get(cid)
        if h is None:
            return None
        return {"wikipedia_title": h["label"], "short_description": h["description"],
                "wikipedia_summary": "", "wikidata_id": h["qid"],
                "disambiguation": h["description"].strip().lower() in DISAMBIGUATION_DESCRIPTIONS}

    def save(self):
        _save(self.cache, self.path)


class CombinedSource:
    """Candidates of the first source, then those of the next ones that are new: an item
    whose Wikidata ID is already among the earlier candidates is not added twice."""
    name = "combined"

    def __init__(self, sources):
        self.sources = list(sources)
        self._owner = {}

    @property
    def stats(self):
        return {s.name: dict(s.stats) for s in self.sources}

    def prefetch(self, queries):
        queries = _clean(queries)
        for s in self.sources:
            s.prefetch(queries)

    def ranked(self, query):
        out, seen_qids = [], set()
        for s in self.sources:
            for cid in s.ranked(query):
                d = s.describe(cid)
                qid = (d or {}).get("wikidata_id")
                if qid and qid in seen_qids:
                    continue
                if qid:
                    seen_qids.add(qid)
                self._owner.setdefault(cid, s)
                out.append(cid)
        return out

    def describe(self, cid):
        s = self._owner.get(cid)
        return s.describe(cid) if s else None

    def save(self):
        for s in self.sources:
            s.save()


# ---------------------------------------------------------------- dictionary + BM25

def _tokens(text):
    text = unicodedata.normalize("NFKD", str(text or "")).encode("ascii", "ignore").decode().lower()
    return re.findall(r"[a-z0-9]+", text)


def _base_title(title):
    """'Labour Party (UK)' -> 'labour party'."""
    return " ".join(_tokens(re.sub(r"\s*\([^)]*\)\s*$", "", title or "")))


WIKIDATA_IRI = re.compile(r"wikidata\.org/(?:entity|wiki)/(Q\d+)$")


class DictionarySource:
    """BM25 over a candidate dictionary, with bm25s (Lucene's BM25: k1 1.2, b 0.75).

    Two fields are indexed separately: the title with its aliases, and the text (short
    description and the start of the summary). A query's score for an entry is
    title_weight x BM25(title) + BM25(text). An entry whose title without its qualifier
    equals the query ("Labour Party (UK)" for "Labour Party"), or one of whose aliases
    does, ranks before all others, as Wikipedia search tends to rank an exact title
    first. Tokens: lowercase ASCII letters and digits, accents removed; no stemming and
    no stopwords. Ties are broken by entry ID, so rankings are deterministic."""
    name = "dictionary"
    FIELDS = {"title": ("title", "wikipedia_title", "label", "name"),
              "short": ("short_description", "description"),
              "summary": ("long_description", "wikipedia_summary", "summary", "abstract", "comment")}

    def __init__(self, path, num_candidates=50, title_weight=3.0, summary_chars=300, k1=1.2, b=0.75):
        try:
            import bm25s
        except ImportError:
            raise SystemExit("--kb dictionary needs the bm25s package: pip install bm25s")
        import numpy as np
        self._np = np
        self.path, self.num_candidates, self.title_weight = str(path), num_candidates, title_weight
        self.entries = self._read(self.path)
        self.ids = sorted(self.entries)
        titles, texts = [], []
        self._exact = defaultdict(list)
        for i, cid in enumerate(self.ids):
            e = self.entries[cid]
            aliases = e.get("aliases") or []
            titles.append(_tokens(" ".join([e["wikipedia_title"], *aliases])))
            texts.append(_tokens(e["short_description"] + " " + e["wikipedia_summary"][:summary_chars]))
            for name in [e["wikipedia_title"], *aliases]:
                self._exact[_base_title(name)].append(i)
        self.title_index = bm25s.BM25(k1=k1, b=b, method="lucene")
        self.title_index.index(titles, show_progress=False)
        self.text_index = bm25s.BM25(k1=k1, b=b, method="lucene")
        self.text_index.index(texts, show_progress=False)
        self.settings = {"library": f"bm25s {bm25s.__version__}", "method": "lucene", "k1": k1, "b": b,
                         "title_weight": title_weight, "summary_chars": summary_chars}
        self.stats = Counter(entries=len(self.ids))
        self._ranked = {}

    def _read(self, path):
        def norm(cid, d):
            pick = lambda key: next((d[k] for k in self.FIELDS[key] if d.get(k)), "")
            same_as = d.get("sameAs") or []
            same_as = [same_as] if isinstance(same_as, str) else list(same_as)
            qid = d.get("wikidata_id") or next((m.group(1) for m in map(WIKIDATA_IRI.search, same_as) if m), None)
            return {"wikipedia_title": pick("title") or str(cid), "short_description": pick("short"),
                    "wikipedia_summary": pick("summary"), "wikidata_id": qid,
                    "disambiguation": bool(d.get("is_disambiguation", d.get("disambiguation"))),
                    "aliases": d.get("aliases") or [], "same_as": same_as}
        with open(path, encoding="utf-8") as f:
            first = f.read(1)
            f.seek(0)
            if first == "{" and not path.endswith(".jsonl"):
                raw = json.load(f)
                return {str(k): norm(k, v) for k, v in raw.items() if v}
            out = {}
            for line in f:
                if line.strip():
                    d = json.loads(line)
                    out[str(d["id"])] = norm(d["id"], d)
            return out

    def prefetch(self, queries):
        for q in _clean(queries):
            self.ranked(q)

    def ranked(self, query):
        q = query.strip()
        if q not in self._ranked:
            np = self._np
            toks = _tokens(q)
            if not toks:                                   # bm25s needs at least one token
                self._ranked[q] = []
                self.stats["queries_without_hits"] += 1
                return []
            score = self.title_weight * self.title_index.get_scores(toks) + self.text_index.get_scores(toks)
            exact = self._exact.get(" ".join(toks), [])
            if exact:                                      # exact titles before every other entry
                score[exact] += float(score.max()) + 1.0
            hits = np.flatnonzero(score > 0)
            order = hits[np.argsort(-score[hits], kind="stable")]   # ties: entry ID order
            self._ranked[q] = [self.ids[i] for i in order[:self.num_candidates]]
            self.stats["queries"] += 1
            self.stats["queries_without_hits"] += not len(hits)
        return self._ranked[q]

    def describe(self, cid):
        e = self.entries.get(str(cid))
        return {k: v for k, v in e.items() if k != "aliases"} if e else None

    def save(self):
        pass


# ---------------------------------------------------------------- generator + prompts

class CandidateGenerator:
    """Selection as in compile_linking_prompts.py: the ranked candidates, without
    pages that no longer exist and (unless kept) disambiguation pages, cut to top_k."""

    def __init__(self, source, top_k=10, desc_chars=300, keep_disambiguation=False):
        self.source, self.top_k, self.desc_chars = source, top_k, desc_chars
        self.keep_disambiguation = keep_disambiguation

    def prefetch(self, queries):
        self.source.prefetch(queries)

    def candidates(self, query):
        """[(candidate ID, description), ...], at most top_k."""
        out = []
        for cid in self.source.ranked(query or ""):
            d = self.source.describe(cid)
            if d is None or (d.get("disambiguation") and not self.keep_disambiguation):
                continue
            out.append((cid, d))
            if len(out) == self.top_k:
                break
        return out

    def save(self):
        self.source.save()


def display_ids(ids):
    """Numeric IDs to show in the prompt, unique within one list: digits as they are,
    a QID without the Q, other keys a stable number derived from the key."""
    out, used = [], set()
    for cid in ids:
        s = str(cid)
        if s.isdigit():
            d = s
        elif re.fullmatch(r"Q\d+", s):
            d = s[1:]
        else:
            d = str(int.from_bytes(s.encode("utf-8"), "big") % 10 ** 8)
        while d in used:                 # rare: make it unique within the list
            d = str(int(d) + 1)
        used.add(d)
        out.append(d)
    return out


def _source_of(source, cid):
    """Name of the source a candidate came from (for CombinedSource, the one that gave it)."""
    owner = getattr(source, "_owner", {}).get(cid)
    return getattr(owner or source, "name", "unknown")


def linking_prompts(index, text, triplets, generator, shuffle=False, seed=13):
    """One linking prompt per entity mention of the grounded `triplets` of `text` (spans
    in `text` offsets). Only anchors of type "entity" are linked. Each row: index,
    mention_id, span, anchor_text, mention, entity_type, candidates (shown IDs),
    id_map (shown ID -> candidate ID), candidate_ids, candidate_qids, messages. With
    shuffle=True the candidates are shuffled exactly as
    compile_linking_prompts.py --shuffle-candidates --seed `seed`."""
    mentions = entity_mentions(triplets)
    generator.prefetch(m["mention"] for m in mentions)
    rows = []
    for m in mentions:
        cands = generator.candidates(m["mention"])
        if shuffle:
            rng = random.Random(f"{seed}|{index}|{json.dumps(m['span'])}")
            order = list(range(len(cands)))
            rng.shuffle(order)
            cands = [cands[i] for i in order]
        ids = [c for c, _ in cands]
        shown = display_ids(ids)
        descs = {s: d for s, (_, d) in zip(shown, cands)}
        block = format_candidates(shown, descs, generator.desc_chars)
        rows.append({"index": index, "mention_id": mention_id(index, m["span"]), **m,
                     "source": getattr(generator.source, "name", "unknown"),
                     "candidates": shown, "id_map": dict(zip(shown, ids)), "candidate_ids": ids,
                     "candidate_qids": [d.get("wikidata_id") for _, d in cands],
                     "candidate_titles": [d.get("wikipedia_title") for _, d in cands],
                     "candidate_same_as": [d.get("same_as") or [] for _, d in cands],
                     "candidate_sources": [_source_of(generator.source, c) for c in ids],
                     "messages": linking_messages(text, m["span"], m["anchor_text"], m["mention"],
                                                  m["entity_type"], block)})
    return rows