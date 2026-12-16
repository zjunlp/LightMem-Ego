"""Immutable document features and a postings-based BM25 scorer."""
import math
import re
from collections import Counter, defaultdict
from functools import lru_cache
from threading import Lock
from weakref import WeakKeyDictionary

from harnesses.em2mem_online.retrieval.evidence_content import TOKEN_ALIASES, query_terms

BM25_STOPWORDS = {
    "a",
    "an",
    "and",
    "answer",
    "are",
    "around",
    "as",
    "at",
    "be",
    "but",
    "by",
    "can",
    "context",
    "could",
    "did",
    "do",
    "does",
    "access",
    "for",
    "forget",
    "from",
    "has",
    "have",
    "i",
    "in",
    "is",
    "it",
    "me",
    "my",
    "of",
    "once",
    "on",
    "or",
    "place",
    "placed",
    "previous",
    "put",
    "query",
    "range",
    "remember",
    "tell",
    "that",
    "the",
    "there",
    "this",
    "time",
    "to",
    "used",
    "using",
    "was",
    "were",
    "what",
    "when",
    "where",
    "which",
    "who",
    "you",
}


def _token_sequence(text: str) -> list[str]:
    text = (text or "").lower()
    tokens = re.findall(r"[a-z0-9_]+", text)
    chinese = [ch for ch in text if "\u4e00" <= ch <= "\u9fff"]
    tokens.extend(chinese)
    tokens.extend("".join(chinese[i : i + 2]) for i in range(max(0, len(chinese) - 1)))
    return [token for token in tokens if token.strip()]


def _bm25_terms(text: str, *, expand_aliases: bool = False) -> list[str]:
    terms: list[str] = []
    seen_aliases: set[str] = set()
    for token in _token_sequence(text):
        if token in BM25_STOPWORDS or token.isdigit():
            continue
        if expand_aliases and token in TOKEN_ALIASES:
            for alias in sorted(TOKEN_ALIASES[token]):
                if alias not in seen_aliases:
                    terms.append(alias)
                    seen_aliases.add(alias)
            continue
        if len(token) > 1:
            terms.append(token)
    if expand_aliases:
        for token in sorted(query_terms(text)):
            if token in TOKEN_ALIASES and token not in seen_aliases:
                terms.append(token)
                seen_aliases.add(token)
    return terms


def _retrieval_query_text(question: str) -> str:
    text = str(question or "")
    if "answer:" in text.lower():
        text = re.split(r"answer:\s*", text, maxsplit=1, flags=re.IGNORECASE)[-1]
    text = re.sub(r"\b\d+(?:\.\d+)?\s*-\s*\d+(?:\.\d+)?s\b", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"\b\d+(?:\.\d+)?s\b", " ", text, flags=re.IGNORECASE)
    return text.strip()


@lru_cache(maxsize=2048)
def _document(text):
    counts = Counter(_bm25_terms(text))
    return counts, frozenset(query_terms(text))


# Share the index only for a full snapshot. Time-filtered subsets have their
# own document frequencies. Eviction of the snapshot releases this entry too.
_INDEXES = WeakKeyDictionary()
_INDEX_LOCK = Lock()


class LexicalIndex:
    @classmethod
    def for_events(cls, events, snapshot):
        if snapshot is None or events is not snapshot.rows:
            return cls(events)
        with _INDEX_LOCK:
            cached = _INDEXES.get(snapshot)
        if cached is not None:
            return cached
        index = cls(events)
        with _INDEX_LOCK:
            return _INDEXES.setdefault(snapshot, index)

    def __init__(self, events):
        self.postings = defaultdict(list)
        self.terms = []
        self.lengths = []
        for i, event in enumerate(events):
            text = " ".join(str(event.get(key, "")) for key in (
                "retrieval_text", "event_caption_refined", "transcript", "event_caption_fast",
                "event_caption_placeholder", "boundary_reason",
            ))
            counts, terms = _document(text) if len(text) <= 8192 else _document.__wrapped__(text)
            self.terms.append(terms)
            self.lengths.append(sum(counts.values()))
            for term, count in counts.items():
                self.postings[term].append((i, count))
        self.avg_len = sum(self.lengths) / max(len(self.lengths), 1)

    def scores(self, question):
        query = _retrieval_query_text(question)
        terms = query_terms(query)
        overlap = [len(terms & doc) / max(len(terms), 1) for doc in self.terms]
        size = len(self.lengths)
        scores = [0.0] * size
        if not self.avg_len:
            return scores, overlap
        k1, b = 1.5, 0.75
        for term in dict.fromkeys(_bm25_terms(query, expand_aliases=True)):
            postings = self.postings.get(term, ())
            df = len(postings)
            if not df:
                continue
            idf = math.log(1.0 + (size - df + 0.5) / (df + 0.5))
            for i, frequency in postings:
                denominator = frequency + k1 * (1.0 - b + b * self.lengths[i] / self.avg_len)
                scores[i] += idf * (frequency * (k1 + 1.0)) / denominator
        peak = max(scores, default=0)
        if peak:
            scores = [round(score / peak, 6) for score in scores]
        return scores, overlap
