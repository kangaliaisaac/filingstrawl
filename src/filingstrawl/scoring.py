"""The retrieval eval's scoring (spec section 8): labelled quotes, holds, metrics.

Labels are quotes, not chunk ids, so they survive a change of chunker. A quote is
found in the canonical text of its document, which gives it a span; a chunk holds
the quote when it covers enough of that span.
"""

import json
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from filingstrawl.dedup import analyse, same_passage

HOLD_CHARACTERS = (
    40  # deliberate: a split long quote still counts for a chunk with this much
)
UNANSWERABLE = "unanswerable"


class QuoteError(ValueError):
    """A label that cannot be trusted: its quote is not found exactly once."""


@dataclass(frozen=True)
class Evidence:
    quote: str
    accession: str
    document: str


@dataclass(frozen=True)
class Question:
    id: str
    text: str
    category: str
    split: str
    evidence: tuple[Evidence, ...]
    filters: Mapping[str, Any]


@dataclass(frozen=True)
class Span:
    """Where a quote sits in its document's canonical text."""

    accession: str
    document: str
    start: int
    end: int


@dataclass(frozen=True)
class Shown:
    """A hit as the reader sees it: the passage text and the span its citation gives."""

    accession: str
    document: str
    text: str
    start: int
    end: int
    fingerprint: str
    group: int  # the group of near-duplicates the passage belongs to (spec section 6)


@dataclass(frozen=True)
class Metrics:
    recall_5: float
    recall_10: float
    precision_5: float
    mrr: float
    citation_correctness: float
    duplicate_rate_10: float  # share of the top 10 that duplicate a higher hit


@dataclass(frozen=True)
class QuestionScore:
    id: str
    category: str
    split: str
    metrics: Metrics


def load_questions(path: Path) -> list[Question]:
    questions = []
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        evidence = tuple(Evidence(**e) for e in row["evidence"])
        questions.append(
            Question(
                row["id"],
                row["question"],
                row["category"],
                row["split"],
                evidence,
                row.get("filters") or {},
            )
        )
    return questions


def normalise(text: str) -> tuple[str, list[int]]:
    """The case-folded, whitespace-collapsed form of `text` (as a fingerprint sees it),
    and for each of its characters the index of the original character it came from.

    A fold can change length ("ß" becomes "ss"), so the map is per character.
    """
    chars: list[str] = []
    origin: list[int] = []
    gap: int | None = None  # where the pending whitespace started
    for index, char in enumerate(text):
        if char.isspace():
            if chars and gap is None:
                gap = index
            continue
        if gap is not None:
            chars.append(" ")
            origin.append(gap)
            gap = None
        for folded in char.casefold():
            chars.append(folded)
            origin.append(index)
    return "".join(chars), origin


def locate_quote(text: str, quote: str) -> tuple[int, int]:
    """The span of `quote` in `text`, which must hold it exactly once."""
    haystack, origin = normalise(text)
    needle = normalise(quote)[0]
    if not needle:
        msg = "a quote with no text cannot label anything"
        raise QuoteError(msg)
    starts = []
    position = haystack.find(needle)
    while position >= 0:
        starts.append(position)
        position = haystack.find(needle, position + 1)
    if len(starts) != 1:
        msg = f"the quote {quote[:50]!r} is found {len(starts)} times, not once"
        raise QuoteError(msg)
    first = starts[0]
    return origin[first], origin[first + len(needle) - 1] + 1


def locate_evidence(
    question: Question, texts: Mapping[tuple[str, str], str]
) -> list[Span]:
    """The spans of a question's quotes; any that is not found exactly once fails."""
    spans = []
    for item in question.evidence:
        text = texts.get((item.accession, item.document))
        if text is None:
            msg = (
                f"{question.id}: {item.accession} {item.document} is not in the corpus"
            )
            raise QuoteError(msg)
        try:
            start, end = locate_quote(text, item.quote)
        except QuoteError as error:
            raise QuoteError(f"{question.id}: {error}") from error
        spans.append(Span(item.accession, item.document, start, end))
    return spans


def holds(shown: Shown, span: Span) -> bool:
    """Whether the passage covers at least half the quote or HOLD_CHARACTERS of it."""
    if (shown.accession, shown.document) != (span.accession, span.document):
        return False
    overlap = min(shown.end, span.end) - max(shown.start, span.start)
    return 2 * overlap >= span.end - span.start or overlap >= HOLD_CHARACTERS


Carriers = Mapping[Span, Sequence[tuple[int, str]]]


def carriers_of(
    spans: Sequence[Span],
    chunks: Sequence[Shown],
    texts: Mapping[tuple[str, str], str],
) -> Carriers:
    """For each quote, the groups of the chunks that hold it and the part of the quote
    each one covers (in the folded form of `normalise`)."""
    found: dict[Span, list[tuple[int, str]]] = {}
    for span in spans:
        text = texts[(span.accession, span.document)]
        for chunk in chunks:
            if holds(chunk, span):
                part = text[max(chunk.start, span.start) : min(chunk.end, span.end)]
                item = (chunk.group, normalise(part)[0])
                found.setdefault(span, [])
                if item not in found[span]:
                    found[span].append(item)
    return found


def covers(hit: Shown, span: Span, carriers: Carriers) -> bool:
    """Whether the hit holds the quote: itself or, for a chunk of another document,
    by being in the group of a chunk that holds it and containing the part it covers."""
    if holds(hit, span):
        return True
    if (hit.accession, hit.document) == (span.accession, span.document):
        return False
    text = normalise(hit.text)[0]
    return any(
        hit.group == group and part in text for group, part in carriers.get(span, ())
    )


def _share(count: int, total: int) -> float:
    return count / total if total else 0.0


def _recall(top: Sequence[Shown], spans: Sequence[Span], carriers: Carriers) -> float:
    held = sum(any(covers(s, span, carriers) for s in top) for span in spans)
    return _share(held, len(spans))


def score_question(
    spans: Sequence[Span],
    hits: Sequence[Shown],
    texts: Mapping[tuple[str, str], str],
    carriers: Carriers | None = None,
) -> Metrics:
    """The metrics of one answerable question; `hits` are in rank order."""
    carriers = carriers or {}
    relevant = [any(covers(hit, span, carriers) for span in spans) for hit in hits]
    first = next((rank for rank, ok in enumerate(relevant, start=1) if ok), None)
    top_five, top_ten = hits[:5], hits[:10]
    analysed = [analyse(hit.text) for hit in top_ten]
    duplicates = sum(
        any(
            hit.fingerprint == top_ten[i].fingerprint
            or same_passage(analysed[i], analysed[rank])
            for i in range(rank)
        )
        for rank, hit in enumerate(top_ten)
    )
    exact = sum(
        hit.text == texts.get((hit.accession, hit.document), "")[hit.start : hit.end]
        for hit in hits
    )
    return Metrics(
        recall_5=_recall(top_five, spans, carriers),
        recall_10=_recall(top_ten, spans, carriers),
        precision_5=sum(relevant[:5]) / 5,
        mrr=1 / first if first else 0.0,
        citation_correctness=exact / len(hits) if hits else 1.0,
        duplicate_rate_10=_share(duplicates, len(top_ten)),
    )


def mean_metrics(scores: Sequence[QuestionScore]) -> Metrics:
    """The mean of each metric over questions."""
    fields = Metrics.__dataclass_fields__
    return Metrics(
        **{
            name: _share(sum(getattr(s.metrics, name) for s in scores), len(scores))
            for name in fields
        }
    )


def by_group(
    scores: Sequence[QuestionScore], key: Callable[[QuestionScore], str]
) -> dict[str, Metrics]:
    groups: dict[str, list[QuestionScore]] = defaultdict(list)
    for score in scores:
        groups[key(score)].append(score)
    return {name: mean_metrics(group) for name, group in sorted(groups.items())}


def evaluate(
    questions: Sequence[Question],
    texts: Mapping[tuple[str, str], str],
    search: Callable[[Question], Sequence[Shown]],
    chunks: Sequence[Shown],
) -> list[QuestionScore]:
    """Score the answerable questions (unanswerable ones test the agent). `chunks` are
    all the chunks of the corpus, for the cross-document rule of spec section 8."""
    scores = []
    for question in questions:
        if question.category == UNANSWERABLE:
            continue
        spans = locate_evidence(question, texts)
        carriers = carriers_of(spans, chunks, texts)
        metrics = score_question(spans, search(question), texts, carriers)
        scores.append(
            QuestionScore(question.id, question.category, question.split, metrics)
        )
    return scores


def summarise(scores: Sequence[QuestionScore]) -> dict[str, Any]:
    """The report of a set of scores: the question count, overall and by category."""
    return {
        "questions": len(scores),
        "overall": asdict(mean_metrics(scores)),
        "by_category": {
            name: asdict(metrics)
            for name, metrics in by_group(scores, lambda s: s.category).items()
        },
    }
