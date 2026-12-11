import os
import subprocess
import sys
from collections import Counter
from dataclasses import replace
from datetime import date
from pathlib import Path

from fakes import corpus, filing

from filingstrawl.chunk import Chunk, fingerprint
from filingstrawl.dedup import (
    BANDS,
    ROWS,
    Groups,
    analyse,
    build_groups,
    figures,
    same_passage,
    shingles,
    signature,
)
from filingstrawl.edgar import Filing


def jaccard(first: str, second: str) -> float:
    a, b = shingles(first), shingles(second)
    return len(a & b) / len(a | b) if a | b else 0.0


def near_duplicate(first: str, second: str) -> bool:
    return same_passage(analyse(first), analyse(second))


TEXTS = ["alpha beta", "gamma delta", "ALPHA   beta", "alpha beta"]


def test_chunks_with_matching_fingerprints_share_a_group() -> None:
    index = corpus(TEXTS)
    assert index.groups.members == ((0, 2, 3), (1,))
    assert index.groups.group_of == (0, 1, 0, 0)
    assert index.groups.others(2) == (0, 3)
    assert index.groups.others(1) == ()


def test_the_group_starts_with_the_oldest_filing_then_the_smallest_id() -> None:
    base = filing("0000000000-00-000000")
    filings = [
        replace(base, filed=date(2025, 3, 1)),
        replace(base, filed=date(2024, 3, 1)),
        replace(base, filed=date(2024, 3, 1)),
    ]
    index = corpus(["same words", "same words", "same words"], filings=filings)
    assert index.groups.members == ((1, 2, 0),)  # ids 000001 and 000002 tie on date


def test_a_group_never_chains() -> None:
    # a shares 51 of its 56 shingles' worth with b, b with c, but a and c share fewer
    a, b, c = (_chunk(i, _words(5 * i, 60)) for i in range(3))
    filings = {x.accession: _filing(x.accession) for x in (a, b, c)}

    assert near_duplicate(a.text, b.text)
    assert near_duplicate(b.text, c.text)
    assert not near_duplicate(a.text, c.text)
    assert build_groups([a, b, c], filings).members == ((0, 1), (2,))


BOILERPLATE = (
    "We have not paid dividends since {year}. Our results for the year ended "
    "{date} were affected by the matters described in Note 4 and by the risks "
    "described above, and our independent auditors have not identified any "
    "weaknesses in our controls over financial reporting that would require "
    "disclosure under the rules of the Commission as of that date."
)


def test_boilerplate_that_only_changes_year_or_date_collapses() -> None:
    old = BOILERPLATE.format(year=2022, date="December 31, 2022")
    new = BOILERPLATE.format(year=2023, date="December 31, 2023")
    assert old != new
    assert near_duplicate(old, new)
    assert near_duplicate(old, old.replace("December 31, 2022", "12/31/2022"))
    assert near_duplicate(old, old.replace("December 31, 2022", "2022-12-31"))


def test_a_changed_figure_does_not_collapse() -> None:
    old = "Revenue was $1,204 million, up 3.5% on the prior period. " + BOILERPLATE
    restated = old.replace("$1,204", "$1,402")
    other_rate = old.replace("3.5%", "3.6%")
    text = BOILERPLATE.format(year=2022, date="June 30, 2022")
    assert jaccard(old, restated) > 0.9
    assert not near_duplicate(old, restated)
    assert not near_duplicate(old, other_rate)
    assert not near_duplicate(old, old + " Revenue was $1,204 million.")  # a count
    assert near_duplicate(text, text.replace("controls", "procedures"))  # words only


def test_figures_ignore_years_dates_and_thousands_separators() -> None:
    text = "In 2023, on March 4, 2023 and 3/4/23 we paid 1,250.50 and 7 and 7."
    assert figures(text) == Counter({"1250.50": 1, "7": 2})


def test_similarity_is_judged_at_point_eight_on_word_five_grams() -> None:
    base = _words(0, 60).split()  # 56 five-grams
    near, far = list(base), list(base)
    near[30] = "different"  # five five-grams change: 51 shared of 61 in all
    for place in (10, 25, 40):  # fifteen five-grams change: 41 shared of 71
        far[place] = "different"
    text = " ".join(base)

    assert jaccard(text, " ".join(near)) == 51 / 61
    assert jaccard(text, " ".join(far)) == 41 / 71
    assert near_duplicate(text, " ".join(near))
    assert not near_duplicate(text, " ".join(far))


def test_a_candidate_is_always_confirmed_on_the_real_similarity() -> None:
    pairs = []
    for i in range(20):
        base = _words(70 * i, 60).split()
        words = list(base)
        for place in (20, 40):  # about 0.7 similar: often a candidate, never a match
            words[place] = f"other{chr(97 + i)}"
        pairs.append(
            (_chunk(2 * i, " ".join(base)), _chunk(2 * i + 1, " ".join(words)))
        )
    chunks = [c for pair in pairs for c in pair]
    filings = {c.accession: _filing(c.accession) for c in chunks}

    def candidates(first: Chunk, second: Chunk) -> bool:
        a, b = signature(shingles(first.text)), signature(shingles(second.text))
        return any(
            a[band * ROWS : (band + 1) * ROWS] == b[band * ROWS : (band + 1) * ROWS]
            for band in range(BANDS)
        )

    assert all(0.6 < jaccard(a.text, b.text) < 0.8 for a, b in pairs)
    assert sum(candidates(a, b) for a, b in pairs) >= 3  # the check below is not idle
    assert len(build_groups(chunks, filings).members) == len(chunks)


def test_a_restated_figure_stays_in_its_own_group_through_build_groups() -> None:
    old = _chunk(
        0, "Revenue was $1,204 million, up 3.5% on the prior period. " + _words(0, 50)
    )
    restated = _chunk(1, old.text.replace("1,204", "1,402"))
    same = _chunk(2, old.text.replace("million", "million."))
    filings = {c.accession: _filing(c.accession) for c in (old, restated, same)}

    assert build_groups([old, restated, same], filings).members == ((0, 2), (1,))


def test_near_duplicates_are_found_among_many_chunks() -> None:
    plain = [_chunk(i, _words(70 * i, 60)) for i in range(40)]
    shifted = _chunk(40, _words(70 * 17, 59) + " extra")  # a near copy of chunk 17
    filings = {c.accession: _filing(c.accession) for c in [*plain, shifted]}
    groups = build_groups([*plain, shifted], filings)
    assert groups.group_of[40] == groups.group_of[17]
    assert len(groups.members) == 40


def test_pairs_at_eighty_percent_similarity_are_nearly_always_candidates() -> None:
    originals = [_chunk(i, _words(70 * i, 60)) for i in range(30)]
    copies = []
    for i, original in enumerate(originals):
        words = original.text.split()
        words[30] = "different"  # 51 of 61 five-grams shared: Jaccard 0.836
        copies.append(_chunk(30 + i, " ".join(words)))
    filings = {c.accession: _filing(c.accession) for c in [*originals, *copies]}

    groups = build_groups([*originals, *copies], filings)

    assert len(groups.members) == 30
    assert all(groups.group_of[i] == groups.group_of[30 + i] for i in range(30))


FIXED = "the quick brown fox jumps over the lazy dog again and again today"


def test_hashes_are_fixed_values_whatever_the_process_or_python_version() -> None:
    hashes = shingles(FIXED)
    assert len(hashes) == 9
    assert sorted(hashes)[:3] == [
        4800378933827958851,
        6573469244424666089,
        7228834659174125103,
    ]
    assert signature(hashes)[:4] == (
        3074875736773898338,
        246916149108626781,
        1688396904559396568,
        112327526542050909,
    )


def test_hashes_and_groups_do_not_depend_on_the_hash_seed() -> None:
    code = (
        "from test_dedup import _chunk, _filing, _words, FIXED;"
        "from filingstrawl.dedup import build_groups, shingles, signature;"
        "h=shingles(FIXED);"
        "cs=[_chunk(i,_words(5*(i%4),60)) for i in range(6)];"
        "print(sorted(h), signature(h),"
        " build_groups(cs,{c.accession:_filing(c.accession) for c in cs}).members)"
    )
    here = str(Path(__file__).parent)
    outputs = {
        subprocess.run(
            [sys.executable, "-c", code],
            env={**os.environ, "PYTHONHASHSEED": seed, "PYTHONPATH": here},
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        for seed in ("0", "1", "12345")
    }
    assert len(outputs) == 1


def test_groups_round_trip_through_json() -> None:
    groups = Groups.from_members([[0, 2], [1]])
    assert Groups.from_json(groups.to_json()) == groups


def _filing(accession: str) -> Filing:
    return replace(filing(accession), filed=date(2024, 1, 1))


def _chunk(number: int, text: str) -> Chunk:
    accession = f"0000000000-00-{number:06d}"
    return Chunk(
        f"{accession}/main.htm@0-{len(text)}",
        accession,
        "main.htm",
        "document",
        0,
        len(text),
        text,
        fingerprint(text),
    )


def _words(start: int, count: int) -> str:
    return " ".join(
        f"w{chr(97 + n // 26)}{chr(97 + n % 26)}" for n in range(start, start + count)
    )
