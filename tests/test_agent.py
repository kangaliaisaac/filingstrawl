"""The agent's tools and the check that decides whether a run's result may stand
(spec section 7)."""

import json
import threading
from pathlib import Path

import pytest
from fakes import corpus
from loomcore import tool_kit
from loomcore.replay import RunState
from loomcore.tools import ToolError

from filingstrawl.agent import (
    ANSWERED,
    NOT_IN_CORPUS,
    NOT_IN_CORPUS_ANSWER,
    STOPPED,
    AgentResult,
    RejectedResultError,
    Retrieval,
    Tools,
    check_result,
    model_result,
    stopped,
    tools,
    verifier,
)
from filingstrawl.search import Searcher

TEXTS = [
    "Revenue grew eight percent in the year on strong demand.",
    "Our auditors found no material weakness in internal control.",
    "The board declared a dividend of forty cents a share.",
]


def make(max_searches: int = 6) -> tuple[Retrieval, Tools]:
    retrieval = Retrieval()
    return retrieval, tools(
        Searcher(corpus(TEXTS)), retrieval, max_searches=max_searches
    )


def answered(*ids: str, answer: str = "Revenue grew 8%.") -> dict[str, object]:
    return {"status": ANSWERED, "answer": answer, "chunk_ids": list(ids)}


def test_the_three_functions_register_as_read_only_tools(tmp_path: Path) -> None:
    _, functions = make()
    kit = tool_kit(tmp_path)
    for function in functions.all():
        kit.registry.register(function, read_only=True)

    assert {s.name for s in kit.registry.schemas()} == {
        "search",
        "get_passage",
        "list_filings",
    }
    assert all(
        kit.registry.read_only(n) for n in ("search", "get_passage", "list_filings")
    )


def test_search_returns_json_and_records_what_it_showed() -> None:
    retrieval, fns = make()
    search = fns.search

    found = search("revenue grew")

    json.dumps(found)  # a tool result must be JSON
    assert found["hits"], "the query matches a passage"
    first = found["hits"][0]
    assert first["chunk_id"] in retrieval.ids
    assert first["citation"]["accession"]
    assert retrieval.ids == {h["chunk_id"] for h in found["hits"]}
    assert retrieval.searches == 1


def test_get_passage_returns_the_passage_and_counts_it_as_retrieved() -> None:
    retrieval, fns = make()
    search, get_passage = fns.search, fns.get_passage
    chunk_id = search("dividend")["hits"][0]["chunk_id"]
    retrieval.ids.clear()

    passage = get_passage(chunk_id)

    assert passage["text"] == TEXTS[2]
    assert retrieval.ids == {chunk_id}


def test_an_unknown_chunk_id_is_a_tool_error_the_model_can_fix() -> None:
    get_passage = make()[1].get_passage
    with pytest.raises(ToolError, match="no passage"):
        get_passage("nope")


def test_list_filings_names_the_indexed_filings() -> None:
    list_filings = make()[1].list_filings
    assert len(list_filings()["filings"]) == 3
    assert list_filings(forms=["no-such-form"])["filings"] == []


def test_a_bad_date_is_a_tool_error() -> None:
    search = make()[1].search
    with pytest.raises(ToolError, match="ISO"):
        search("revenue", start="last year")


def test_a_search_past_the_cap_is_refused_and_not_counted_as_retrieval() -> None:
    retrieval, fns = make(max_searches=2)
    search = fns.search
    search("revenue")
    search("dividend")
    seen = set(retrieval.ids)

    with pytest.raises(ToolError, match="at most 2"):
        search("auditors")
    assert retrieval.ids == seen


def test_an_answer_that_cites_what_the_run_retrieved_stands() -> None:
    result = check_result(answered("a", "b", "a"), {"a", "b", "c"})
    assert result == AgentResult(ANSWERED, "Revenue grew 8%.", ("a", "b"))


def test_a_chunk_id_the_run_did_not_retrieve_is_rejected() -> None:
    with pytest.raises(RejectedResultError, match="did not retrieve: z"):
        check_result(answered("a", "z"), {"a"})


def test_an_answered_result_with_no_chunk_id_is_rejected() -> None:
    with pytest.raises(RejectedResultError, match="must cite"):
        check_result(answered(), {"a"})


def test_an_answered_result_with_a_blank_answer_is_rejected() -> None:
    with pytest.raises(RejectedResultError, match="needs an answer"):
        check_result(answered("a", answer="  "), {"a"})


@pytest.mark.parametrize("status", [NOT_IN_CORPUS, STOPPED])
def test_a_result_that_is_not_an_answer_may_not_cite(status: str) -> None:
    raw = {"status": status, "answer": "", "chunk_ids": ["a"]}
    with pytest.raises(RejectedResultError, match="cites no chunk ids"):
        check_result(raw, {"a"})


def test_not_in_corpus_always_carries_the_fixed_answer() -> None:
    raw = {"status": NOT_IN_CORPUS, "answer": "Probably 12%.", "chunk_ids": []}
    assert check_result(raw, set()) == AgentResult(
        NOT_IN_CORPUS, NOT_IN_CORPUS_ANSWER, ()
    )


def test_stopped_has_no_answer_and_no_ids() -> None:
    assert stopped() == AgentResult(STOPPED, "", ())
    assert check_result({"status": STOPPED, "answer": "x"}, set()) == stopped()


@pytest.mark.parametrize(
    "raw",
    [
        "done",
        None,
        {"answer": "x"},
        {"status": "maybe"},
        {"status": ANSWERED, "answer": 3},
        {"status": ANSWERED, "answer": "x", "chunk_ids": "a"},
        {"status": ANSWERED, "answer": "x", "chunk_ids": [1]},
    ],
)
def test_a_result_of_the_wrong_shape_is_rejected(raw: object) -> None:
    with pytest.raises(RejectedResultError):
        check_result(raw, {"a"})


def test_the_model_may_not_declare_the_run_stopped() -> None:
    with pytest.raises(RejectedResultError, match="the code sets stopped"):
        model_result({"status": STOPPED}, set())


def test_the_verifier_sends_a_bad_result_back_and_passes_a_good_one() -> None:
    retrieval = Retrieval(ids={"a"})
    verify = verifier(retrieval)

    def state(value: object) -> RunState:
        return RunState(finishing=("t1", value))  # type: ignore[arg-type]

    bad = verify(state(answered("zzz")))
    assert not bad.passed
    assert "did not retrieve" in bad.message
    assert verify(state(answered("a"))).passed
    assert verify(state({"status": NOT_IN_CORPUS})).passed
    assert not verify(state(None)).passed


def test_an_also_in_id_is_not_retrieved_until_the_model_reads_it() -> None:
    twin = "Revenue grew eight percent in the year on strong demand."
    retrieval = Retrieval()
    fns = tools(Searcher(corpus([twin, twin])), retrieval, max_searches=6)

    hit = fns.search("revenue grew")["hits"][0]

    assert hit["also_in"], "the two identical passages collapse into one hit"
    other = hit["also_in"][0]
    assert retrieval.ids == {hit["chunk_id"]}
    with pytest.raises(RejectedResultError, match="did not retrieve"):
        check_result(answered(other), retrieval.ids)
    fns.get_passage(other)
    assert check_result(answered(other), retrieval.ids).chunk_ids == (other,)


def test_a_search_with_a_bad_filter_does_not_use_up_a_search() -> None:
    retrieval, fns = make(max_searches=1)
    with pytest.raises(ToolError, match="ISO"):
        fns.search("revenue", start="last year")
    assert retrieval.searches == 0
    assert fns.search("revenue")["hits"]


def test_an_empty_filter_list_is_a_tool_error_that_costs_no_search() -> None:
    retrieval, fns = make(max_searches=1)

    for field in ("ciks", "forms"):
        with pytest.raises(ToolError, match=f"{field} is empty"):
            fns.search("revenue", **{field: []})
        with pytest.raises(ToolError, match=f"{field} is empty"):
            fns.list_filings(**{field: []})

    assert retrieval.searches == 0
    assert fns.search("revenue")["hits"]


def test_parallel_searches_never_pass_the_cap() -> None:
    retrieval = Retrieval()
    granted = []

    def attempt() -> None:
        granted.append(retrieval.start_search(5))

    threads = [threading.Thread(target=attempt) for _ in range(40)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert sum(granted) == 5
    assert retrieval.searches == 5
    assert retrieval.capped


def test_changes_to_what_a_run_has_seen_wait_for_the_lock() -> None:
    retrieval = Retrieval()
    thread = threading.Thread(target=retrieval.show, args=(["c1"],))
    with retrieval._lock:
        thread.start()
        thread.join(timeout=0.2)
        assert thread.is_alive()
        assert retrieval.ids == set()
    thread.join()
    assert retrieval.ids == {"c1"}


def test_two_retrievals_with_the_same_state_are_equal() -> None:
    assert Retrieval(ids={"a"}, searches=1) == Retrieval(ids={"a"}, searches=1)


def test_a_refused_search_says_the_run_is_lost() -> None:
    _, fns = make(max_searches=1)
    fns.search("revenue")
    with pytest.raises(ToolError, match="no answer"):
        fns.search("revenue")


def test_the_search_tool_tells_the_model_its_limit() -> None:
    _, fns = make(max_searches=3)
    assert "At most 3 searches" in " ".join((fns.search.__doc__ or "").split())


def test_the_verifier_refuses_to_pass_a_run_whose_search_was_refused() -> None:
    retrieval = Retrieval(ids={"a"}, capped=True)
    verdict = verifier(retrieval)(RunState(finishing=("t1", answered("a"))))  # type: ignore[arg-type]
    assert not verdict.passed
    assert "this run is stopped" in verdict.message
