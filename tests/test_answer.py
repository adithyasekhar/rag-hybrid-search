from conftest import FakeGateway

from rag.answer import Answerer, parse_verdicts, split_sentences


def test_split_sentences_attaches_citations():
    s = split_sentences("Book 14 days ahead [1]. Receipts are due in five days. [2][3] Ask in #help [1, 4].")
    assert [(x.text, x.citations) for x in s] == [
        ("Book 14 days ahead.", [1]), ("Receipts are due in five days.", [2, 3]), ("Ask in #help.", [1, 4])]


def test_split_sentences_handles_lists_and_uncited_lines():
    s = split_sentences("- First point [2]\n- Second point without a source\n[3]")
    assert [(x.text, x.citations) for x in s] == [("First point", [2]), ("Second point without a source", [])]


def test_parse_verdicts_is_strict_about_garbage():
    v = parse_verdicts('Sure! [{"claim": 2, "supported": true, "reason": "ok"}, {"claim": 1, "supported": "false"}]', 3)
    assert v[0][0] is False and v[1] == (True, "ok", []) and v[2][0] is False
    assert parse_verdicts("no json here", 2) == [(False, "verifier gave no verdict", [])] * 2
    assert parse_verdicts('[{"claim": 1, "supported": true, "sources": [3, "x"]}]', 1)[0][2] == [3]


def ask(index, gw, q, **kw):
    return Answerer(index, gw.client(), **kw).ask(q, k=3)


def test_grounded_answer_is_verified(index):
    gw = FakeGateway(answer="Report it to the IT service desk immediately [1].",
                     verdicts='[{"claim": 1, "supported": true, "reason": "stated"}]')
    a = ask(index, gw, "What do I do if my laptop is stolen?")
    assert a.status == "answered" and a.answer == "Report it to the IT service desk immediately.[1]"
    assert a.sources[0].chunk_id == "security.md#3"
    assert a.support_rate == 1.0 and gw.routes == ["smart", "open-weights"]
    assert a.served_by == {"answer": "fake/smart", "verify": "fake/open-weights"} and a.cost_usd == 0.0002


def test_unsupported_and_uncited_sentences_are_removed(index):
    gw = FakeGateway(answer="Report it to the IT desk [1]. You will get a new laptop the same day [1]. Also call HR.",
                     verdicts='[{"claim": 1, "supported": true}, {"claim": 2, "supported": false, "reason": "not stated"}]')
    a = ask(index, gw, "What do I do if my laptop is stolen?")
    assert [s.status for s in a.sentences] == ["supported", "unsupported", "uncited"]  # no source found for #3
    assert a.answer == "Report it to the IT desk.[1]" and a.support_rate == round(1 / 3, 3)


def test_missing_citation_is_repaired_when_a_source_supports_it(index):
    gw = FakeGateway(answer="Report a stolen laptop to the IT service desk immediately.",
                     verdicts='[{"claim": 1, "supported": true, "sources": [1, 99], "reason": "stated"}]')
    a = ask(index, gw, "What do I do if my laptop is stolen?")
    s = a.sentences[0]
    assert (s.status, s.citations, s.repaired) == ("supported", [1], True)
    assert a.status == "answered" and a.answer.endswith("[1]")
    assert '"Report a stolen laptop to the IT service desk immediately." cites none' in gw.calls[1]["messages"][1]["content"]


def test_citation_to_missing_source_is_flagged(index):
    gw = FakeGateway(answer="Report it [9].", verdicts="[]")
    a = ask(index, gw, "What do I do if my laptop is stolen?")
    assert a.status == "declined" and a.decline_reason == "nothing_verified"
    assert a.sentences[0].status == "bad_citation" and gw.routes == ["smart"]  # nothing left to verify


def test_model_can_decline(index):
    a = ask(index, FakeGateway(answer="NOT_IN_SOURCES"), "What is the parental leave policy?")
    assert a.status == "declined" and a.decline_reason == "model_declined"


def test_low_relevance_declines_without_calling_an_llm(index):
    gw = FakeGateway(answer="should not be called")
    a = ask(index, gw, "quantum chromodynamics lattice", min_rerank_score=0.5)
    assert a.status == "declined" and a.decline_reason == "low_relevance" and gw.calls == []


def test_gateway_failure_declines_cleanly(index):
    a = ask(index, FakeGateway(fail=True), "What do I do if my laptop is stolen?")
    assert a.status == "declined" and a.decline_reason == "error" and "upstream_unavailable" in a.draft
