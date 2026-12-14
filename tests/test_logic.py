import json
import sys
import types
from pathlib import Path

import pytest

# The planner and verifier are plain Python. We replace the two heavy modules
# (embedding model and reranker) with empty stand-ins, so these tests run
# anywhere in seconds, without models, PDFs or a database.
for _name, _attrs in {
    "src.retrieval.dense": {"_load": lambda: (None, None)},
    "src.retrieval.rerank": {"rerank_retrieve": lambda *a, **k: []},
}.items():
    _mod = types.ModuleType(_name)
    for _k, _v in _attrs.items():
        setattr(_mod, _k, _v)
    sys.modules[_name] = _mod

import src.agent.graph as graph  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
CORPUS = {"hdfc": [2024, 2025, 2026], "amex": [2023, 2024, 2025]}


@pytest.fixture(autouse=True)
def fake_corpus(monkeypatch):
    monkeypatch.setattr(graph, "company_years", lambda: CORPUS)


# ---------- planner ----------
def test_plan_single_company_and_year():
    s = graph.plan_node({"question": "What was HDFC Bank's gross NPA ratio in FY2025?"})
    assert s["targets"] == [{"company": "hdfc", "year": 2025}]


def test_plan_amex_calendar_year():
    s = graph.plan_node({"question": "What was American Express's net income in 2025?"})
    assert s["targets"] == [{"company": "amex", "year": 2025}]


def test_plan_year_range_uses_next_report_for_missing_year():
    q = "How did HDFC Bank's gross NPA ratio change from FY2023 to FY2025?"
    s = graph.plan_node({"question": q})
    assert s["targets"] == [{"company": "hdfc", "year": 2024},
                            {"company": "hdfc", "year": 2025}]


def test_plan_refuses_company_without_reports():
    s = graph.plan_node({"question": "What was ICICI Bank's gross NPA ratio in FY2025?"})
    assert s["status"] == "no_data" and s["targets"] == []


def test_plan_refuses_year_without_reports():
    s = graph.plan_node({"question": "What was American Express's net income in 2031?"})
    assert s["status"] == "no_data" and s["targets"] == []


# ---------- number checks ----------
def test_dates_are_not_treated_as_numbers():
    ans = "As of March 31, 2025, the total was 9,455 [2]."
    nums = graph._numbers(graph.strip_dates(graph.CITE_N.sub("", ans)))
    assert nums == {9455.0}


def test_difference_of_two_cited_numbers_is_grounded():
    assert graph._grounded(0.21, {1.33, 1.12})


def test_invented_number_is_not_grounded():
    assert not graph._grounded(2619609.6, {2619608.6})


# ---------- verifier ----------
def test_verify_rejects_answer_without_citation():
    out = graph.verify_node({"answer": "The ratio was 1.33%.",
                             "chunks": [{"text": "Gross NPA 1.33 per cent"}],
                             "question": "What was the ratio?"})
    assert out["issues"]


def test_verify_accepts_grounded_answer():
    out = graph.verify_node({"answer": "The ratio was 1.33% [1].",
                             "chunks": [{"text": "Gross NPA 1.33 per cent"}],
                             "question": "What was the ratio?"})
    assert out["issues"] == []


def test_verify_relinks_citation_to_the_chunk_with_the_number():
    chunks = [{"text": "Letter to shareholders, no figures here"},
              {"text": "Billed business (billions) 1,669.8 1,550.9"}]
    out = graph.verify_node({"answer": "Billed business was $1,669.8 billion [1].",
                             "chunks": chunks,
                             "question": "What was billed business in 2025?"})
    assert out["issues"] == []
    assert out["answer"].endswith("[2]") and "[1]" not in out["answer"]


def test_verify_still_rejects_a_number_found_in_no_chunk():
    chunks = [{"text": "Billed business (billions) 1,669.8"}]
    out = graph.verify_node({"answer": "Billed business was $1,700.5 billion [1].",
                             "chunks": chunks,
                             "question": "What was billed business in 2025?"})
    assert out["issues"]


# ---------- question files ----------
REQUIRED = {"id", "type", "question", "answer", "company", "year", "page"}


@pytest.mark.parametrize("name", ["gold_set.jsonl", "heldout_set.jsonl"])
def test_question_files_are_valid(name):
    rows = [json.loads(line) for line in open(ROOT / "eval" / name) if line.strip()]
    assert rows
    ids = [r["id"] for r in rows]
    assert len(ids) == len(set(ids))
    for r in rows:
        assert REQUIRED <= r.keys(), r["id"]
        assert r["answer"] != "TODO", r["id"]
        if r["answer"] != "NOT_FOUND":
            assert r["page"] > 0, r["id"]