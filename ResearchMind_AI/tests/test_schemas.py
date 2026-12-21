"""ResearchMind AI test suite."""

import pytest

from models.schemas import (
    PaperAnalysisBundle,
    PaperMetadata,
    ReportRequest,
    RequestCategory,
    RouterDecision,
)


def test_schemas_smoke():
    p = PaperMetadata(paper_id="W1", title="A Paper", abstract="Abstract", source="OpenAlex")
    b = PaperAnalysisBundle(paper=p)
    assert b.paper.paper_id == "W1"
    assert b.methodology is None


def test_report_request_validation():
    r = ReportRequest(query="transformers for NLP", max_papers=3)
    assert r.max_papers == 3
    with pytest.raises(Exception):
        ReportRequest(query="", max_papers=3)


def test_router_decision_categories():
    d = RouterDecision(
        category=RequestCategory.RESEARCH_COMPARISON,
        confidence=0.9,
        rationale="compare",
        needs_paper_search=True,
        needs_pdf_extraction=False,
        needs_comparison=True,
        num_papers_requested=5,
        search_query="compare transformers and RNNs",
    )
    assert d.category.value == "research_comparison"
