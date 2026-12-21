"""Unit tests for paper comparison tool."""

from models.schemas import MethodologyAnalysis, PaperAnalysisBundle, PaperMetadata, ResultsAnalysis
from tools.paper_comparison import build_comparison_table, comparison_to_markdown


def test_comparison_table():
    p1 = PaperMetadata(paper_id="A", title="Paper A", publication_year=2020, source="OpenAlex")
    p2 = PaperMetadata(paper_id="B", title="Paper B", publication_year=2021, source="Crossref")
    b1 = PaperAnalysisBundle(
        paper=p1,
        methodology=MethodologyAnalysis(paper_id="A", title="Paper A", methodology_summary="CNN", algorithms=["CNN"], datasets=["MNIST"]),
        results=ResultsAnalysis(paper_id="A", title="Paper A", results_summary="Good", metrics=["accuracy"]),
    )
    b2 = PaperAnalysisBundle(paper=p2)
    df = build_comparison_table([b1, b2])
    assert len(df) == 2
    assert "MNIST" in df.iloc[0]["Datasets"]
    md = comparison_to_markdown([b1, b2])
    assert "Paper A" in md
