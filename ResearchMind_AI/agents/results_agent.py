"""Results Analysis Agent - extracts metrics/findings from a paper."""

from __future__ import annotations

from config.llm import get_llm_client
from models.schemas import PaperAnalysisInput, ResultsAnalysis

SYSTEM_PROMPT = """You are the Results Analysis Agent for ResearchMind AI.
Extract reported results using ONLY the provided text.

Return ONLY valid JSON matching:
{
  "paper_id": "string",
  "title": "string",
  "results_summary": "string",
  "metrics": ["string"],
  "reported_scores": ["string"],
  "comparisons_to_baselines": ["string"],
  "statistical_significance": "string",
  "key_findings": ["string"],
  "evidence": ["string"],
  "confidence_score": 0.0
}
Rules: do not fabricate numbers or claims. If not reported, say so."""


class ResultsAgent:
    def __init__(self) -> None:
        self.llm = get_llm_client()

    def analyze(self, paper: PaperAnalysisInput) -> ResultsAnalysis:
        text = paper.full_text[:12000] if paper.full_text else (paper.abstract or "Not provided")
        prompt = (
            f"Paper ID: {paper.paper_id}\nTitle: {paper.title}\nYear: {paper.publication_year or 'Unknown'}\n"
            f"Source: {paper.source}\nDOI: {paper.doi or 'Unknown'}\n\nTEXT:\n{text}\n\nReturn JSON."
        )
        out = self.llm.complete_structured(system_prompt=SYSTEM_PROMPT, user_prompt=prompt, schema=ResultsAnalysis, retries=2)
        out.paper_id = paper.paper_id
        out.title = paper.title
        return out
