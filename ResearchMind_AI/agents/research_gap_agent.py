"""Research Gap Agent - identifies stated future work and evidence-grounded gaps."""

from __future__ import annotations

from config.llm import get_llm_client
from models.schemas import PaperAnalysisInput, ResearchGapAnalysis

SYSTEM_PROMPT = """You are the Research Gap Agent for ResearchMind AI.
Identify future work and research gaps using ONLY the provided text.

Return ONLY valid JSON matching:
{
  "paper_id": "string",
  "title": "string",
  "stated_future_work": ["string"],
  "inferred_gaps": ["string"],
  "gap_evidence": ["string"],
  "potential_directions": ["string"],
  "confidence_score": 0.0
}
Rules:
- Do not fabricate.
- Prefer author-stated future work.
- Mark inferred gaps with "Inferred:" prefix.
- Every inferred gap should have supporting evidence in gap_evidence."""


class ResearchGapAgent:
    def __init__(self) -> None:
        self.llm = get_llm_client()

    def analyze(self, paper: PaperAnalysisInput) -> ResearchGapAnalysis:
        text = paper.full_text[:12000] if paper.full_text else (paper.abstract or "Not provided")
        prompt = (
            f"Paper ID: {paper.paper_id}\nTitle: {paper.title}\nYear: {paper.publication_year or 'Unknown'}\n"
            f"Source: {paper.source}\nDOI: {paper.doi or 'Unknown'}\n\nTEXT:\n{text}\n\nReturn JSON."
        )
        out = self.llm.complete_structured(system_prompt=SYSTEM_PROMPT, user_prompt=prompt, schema=ResearchGapAnalysis, retries=2)
        out.paper_id = paper.paper_id
        out.title = paper.title
        return out
