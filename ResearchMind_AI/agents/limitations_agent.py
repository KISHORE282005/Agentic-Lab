"""Limitations Agent - extracts limitations/assumptions/threats to validity."""

from __future__ import annotations

from config.llm import get_llm_client
from models.schemas import LimitationsAnalysis, PaperAnalysisInput

SYSTEM_PROMPT = """You are the Limitations Agent for ResearchMind AI.
Extract limitations using ONLY the provided text.

Return ONLY valid JSON matching:
{
  "paper_id": "string",
  "title": "string",
  "limitations": ["string"],
  "assumptions": ["string"],
  "threats_to_validity": ["string"],
  "generalizability_concerns": ["string"],
  "evidence": ["string"],
  "confidence_score": 0.0
}
Rules: do not fabricate. Distinguish author-stated limitations from cautious inference by prefixing inferred items with "Inferred: "."""


class LimitationsAgent:
    def __init__(self) -> None:
        self.llm = get_llm_client()

    def analyze(self, paper: PaperAnalysisInput) -> LimitationsAnalysis:
        text = paper.full_text[:12000] if paper.full_text else (paper.abstract or "Not provided")
        prompt = (
            f"Paper ID: {paper.paper_id}\nTitle: {paper.title}\nYear: {paper.publication_year or 'Unknown'}\n"
            f"Source: {paper.source}\nDOI: {paper.doi or 'Unknown'}\n\nTEXT:\n{text}\n\nReturn JSON."
        )
        out = self.llm.complete_structured(system_prompt=SYSTEM_PROMPT, user_prompt=prompt, schema=LimitationsAnalysis, retries=2)
        out.paper_id = paper.paper_id
        out.title = paper.title
        return out
