"""Methodology Agent - extracts methods/algorithms/datasets from a paper."""

from __future__ import annotations

from config.llm import get_llm_client
from models.schemas import MethodologyAnalysis, PaperAnalysisInput

SYSTEM_PROMPT = """You are the Methodology Agent for ResearchMind AI.
Extract the paper's methodology using ONLY the provided text.

Return ONLY valid JSON matching:
{
  "paper_id": "string",
  "title": "string",
  "approach_type": "string",
  "methodology_summary": "string",
  "algorithms": ["string"],
  "datasets": ["string"],
  "tools_frameworks": ["string"],
  "evaluation_protocol": "string",
  "key_steps": ["string"],
  "evidence": ["string"],
  "confidence_score": 0.0
}
Rules: do not fabricate. If missing, use empty list or "Not reported in provided text"."""


class MethodologyAgent:
    def __init__(self) -> None:
        self.llm = get_llm_client()

    def analyze(self, paper: PaperAnalysisInput) -> MethodologyAnalysis:
        prompt = self._prompt(paper)
        out = self.llm.complete_structured(system_prompt=SYSTEM_PROMPT, user_prompt=prompt, schema=MethodologyAnalysis, retries=2)
        out.paper_id = paper.paper_id
        out.title = paper.title
        return out

    @staticmethod
    def _prompt(paper: PaperAnalysisInput) -> str:
        text = paper.full_text[:12000] if paper.full_text else (paper.abstract or "Not provided")
        return (
            f"Paper ID: {paper.paper_id}\nTitle: {paper.title}\nYear: {paper.publication_year or 'Unknown'}\n"
            f"Source: {paper.source}\nDOI: {paper.doi or 'Unknown'}\n\nTEXT:\n{text}\n\nReturn JSON."
        )
