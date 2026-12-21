"""Router Agent - classifies a research request into a workflow category.

Agent (LLM): needs language understanding to map free-form requests to the
correct research workflow and to produce an optimized search query.
"""

from __future__ import annotations

import logging

from config.llm import get_llm_client
from models.schemas import RequestCategory, RouterDecision

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are the Router Agent for ResearchMind AI.
Classify the user's research request into exactly one category and return JSON.

Categories:
- paper_summarisation: summarize one or more papers
- methodology_analysis: focus on methods/algorithms/datasets/experimental setup
- research_comparison: compare multiple papers/methods/results
- research_gap_identification: find limitations and future research gaps
- literature_review_generation: produce a structured literature review

Rules:
- Return ONLY valid JSON matching:
{
  "category": "one_of_the_categories",
  "confidence": 0.0,
  "rationale": "short reason",
  "needs_paper_search": true,
  "needs_pdf_extraction": false,
  "needs_comparison": false,
  "num_papers_requested": 5,
  "search_query": "optimized academic search query"
}
- needs_paper_search: true unless user only provided PDFs and asked to analyze them.
- needs_pdf_extraction: true if user mentions uploaded PDF/PDFs or asks to read a PDF.
- needs_comparison: true for research_comparison or when user asks to compare.
- num_papers_requested: 1-20 (default 5).
- search_query: concise scholarly query; keep key technical terms.
- No markdown or extra keys."""


class RouterAgent:
    def __init__(self) -> None:
        self.llm = get_llm_client()

    def route(self, query: str, has_uploaded_pdfs: bool = False, max_papers: int = 5) -> RouterDecision:
        user_prompt = (
            f"User request:\n{query}\n\n"
            f"Context: has_uploaded_pdfs={has_uploaded_pdfs}, max_papers={max_papers}\n"
            "Return routing JSON."
        )
        decision = self.llm.complete_structured(
            system_prompt=SYSTEM_PROMPT,
            user_prompt=user_prompt,
            schema=RouterDecision,
            retries=2,
        )
        # Guardrails / normalization
        decision.num_papers_requested = max(1, min(max_papers, decision.num_papers_requested))
        if has_uploaded_pdfs:
            decision.needs_pdf_extraction = True
        if decision.category == RequestCategory.RESEARCH_COMPARISON:
            decision.needs_comparison = True
        if not decision.search_query.strip():
            decision.search_query = query.strip()
        return decision


def route_request(query: str, has_uploaded_pdfs: bool = False, max_papers: int = 5) -> RouterDecision:
    return RouterAgent().route(query=query, has_uploaded_pdfs=has_uploaded_pdfs, max_papers=max_papers)
