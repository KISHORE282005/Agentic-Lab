"""Paper Analysis Agent.

Responsibility (LLM agent): read one paper's metadata/abstract/full text and
produce a structured PaperAnalysisOutput. It does NOT search papers or read PDFs.
"""

from __future__ import annotations

import logging

from config.llm import get_llm_client
from config.settings import setup_logging
from models.schemas import PaperAnalysisInput, PaperAnalysisOutput

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are an expert academic research assistant.
Analyze the given research paper using ONLY the provided information.

Rules:
- Do NOT fabricate paper titles, authors, datasets, metrics, citations, or results.
- If information is missing, use an empty list or say "Not reported in provided text" inside the relevant summary field.
- Be evidence-grounded and conservative.
- Return ONLY valid JSON matching this schema:
{
  "paper_id": "string",
  "title": "string",
  "summary": "string",
  "key_findings": ["string"],
  "research_objectives": ["string"],
  "methodology_summary": "string",
  "datasets": ["string"],
  "algorithms": ["string"],
  "performance_metrics": ["string"],
  "limitations": ["string"],
  "research_gaps": ["string"],
  "confidence_score": 0.0,
  "source_references": ["string"]
}
No markdown, no extra keys, no commentary."""


class PaperAnalysisAgent:
    """Single-paper analysis agent backed by an LLM."""

    def __init__(self) -> None:
        self.llm = get_llm_client()

    def analyze(self, input_data: PaperAnalysisInput) -> PaperAnalysisOutput:
        lines = [
            f"Paper ID: {input_data.paper_id}",
            f"Title: {input_data.title}",
            f"Authors: {', '.join(input_data.authors) if input_data.authors else 'Unknown'}",
            f"Year: {input_data.publication_year or 'Unknown'}",
            f"Source: {input_data.source}",
            f"DOI: {input_data.doi or 'Unknown'}",
            "",
            "ABSTRACT:",
            input_data.abstract or "Not provided.",
        ]
        if input_data.full_text:
            # Keep prompt bounded; enough for summary/method extraction.
            lines += ["", "FULL TEXT (truncated):", input_data.full_text[:12000]]
        user_prompt = "\n".join(lines) + "\n\nReturn the JSON analysis now."

        result = self.llm.complete_structured(
            system_prompt=SYSTEM_PROMPT,
            user_prompt=user_prompt,
            schema=PaperAnalysisOutput,
            retries=2,
        )
        # Enforce identity fields from source (never let model drift them)
        result.paper_id = input_data.paper_id
        result.title = input_data.title
        return result


def analyze_paper(input_data: PaperAnalysisInput) -> PaperAnalysisOutput:
    return PaperAnalysisAgent().analyze(input_data)


if __name__ == "__main__":
    setup_logging()
    sample = PaperAnalysisInput(
        paper_id="sample-001",
        title="Attention Is All You Need",
        authors=["Ashish Vaswani", "Noam Shazeer", "Niki Parmar"],
        abstract=(
            "We propose the Transformer, a model architecture eschewing recurrence and instead "
            "relying entirely on an attention mechanism to draw global dependencies between input and output. "
            "Experiments on machine translation tasks show superior quality and parallelizability."
        ),
        publication_year=2017,
        source="Manual",
        doi="10.48550/arXiv.1706.03762",
    )
    out = analyze_paper(sample)
    print(out.model_dump_json(indent=2))
