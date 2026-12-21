"""Report Generator Agent.

LLM agent: synthesizes structured analysis bundles into a report.
It must only use supplied evidence (paper metadata + agent outputs).
"""

from __future__ import annotations

import json
from typing import List, Optional

from config.llm import get_llm_client
from models.schemas import (
    EvaluationResult,
    PaperAnalysisBundle,
    ReportRequest,
    ResearchReport,
    RouterDecision,
)

SYSTEM_PROMPT = """You are the Report Generator for ResearchMind AI.
Create an evidence-based research report using ONLY the provided structured data.

Rules:
- Do NOT fabricate paper titles, authors, years, DOIs, metrics, or citations.
- Every major claim must be traceable to provided paper entries.
- If evidence is missing, explicitly say "Not reported in provided sources."
- Include references as a list of strings using available DOI/URL/title/year.
- Return ONLY valid JSON matching:
{
  "title": "string",
  "request_query": "string",
  "category": "paper_summarisation|methodology_analysis|research_comparison|research_gap_identification|literature_review_generation",
  "executive_summary": "string",
  "paper_summaries": [{"paper_id":"","title":"","summary":"","key_points":[""]}],
  "methodology_comparison": "string",
  "results_comparison": "string",
  "limitations_summary": "string",
  "research_gaps": ["string"],
  "literature_review": "string",
  "references": ["string"],
  "evidence_notes": ["string"],
  "generated_markdown": "string"
}
- generated_markdown must be a complete readable markdown report with headings and a References section."""


def _bundle_to_compact_dict(b: PaperAnalysisBundle) -> dict:
    return {
        "paper": b.paper.model_dump(include={"paper_id", "title", "authors", "publication_year", "doi", "url", "source", "abstract"}),
        "methodology": b.methodology.model_dump() if b.methodology else None,
        "results": b.results.model_dump() if b.results else None,
        "limitations": b.limitations.model_dump() if b.limitations else None,
        "gaps": b.gaps.model_dump() if b.gaps else None,
        "errors": b.errors,
    }


class ReportGeneratorAgent:
    def __init__(self) -> None:
        self.llm = get_llm_client()

    def generate(
        self,
        request: ReportRequest,
        decision: RouterDecision,
        bundles: List[PaperAnalysisBundle],
        evaluation_feedback: Optional[EvaluationResult] = None,
    ) -> ResearchReport:
        payload = {
            "request": request.model_dump(),
            "routing_decision": decision.model_dump(),
            "papers_analysis": [_bundle_to_compact_dict(b) for b in bundles],
            "revision_feedback": evaluation_feedback.model_dump() if evaluation_feedback else None,
        }
        prompt = (
            "Generate the report from this structured input.\n\n"
            + json.dumps(payload, ensure_ascii=False)[:120000]
        )
        report = self.llm.complete_structured(
            system_prompt=SYSTEM_PROMPT,
            user_prompt=prompt,
            schema=ResearchReport,
            retries=2,
            max_tokens=5000,
        )
        # Enforce identity fields
        report.request_query = request.query
        report.category = decision.category
        # Ensure references include all known papers
        known_refs = []
        for b in bundles:
            p = b.paper
            ref = f"{p.title} ({p.publication_year or 'n.d.'}). Source: {p.source}. ID: {p.paper_id}."
            if p.doi:
                ref += f" DOI: {p.doi}."
            if p.url:
                ref += f" URL: {p.url}"
            known_refs.append(ref)
        existing = {r.strip().lower() for r in report.references}
        for r in known_refs:
            if r.strip().lower() not in existing:
                report.references.append(r)
        if not report.generated_markdown.strip():
            report.generated_markdown = self._fallback_markdown(report)
        return report

    @staticmethod
    def _fallback_markdown(report: ResearchReport) -> str:
        lines = [f"# {report.title}", "", "## Executive Summary", report.executive_summary, "", "## References"]
        for r in report.references:
            lines.append(f"- {r}")
        return "\n".join(lines)
