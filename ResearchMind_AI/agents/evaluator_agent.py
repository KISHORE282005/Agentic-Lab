"""Evaluator Agent - checks report quality and evidence grounding.

LLM agent: evaluates the generated report against the source paper bundles.
Returns structured pass/fail + feedback for revision loop.
"""

from __future__ import annotations

import json
from typing import List

from config.llm import get_llm_client
from models.schemas import EvaluationIssue, EvaluationResult, PaperAnalysisBundle, ResearchReport

SYSTEM_PROMPT = """You are the Evaluator Agent for ResearchMind AI.
Evaluate the research report against the provided source evidence.

Check:
1. Factual correctness against source papers (no invented titles/authors/years/DOIs/results)
2. Completeness for the requested category
3. Evidence and citation support for major claims
4. Methodology comparison quality (when comparison/review requested)
5. Logical consistency
6. Research gap justification (gaps must be grounded in limitations/future work)

Rules:
- Do NOT approve unsupported claims just because they sound convincing.
- If references are missing or claims are not grounded, mark as failed.
- Be strict but specific.

Return ONLY valid JSON:
{
  "passed": false,
  "score": 0.0,
  "issues": [{"severity":"critical|major|minor","area":"string","message":"string","paper_id":"optional or null"}],
  "feedback": "string",
  "required_fixes": ["string"]
}
"""


def _compact_bundles(bundles: List[PaperAnalysisBundle]) -> list[dict]:
    out = []
    for b in bundles:
        out.append(
            {
                "paper": b.paper.model_dump(include={"paper_id", "title", "authors", "publication_year", "doi", "url", "source"}),
                "methodology": b.methodology.model_dump() if b.methodology else None,
                "results": b.results.model_dump() if b.results else None,
                "limitations": b.limitations.model_dump() if b.limitations else None,
                "gaps": b.gaps.model_dump() if b.gaps else None,
                "errors": b.errors,
            }
        )
    return out


class EvaluatorAgent:
    def __init__(self) -> None:
        self.llm = get_llm_client()

    def evaluate(self, report: ResearchReport, bundles: List[PaperAnalysisBundle]) -> EvaluationResult:
        payload = {
            "report": report.model_dump(),
            "source_evidence": _compact_bundles(bundles),
        }
        prompt = "Evaluate this report against the source evidence.\n\n" + json.dumps(payload, ensure_ascii=False)[:120000]
        result = self.llm.complete_structured(
            system_prompt=SYSTEM_PROMPT,
            user_prompt=prompt,
            schema=EvaluationResult,
            retries=2,
        )
        # Hard guardrail: cannot pass if there are critical issues
        if any(i.severity == "critical" for i in result.issues):
            result.passed = False
        # Hard guardrail: empty references is a failure
        if not report.references:
            result.passed = False
            result.issues.append(
                EvaluationIssue(
                    severity="critical",
                    area="references",
                    message="Report contains no references.",
                    paper_id=None,
                )
            )
        return result
