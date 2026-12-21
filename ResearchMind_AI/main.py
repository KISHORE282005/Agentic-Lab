"""End-to-end ResearchMind AI workflow (normal Python orchestration).

This is the main coordinator (not an LLM agent). It calls:
- Router Agent (LLM) to classify request
- Paper search tool (API) to fetch papers
- PDF extractor tool (local) for uploaded/provided PDFs
- Parallel analysis workflow (LLM agents, asyncio)
- Evaluator-Optimizer workflow (LLM agents)
- Database tool to save history
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import List

from config.settings import setup_logging
from models.schemas import PaperAnalysisBundle, PaperMetadata, ReportRequest, WorkflowResult
from tools.database import init_db, save_run
from tools.paper_search import get_openalex_work, search_papers
from tools.pdf_extractor import safe_extract_text
from workflows.evaluation import run_evaluator_optimizer
from workflows.parallelization import run_parallel_analysis
from workflows.routing import run_routing

logger = logging.getLogger(__name__)


def _papers_from_uploaded_pdfs(paths: List[str]) -> List[PaperMetadata]:
    papers: List[PaperMetadata] = []
    for i, p in enumerate(paths, start=1):
        path = Path(p)
        if not path.exists():
            logger.warning("Uploaded PDF not found: %s", p)
            continue
        text = safe_extract_text(path)
        papers.append(
            PaperMetadata(
                paper_id=f"upload-{i}-{path.stem}",
                title=path.stem.replace("_", " ").replace("-", " ").strip() or path.name,
                authors=[],
                abstract=text[:1500],  # use first part as abstract surrogate
                full_text=text,
                source="PDF Upload",
                url=str(path),
            )
        )
    return papers


def _resolve_paper_inputs(request: ReportRequest, decision) -> List[PaperMetadata]:
    papers: List[PaperMetadata] = []
    # Uploaded PDFs first (explicit user evidence)
    if request.uploaded_pdfs:
        papers.extend(_papers_from_uploaded_pdfs(request.uploaded_pdfs))

    # Search online if needed and we still need more papers
    remaining = max(0, request.max_papers - len(papers))
    if decision.needs_paper_search and remaining > 0:
        try:
            found = search_papers(
                query=decision.search_query or request.query,
                max_results=remaining,
                year_from=request.year_from,
                year_to=request.year_to,
            )
            # Avoid duplicates by paper_id
            seen = {p.paper_id for p in papers}
            for p in found:
                if p.paper_id not in seen:
                    papers.append(p)
                    seen.add(p.paper_id)
        except Exception as exc:
            logger.error("Paper search failed: %s", exc)

    # For papers with PDF URL but no full text, we don't auto-download by default (cost/time).
    # We use abstract/metadata; PDF extraction is used when user uploads PDFs or provides local files.
    return papers[: request.max_papers]


def run_workflow(request: ReportRequest) -> WorkflowResult:
    init_db()
    decision = run_routing(request)
    logger.info("Routing decision: %s (%.2f)", decision.category.value, decision.confidence)

    papers = _resolve_paper_inputs(request, decision)
    if not papers:
        return WorkflowResult(
            decision=decision,
            papers=[],
            analyses=[],
            report=None,
            evaluation=None,
            warnings=["No papers found or provided. Try a different query or upload PDFs."],
        )

    analyses: List[PaperAnalysisBundle] = run_parallel_analysis(papers, concurrency_limit=3)
    report, evaluation, revision_count = run_evaluator_optimizer(request, decision, analyses)

    # Persist
    try:
        save_run(
            query=request.query,
            category=decision.category.value,
            papers=[p.model_dump() for p in papers],
            report_markdown=report.generated_markdown,
            report_json=report.model_dump(),
            evaluation_json=evaluation.model_dump(),
        )
    except Exception as exc:
        logger.error("Failed to save run to DB: %s", exc)

    return WorkflowResult(
        decision=decision,
        papers=papers,
        analyses=analyses,
        report=report,
        evaluation=evaluation,
        revision_count=revision_count,
        warnings=[],
    )


def main() -> None:
    setup_logging()
    parser = argparse.ArgumentParser(description="ResearchMind AI CLI")
    parser.add_argument("query", help="Research question/topic")
    parser.add_argument("--max-papers", type=int, default=3)
    parser.add_argument("--pdf", action="append", default=[], help="Path to local PDF (repeatable)")
    parser.add_argument("--year-from", type=int, default=None)
    parser.add_argument("--year-to", type=int, default=None)
    args = parser.parse_args()

    req = ReportRequest(
        query=args.query,
        uploaded_pdfs=args.pdf,
        max_papers=args.max_papers,
        year_from=args.year_from,
        year_to=args.year_to,
    )
    result = run_workflow(req)
    print(json.dumps(result.model_dump(mode="json"), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
