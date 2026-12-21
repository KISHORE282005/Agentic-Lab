"""Parallelization workflow.

Runs independent specialist analyses concurrently per paper using asyncio.
Safe to parallelize: Methodology/Results/Limitations/Gap agents read the same
paper input but do not depend on each other's outputs.
Not parallelized: routing -> search/extraction -> analysis (depends on papers),
and report generation/evaluation (depends on analyses).
"""

from __future__ import annotations

import asyncio
import logging
from typing import List

from agents.methodology_agent import MethodologyAgent
from agents.results_agent import ResultsAgent
from agents.limitations_agent import LimitationsAgent
from agents.research_gap_agent import ResearchGapAgent
from models.schemas import PaperAnalysisBundle, PaperAnalysisInput, PaperMetadata

logger = logging.getLogger(__name__)


def _to_input(paper: PaperMetadata) -> PaperAnalysisInput:
    return PaperAnalysisInput(
        paper_id=paper.paper_id,
        title=paper.title,
        authors=paper.authors,
        abstract=paper.abstract or "",
        full_text=paper.full_text,
        publication_year=paper.publication_year,
        source=paper.source,
        doi=paper.doi,
    )


async def _run_agent(name: str, fn, paper_input: PaperAnalysisInput):
    try:
        return await asyncio.to_thread(fn, paper_input)
    except Exception as exc:
        logger.exception("%s failed for %s: %s", name, paper_input.paper_id, exc)
        return exc


async def analyze_paper_parallel(paper: PaperMetadata) -> PaperAnalysisBundle:
    """Analyze a single paper with 4 specialist agents concurrently."""
    paper_input = _to_input(paper)
    methodology_agent = MethodologyAgent()
    results_agent = ResultsAgent()
    limitations_agent = LimitationsAgent()
    gap_agent = ResearchGapAgent()

    m_task = _run_agent("MethodologyAgent", methodology_agent.analyze, paper_input)
    r_task = _run_agent("ResultsAgent", results_agent.analyze, paper_input)
    l_task = _run_agent("LimitationsAgent", limitations_agent.analyze, paper_input)
    g_task = _run_agent("ResearchGapAgent", gap_agent.analyze, paper_input)

    m_res, r_res, l_res, g_res = await asyncio.gather(m_task, r_task, l_task, g_task)

    bundle = PaperAnalysisBundle(paper=paper)
    for name, res, attr in [
        ("MethodologyAgent", m_res, "methodology"),
        ("ResultsAgent", r_res, "results"),
        ("LimitationsAgent", l_res, "limitations"),
        ("ResearchGapAgent", g_res, "gaps"),
    ]:
        if isinstance(res, Exception):
            bundle.errors.append(f"{name}: {res}")
        else:
            setattr(bundle, attr, res)
    return bundle


async def analyze_papers_parallel(papers: List[PaperMetadata], concurrency_limit: int = 3) -> List[PaperAnalysisBundle]:
    """Analyze multiple papers. Limits concurrency to avoid API rate spikes."""
    sem = asyncio.Semaphore(concurrency_limit)

    async def guarded(p: PaperMetadata) -> PaperAnalysisBundle:
        async with sem:
            return await analyze_paper_parallel(p)

    tasks = [guarded(p) for p in papers]
    return await asyncio.gather(*tasks)


def run_parallel_analysis(papers: List[PaperMetadata], concurrency_limit: int = 3) -> List[PaperAnalysisBundle]:
    """Sync entrypoint for Streamlit/non-async callers."""
    return asyncio.run(analyze_papers_parallel(papers, concurrency_limit=concurrency_limit))
