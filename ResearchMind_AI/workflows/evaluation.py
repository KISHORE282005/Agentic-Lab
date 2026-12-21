"""Evaluation workflow (Evaluator-Optimizer loop).

Flow:
  generate report -> evaluate -> if fail and attempts remain: regenerate with feedback.
Max 2 revision attempts (so up to 3 generations total).
"""

from __future__ import annotations

import logging
from typing import List, Tuple

from agents.evaluator_agent import EvaluatorAgent
from agents.report_agent import ReportGeneratorAgent
from config.settings import settings
from models.schemas import EvaluationResult, PaperAnalysisBundle, ReportRequest, ResearchReport, RouterDecision

logger = logging.getLogger(__name__)


def run_evaluator_optimizer(
    request: ReportRequest,
    decision: RouterDecision,
    bundles: List[PaperAnalysisBundle],
    max_attempts: int | None = None,
) -> Tuple[ResearchReport, EvaluationResult, int]:
    max_attempts = settings.max_revision_attempts if max_attempts is None else max_attempts
    generator = ReportGeneratorAgent()
    evaluator = EvaluatorAgent()

    feedback: EvaluationResult | None = None
    report: ResearchReport | None = None
    evaluation: EvaluationResult | None = None

    # attempt 0 = initial generation, then up to max_attempts revisions
    for attempt in range(max_attempts + 1):
        logger.info("Report generation attempt %s (max revisions=%s)", attempt + 1, max_attempts)
        report = generator.generate(request=request, decision=decision, bundles=bundles, evaluation_feedback=feedback)
        evaluation = evaluator.evaluate(report=report, bundles=bundles)
        logger.info("Evaluation passed=%s score=%.2f", evaluation.passed, evaluation.score)
        if evaluation.passed:
            return report, evaluation, attempt
        feedback = evaluation
        if attempt >= max_attempts:
            break

    assert report is not None and evaluation is not None
    return report, evaluation, max_attempts
