"""Pydantic schemas - shared data contracts for ResearchMind AI.

These models define how agents/tools communicate. Using structured models
prevents silent format drift and makes validation explicit.
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field


class RequestCategory(str, Enum):
    PAPER_SUMMARISATION = "paper_summarisation"
    METHODOLOGY_ANALYSIS = "methodology_analysis"
    RESEARCH_COMPARISON = "research_comparison"
    RESEARCH_GAP_IDENTIFICATION = "research_gap_identification"
    LITERATURE_REVIEW_GENERATION = "literature_review_generation"


class PaperMetadata(BaseModel):
    """Normalized paper metadata used across the system."""

    paper_id: str = Field(..., description="Stable internal ID (OpenAlex ID, DOI, or generated)")
    title: str = Field(..., min_length=1)
    authors: List[str] = Field(default_factory=list)
    abstract: str = Field(default="")
    full_text: Optional[str] = None
    publication_year: Optional[int] = None
    venue: Optional[str] = None
    doi: Optional[str] = None
    url: Optional[str] = None
    pdf_url: Optional[str] = None
    source: str = Field(default="Unknown", description="OpenAlex/Crossref/PDF Upload/Manual")
    citation_count: Optional[int] = None


class PaperAnalysisInput(BaseModel):
    """Input contract for analysis agents."""

    paper_id: str
    title: str
    authors: List[str] = Field(default_factory=list)
    abstract: str = Field(default="")
    full_text: Optional[str] = None
    publication_year: Optional[int] = None
    source: str = "Unknown"
    doi: Optional[str] = None


class PaperAnalysisOutput(BaseModel):
    """Structured output from the single-paper analysis agent."""

    paper_id: str
    title: str
    summary: str
    key_findings: List[str] = Field(default_factory=list)
    research_objectives: List[str] = Field(default_factory=list)
    methodology_summary: str
    datasets: List[str] = Field(default_factory=list)
    algorithms: List[str] = Field(default_factory=list)
    performance_metrics: List[str] = Field(default_factory=list)
    limitations: List[str] = Field(default_factory=list)
    research_gaps: List[str] = Field(default_factory=list)
    confidence_score: float = Field(default=0.5, ge=0.0, le=1.0)
    source_references: List[str] = Field(default_factory=list)


class MethodologyAnalysis(BaseModel):
    paper_id: str
    title: str
    approach_type: str = Field(default="Unknown", description="e.g., experimental, theoretical, survey")
    methodology_summary: str
    algorithms: List[str] = Field(default_factory=list)
    datasets: List[str] = Field(default_factory=list)
    tools_frameworks: List[str] = Field(default_factory=list)
    evaluation_protocol: str = Field(default="")
    key_steps: List[str] = Field(default_factory=list)
    evidence: List[str] = Field(default_factory=list, description="Quotes/points grounded in source")
    confidence_score: float = Field(default=0.5, ge=0.0, le=1.0)


class ResultsAnalysis(BaseModel):
    paper_id: str
    title: str
    results_summary: str
    metrics: List[str] = Field(default_factory=list)
    reported_scores: List[str] = Field(default_factory=list)
    comparisons_to_baselines: List[str] = Field(default_factory=list)
    statistical_significance: str = Field(default="Not reported")
    key_findings: List[str] = Field(default_factory=list)
    evidence: List[str] = Field(default_factory=list)
    confidence_score: float = Field(default=0.5, ge=0.0, le=1.0)


class LimitationsAnalysis(BaseModel):
    paper_id: str
    title: str
    limitations: List[str] = Field(default_factory=list)
    assumptions: List[str] = Field(default_factory=list)
    threats_to_validity: List[str] = Field(default_factory=list)
    generalizability_concerns: List[str] = Field(default_factory=list)
    evidence: List[str] = Field(default_factory=list)
    confidence_score: float = Field(default=0.5, ge=0.0, le=1.0)


class ResearchGapAnalysis(BaseModel):
    paper_id: str
    title: str
    stated_future_work: List[str] = Field(default_factory=list)
    inferred_gaps: List[str] = Field(default_factory=list)
    gap_evidence: List[str] = Field(default_factory=list)
    potential_directions: List[str] = Field(default_factory=list)
    confidence_score: float = Field(default=0.5, ge=0.0, le=1.0)


class PaperAnalysisBundle(BaseModel):
    """Combined per-paper analysis from parallel specialist agents."""

    paper: PaperMetadata
    methodology: Optional[MethodologyAnalysis] = None
    results: Optional[ResultsAnalysis] = None
    limitations: Optional[LimitationsAnalysis] = None
    gaps: Optional[ResearchGapAnalysis] = None
    errors: List[str] = Field(default_factory=list)


class RouterDecision(BaseModel):
    """Structured routing output."""

    category: RequestCategory
    confidence: float = Field(ge=0.0, le=1.0)
    rationale: str
    needs_paper_search: bool = True
    needs_pdf_extraction: bool = False
    needs_comparison: bool = False
    num_papers_requested: int = Field(default=5, ge=1, le=20)
    search_query: str = Field(default="", description="Optimized academic search query")


class ReportRequest(BaseModel):
    """User request entering the system."""

    query: str = Field(..., min_length=1)
    uploaded_pdfs: List[str] = Field(default_factory=list)
    max_papers: int = Field(default=5, ge=1, le=20)
    year_from: Optional[int] = None
    year_to: Optional[int] = None


class ReportSection(BaseModel):
    heading: str
    content: str


class ResearchReport(BaseModel):
    """Final report object."""

    title: str
    request_query: str
    category: RequestCategory
    executive_summary: str
    paper_summaries: List[Dict[str, Any]] = Field(default_factory=list)
    methodology_comparison: str = ""
    results_comparison: str = ""
    limitations_summary: str = ""
    research_gaps: List[str] = Field(default_factory=list)
    literature_review: str = ""
    references: List[str] = Field(default_factory=list)
    evidence_notes: List[str] = Field(default_factory=list)
    generated_markdown: str = ""


class EvaluationIssue(BaseModel):
    severity: Literal["critical", "major", "minor"]
    area: str
    message: str
    paper_id: Optional[str] = None


class EvaluationResult(BaseModel):
    passed: bool
    score: float = Field(ge=0.0, le=1.0)
    issues: List[EvaluationIssue] = Field(default_factory=list)
    feedback: str
    required_fixes: List[str] = Field(default_factory=list)


class WorkflowResult(BaseModel):
    decision: RouterDecision
    papers: List[PaperMetadata] = Field(default_factory=list)
    analyses: List[PaperAnalysisBundle] = Field(default_factory=list)
    report: Optional[ResearchReport] = None
    evaluation: Optional[EvaluationResult] = None
    revision_count: int = 0
    warnings: List[str] = Field(default_factory=list)
