"""Routing workflow - connects Router Agent to the right next step.

This module does not do the full research work; it decides and prepares inputs.
"""

from __future__ import annotations

from models.schemas import ReportRequest, RouterDecision
from agents.router_agent import route_request


def run_routing(request: ReportRequest) -> RouterDecision:
    return route_request(
        query=request.query,
        has_uploaded_pdfs=bool(request.uploaded_pdfs),
        max_papers=request.max_papers,
    )
