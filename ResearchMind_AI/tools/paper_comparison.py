"""Paper comparison tool - builds pandas comparison tables from analysis bundles."""

from __future__ import annotations

from typing import List

import pandas as pd

from models.schemas import PaperAnalysisBundle


def build_comparison_table(bundles: List[PaperAnalysisBundle]) -> pd.DataFrame:
    rows = []
    for b in bundles:
        p = b.paper
        m = b.methodology
        r = b.results
        l = b.limitations
        g = b.gaps
        rows.append(
            {
                "Paper ID": p.paper_id,
                "Title": p.title,
                "Year": p.publication_year,
                "Authors": ", ".join(p.authors[:4]) + (" et al." if len(p.authors) > 4 else ""),
                "Source": p.source,
                "Method/Approach": (m.approach_type if m else ""),
                "Algorithms": "; ".join((m.algorithms if m else [])[:5]),
                "Datasets": "; ".join((m.datasets if m else [])[:5]),
                "Metrics": "; ".join((r.metrics if r else [])[:5]),
                "Key Results": "; ".join((r.reported_scores if r else [])[:4]),
                "Limitations": "; ".join((l.limitations if l else [])[:3]),
                "Research Gaps": "; ".join(((g.stated_future_work + g.inferred_gaps) if g else [])[:3]),
                "DOI/URL": p.doi or p.url or "",
            }
        )
    return pd.DataFrame(rows)


def comparison_to_markdown(bundles: List[PaperAnalysisBundle]) -> str:
    df = build_comparison_table(bundles)
    if df.empty:
        return "No papers to compare."
    # Keep markdown table readable
    display = df.copy()
    for col in ["Title", "Algorithms", "Datasets", "Metrics", "Key Results", "Limitations", "Research Gaps"]:
        if col in display.columns:
            display[col] = display[col].astype(str).str.slice(0, 80)
    return display.to_markdown(index=False)
