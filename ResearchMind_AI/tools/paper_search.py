"""Paper search tools (OpenAlex + Crossref).

These are TOOLS (normal Python functions), not LLM agents.
They fetch real metadata from public APIs.
"""

from __future__ import annotations

import logging
import re
from typing import List, Optional

import httpx

from config.settings import settings
from models.schemas import PaperMetadata

logger = logging.getLogger(__name__)

OPENALEX_BASE = "https://api.openalex.org"
CROSSREF_BASE = "https://api.crossref.org/works"


def _reconstruct_abstract(inverted_index: Optional[dict]) -> str:
    """OpenAlex stores abstracts as inverted index; reconstruct to plain text."""
    if not inverted_index:
        return ""
    # inverted_index: {word: [positions]}
    positions: dict[int, str] = {}
    for word, idxs in inverted_index.items():
        for idx in idxs:
            positions[idx] = word
    return " ".join(positions[i] for i in sorted(positions))


def _safe_authors(authorships: list) -> List[str]:
    names: List[str] = []
    for a in authorships or []:
        author = (a or {}).get("author") or {}
        name = author.get("display_name")
        if name:
            names.append(name)
    return names


def search_openalex(
    query: str,
    max_results: int = 5,
    year_from: Optional[int] = None,
    year_to: Optional[int] = None,
) -> List[PaperMetadata]:
    """Search OpenAlex for papers. Returns normalized PaperMetadata list."""
    params: dict = {
        "search": query,
        "per-page": max(1, min(max_results, 25)),
        "select": "id,display_name,authorships,abstract_inverted_index,publication_year,primary_location,doi,cited_by_count,open_access",
    }
    filters = []
    if year_from:
        filters.append(f"from_publication_date:{year_from}-01-01")
    if year_to:
        filters.append(f"to_publication_date:{year_to}-12-31")
    if filters:
        params["filter"] = ",".join(filters)
    if settings.openalex_mailto:
        params["mailto"] = settings.openalex_mailto

    headers = {"User-Agent": "ResearchMindAI/0.1 (mailto:{})".format(settings.openalex_mailto or "unset")}
    logger.info("Searching OpenAlex: %s", query)
    resp = httpx.get(f"{OPENALEX_BASE}/works", params=params, headers=headers, timeout=settings.request_timeout)
    resp.raise_for_status()
    payload = resp.json()
    results: List[PaperMetadata] = []
    for item in payload.get("results", []):
        primary = item.get("primary_location") or {}
        source = (primary.get("source") or {}).get("display_name")
        pdf_url = primary.get("pdf_url") or ((item.get("open_access") or {}).get("oa_url"))
        landing = primary.get("landing_page_url")
        doi = item.get("doi")
        if doi:
            doi = doi.replace("https://doi.org/", "")
        paper_id = (item.get("id") or "").replace("https://openalex.org/", "") or (doi or "")
        if not paper_id:
            continue
        title = item.get("display_name") or "Untitled"
        results.append(
            PaperMetadata(
                paper_id=paper_id,
                title=title,
                authors=_safe_authors(item.get("authorships") or []),
                abstract=_reconstruct_abstract(item.get("abstract_inverted_index")),
                publication_year=item.get("publication_year"),
                venue=source,
                doi=doi,
                url=landing or item.get("id"),
                pdf_url=pdf_url,
                source="OpenAlex",
                citation_count=item.get("cited_by_count"),
            )
        )
    return results


def get_openalex_work(openalex_id: str) -> Optional[PaperMetadata]:
    """Fetch a single work by OpenAlex ID (e.g., W2741809807)."""
    oid = openalex_id.replace("https://openalex.org/", "")
    headers = {"User-Agent": "ResearchMindAI/0.1"}
    resp = httpx.get(f"{OPENALEX_BASE}/works/{oid}", headers=headers, timeout=settings.request_timeout)
    if resp.status_code == 404:
        return None
    resp.raise_for_status()
    item = resp.json()
    primary = item.get("primary_location") or {}
    source = (primary.get("source") or {}).get("display_name")
    doi = item.get("doi")
    if doi:
        doi = doi.replace("https://doi.org/", "")
    return PaperMetadata(
        paper_id=oid,
        title=item.get("display_name") or "Untitled",
        authors=_safe_authors(item.get("authorships") or []),
        abstract=_reconstruct_abstract(item.get("abstract_inverted_index")),
        publication_year=item.get("publication_year"),
        venue=source,
        doi=doi,
        url=(primary.get("landing_page_url") or item.get("id")),
        pdf_url=primary.get("pdf_url") or ((item.get("open_access") or {}).get("oa_url")),
        source="OpenAlex",
        citation_count=item.get("cited_by_count"),
    )


def search_crossref(query: str, max_results: int = 5) -> List[PaperMetadata]:
    """Search Crossref works. Useful for DOI/metadata enrichment."""
    params = {"query": query, "rows": max(1, min(max_results, 25))}
    headers = {"User-Agent": f"ResearchMindAI/0.1 (mailto:{settings.openalex_mailto or 'unset'})"}
    logger.info("Searching Crossref: %s", query)
    resp = httpx.get(CROSSREF_BASE, params=params, headers=headers, timeout=settings.request_timeout)
    resp.raise_for_status()
    items = ((resp.json().get("message") or {}).get("items") or [])
    results: List[PaperMetadata] = []
    for item in items:
        title_list = item.get("title") or []
        title = title_list[0] if title_list else "Untitled"
        authors = []
        for a in item.get("author") or []:
            name = " ".join(x for x in [a.get("given"), a.get("family")] if x).strip()
            if name:
                authors.append(name)
        year = None
        issued = ((item.get("issued") or {}).get("date-parts") or [[None]])[0]
        if issued and issued[0]:
            year = int(issued[0])
        doi = item.get("DOI")
        abstract = re.sub("<[^<]+?>", "", item.get("abstract") or "").strip()
        results.append(
            PaperMetadata(
                paper_id=doi or item.get("URL") or title,
                title=title,
                authors=authors,
                abstract=abstract,
                publication_year=year,
                venue=(item.get("container-title") or [None])[0],
                doi=doi,
                url=item.get("URL"),
                pdf_url=None,
                source="Crossref",
                citation_count=item.get("is-referenced-by-count"),
            )
        )
    return results


def search_papers(
    query: str,
    max_results: int = 5,
    year_from: Optional[int] = None,
    year_to: Optional[int] = None,
) -> List[PaperMetadata]:
    """Primary search function. Uses OpenAlex first, falls back to Crossref."""
    try:
        papers = search_openalex(query=query, max_results=max_results, year_from=year_from, year_to=year_to)
        if papers:
            return papers
        logger.warning("OpenAlex returned no results, falling back to Crossref.")
    except Exception as exc:
        logger.warning("OpenAlex search failed (%s). Falling back to Crossref.", exc)
    try:
        return search_crossref(query=query, max_results=max_results)
    except Exception as exc:
        logger.error("Crossref fallback failed: %s", exc)
        raise


if __name__ == "__main__":
    from config.settings import setup_logging
    setup_logging()
    papers = search_papers("transformer neural networks", max_results=3)
    for p in papers:
        print(p.paper_id, "|", p.publication_year, "|", p.title[:80])
