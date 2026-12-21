"""Streamlit UI for ResearchMind AI."""

from __future__ import annotations

import tempfile
from pathlib import Path

import streamlit as st

from config.settings import BASE_DIR, setup_logging
from main import run_workflow
from models.schemas import ReportRequest
from tools.database import get_run, list_runs
from tools.paper_comparison import build_comparison_table

setup_logging()
st.set_page_config(page_title="ResearchMind AI", page_icon="R", layout="wide")

st.title("ResearchMind AI")
st.caption("Multi-agent academic research assistant")

with st.sidebar:
    st.header("History")
    runs = list_runs(limit=15)
    if not runs:
        st.write("No saved runs yet.")
    else:
        for r in runs:
            if st.button(f"#{r['id']} {r['query'][:40]}", key=f"run-{r['id']}"):
                st.session_state["selected_run"] = r["id"]

selected = st.session_state.get("selected_run")
if selected:
    data = get_run(int(selected))
    if data:
        st.subheader(f"Saved report #{selected}")
        st.markdown(data["report_markdown"] or "")
        st.stop()

st.header("New research request")
query = st.text_area("Research question or topic", height=100, placeholder="e.g., Compare transformer and CNN methods for medical image segmentation")
col1, col2 = st.columns(2)
with col1:
    max_papers = st.number_input("Maximum papers", min_value=1, max_value=20, value=3)
with col2:
    year_from = st.number_input("Year from (optional)", min_value=0, max_value=2100, value=0)
year_to = st.number_input("Year to (optional)", min_value=0, max_value=2100, value=0)

uploaded = st.file_uploader("Upload academic PDFs (optional)", type=["pdf"], accept_multiple_files=True)
pdf_paths: list[str] = []
if uploaded:
    upload_dir = Path(tempfile.gettempdir()) / "researchmind_uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)
    for f in uploaded:
        path = upload_dir / f.name
        path.write_bytes(f.getbuffer())
        pdf_paths.append(str(path))

if st.button("Run ResearchMind AI", type="primary"):
    if not query.strip() and not pdf_paths:
        st.warning("Enter a research question or upload at least one PDF.")
    else:
        with st.spinner("Running agents..."):
            req = ReportRequest(
                query=query.strip() or "Analyze uploaded papers",
                uploaded_pdfs=pdf_paths,
                max_papers=int(max_papers),
                year_from=int(year_from) if year_from else None,
                year_to=int(year_to) if year_to else None,
            )
            result = run_workflow(req)
        st.session_state["result"] = result.model_dump(mode="json")

if "result" in st.session_state:
    r = st.session_state["result"]
    st.success("Workflow complete")
    st.subheader("Routing decision")
    st.json(r["decision"])

    if r.get("warnings"):
        st.warning("\n".join(r["warnings"]))

    st.subheader("Retrieved papers")
    for p in r.get("papers", []):
        with st.expander(f"{p['title']} ({p.get('publication_year') or 'n.d.'})"):
            st.write(f"ID: {p['paper_id']}")
            st.write(f"Source: {p['source']}")
            st.write(f"DOI: {p.get('doi') or 'N/A'}")
            st.write(f"URL: {p.get('url') or 'N/A'}")
            st.write(f"Abstract: {(p.get('abstract') or '')[:1200]}")

    st.subheader("Comparison table")
    # Rebuild from dumped bundles for display
    from models.schemas import PaperAnalysisBundle
    bundles = [PaperAnalysisBundle.model_validate(b) for b in r.get("analyses", [])]
    if bundles:
        st.dataframe(build_comparison_table(bundles), use_container_width=True)
    else:
        st.write("No analysis bundles available.")

    if r.get("report"):
        st.subheader("Generated report")
        st.markdown(r["report"]["generated_markdown"])
        report_bytes = r["report"]["generated_markdown"].encode("utf-8")
        st.download_button("Download report (.md)", data=report_bytes, file_name="researchmind_report.md")

    if r.get("evaluation"):
        st.subheader("Evaluation")
        st.json(r["evaluation"])
        st.write(f"Revisions used: {r.get('revision_count', 0)}")
