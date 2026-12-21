# ResearchMind AI

ResearchMind AI is a multi-agent academic research assistant built with Python, Groq, Pydantic, OpenAlex, Crossref, PyMuPDF, Pandas, asyncio, SQLite, and Streamlit.

## Features

- Router Agent classifies research requests into five workflows.
- Paper search tool retrieves real metadata from OpenAlex with Crossref fallback.
- PDF extraction tool reads uploaded PDFs with PyMuPDF.
- Four specialist agents run concurrently: Methodology, Results, Limitations, Research Gap.
- Report Generator and Evaluator Agent implement an evaluator-optimizer loop with max 2 revisions.
- Streamlit UI, SQLite research history, and downloadable Markdown reports.

## Architecture

- **Agents** are LLM reasoning components (Router, PaperAnalysis, Methodology, Results, Limitations, ResearchGap, Report, Evaluator).
- **Tools** are deterministic Python functions (paper_search, pdf_extractor, paper_comparison, database).
- **Workflows** coordinate agents and tools (routing, parallelization, evaluation).
- **Schemas** define structured data contracts passed between components.

## Setup (Windows / VS Code PowerShell)

```powershell
cd D:\Agentic_Ai\ResearchMind_AI
uv venv
.\.venv\Scripts\Activate.ps1
uv sync --extra dev
```

Copy `.env.example` to `.env` and add your Groq API key:

```powershell
Copy-Item .env.example .env
notepad .env
```

Never commit `.env`.

## Run

Streamlit UI:

```powershell
streamlit run app.py
```

CLI:

```powershell
python main.py "compare transformer and CNN methods for medical image segmentation" --max-papers 3
```

With uploaded/local PDFs:

```powershell
python main.py "analyze these papers" --max-papers 2 --pdf "C:\path\to\paper.pdf"
```

## Tests

```powershell
python -m pytest -q
```

## Notes on factual reliability

The system does not fabricate citations. It only uses metadata and text provided by OpenAlex, Crossref, and uploaded PDFs. The evaluator explicitly rejects reports containing unsupported critical issues or empty references. However, always verify generated reports against the original papers before academic use.

## Deployment

For local deployment, run `streamlit run app.py --server.port 8501`. For container/cloud deployment, install dependencies from `pyproject.toml`, set `GROQ_API_KEY` as a secret environment variable, and expose port 8501.
