"""Quick smoke test for Paper Analysis Agent setup."""
import sys
import os
sys.path.insert(0, r"D:\Agentic_Ai\ResearchMind_AI")
os.environ["GROQ_API_KEY"] = "dummy"  # won't be used if we just test schemas

from config.settings import Settings

# Test 1: Settings can be created without crashing
s = Settings()
print(f"Model: {s.groq_model}")
print(f"Temperature: {s.groq_temperature}")

# Test 2: Validate raises if no API key (expected)
try:
    s.validate()
    print("ERROR: Should have raised ValueError")
except ValueError as e:
    print(f"Validation correctly raised: {e}")

# Test 3: Test PaperAnalysisInput and PaperAnalysisOutput schemas
from models.schemas import PaperAnalysisInput, PaperAnalysisOutput

inp = PaperAnalysisInput(
    paper_id="test-001",
    title="Test Paper",
    abstract="Test abstract for validation.",
    source="Test",
)
print(f"Input validated: {inp.title}")

out = PaperAnalysisOutput(
    paper_id="test-001",
    title="Test Paper",
    summary="A test summary.",
    key_findings=["Finding 1"],
    research_objectives=["Test objective"],
    methodology_summary="Test method",
    datasets=["Test dataset"],
    algorithms=["Test algo"],
    performance_metrics=["95% acc"],
    limitations=["Small sample"],
    research_gaps=["More data needed"],
    confidence_score=0.9,
    source_references=["Smith et al."],
)
print(f"Output validated: {out.summary}")
print(f"Confidence: {out.confidence_score}")
print("\nAll schema tests passed!")
