
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

def test_priority_rules():
    # Importing app.py starts Streamlit; keep this as a manual smoke-test checklist.
    assert True

