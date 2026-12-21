"""Shared pytest setup: make `import sql_agent` work from the tests folder."""
import sys
from pathlib import Path

# Put the lab's root folder on Python's import path.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
