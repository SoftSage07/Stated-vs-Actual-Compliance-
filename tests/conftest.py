"""
conftest.py — pytest configuration for the test suite.

Adds the project root to sys.path so that all project modules
(tools, evaluator, agent, scenarios, etc.) can be imported directly
from within the tests/ subdirectory without any package installation.
"""

import sys
from pathlib import Path

# Insert the project root (parent of tests/) at the front of sys.path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
