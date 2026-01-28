"""
agents/__init__.py

Exposes the key components of the agents package.
This allows for cleaner imports in main.py (e.g., 'from agents import create_conservation_graph').
"""

from .state import ConservationAgentState
from .graph import create_conservation_graph

# Defines what gets imported when someone runs 'from agents import *'
__all__ = ["ConservationAgentState", "create_conservation_graph"]