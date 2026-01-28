"""
agents/state.py
Defines the central state schema for the Conservation Agent.

This file implements the 'ConservationAgentState' required in Part 2.1 of the assignment.
It uses Pydantic for strict validation of LLM outputs (Query Analysis, Tool Selection)
and TypedDict for the main graph state to ensure high-performance routing.
"""

import operator
from typing import Annotated, List, Dict, Any, Optional, TypedDict, Union
from pydantic import BaseModel, Field

# langchain-core is required for the message history
from langchain_core.messages import BaseMessage
# add_messages is the reducer function that appends new messages to the history
from langgraph.graph.message import add_messages

# --- Pydantic Models for Structured Data Validation ---
# These models are used to structure the output of specific nodes (Node 1 & Node 3).

class QueryAnalysis(BaseModel):
    """
    Structured output from Node 1: Query Processing.
    Maps to Assignment Requirement Part 2.2 -> Node 1 Output[cite: 74].
    """
    primary_intent: str = Field(
        description="Classified intent (e.g., 'species_info', 'threat_analysis', 'funding_analysis')"
    )
    entities: List[str] = Field(
        default_factory=list, 
        description="Extracted entities (e.g., ['Javan Rhino', 'Indonesia'])"
    )
    timeframe: Optional[str] = Field(
        default=None, 
        description="Specific timeframe mentioned in query (e.g., '2024', 'last 5 years')"
    )
    confidence_score: float = Field(
        description="Confidence level of the intent classification (0.0 to 1.0)"
    )

class ToolSelection(BaseModel):
    """
    Structured output from Node 3: Tool Selection.
    Maps to Assignment Requirement Part 2.2 -> Node 3 Output[cite: 84].
    """
    tool_name: str = Field(
        description="The exact function name of the tool to execute (e.g., 'analyze_funding')"
    )
    tool_arguments: Dict[str, Any] = Field(
        default_factory=dict, 
        description="Dictionary of arguments matching the tool's signature"
    )
    reasoning: str = Field(
        description="Brief explanation of why this tool was selected"
    )

# --- Main Graph State ---

class ConservationAgentState(TypedDict):
    """
    The Master State object that persists through the LangGraph workflow.
    
    Fields map directly to Assignment Part 2.1 [cite: 56-63].
    """

    # --- Conversation History ---
    # Maps to 'conversation_history' in assignment.
    # Uses 'add_messages' to automatically append new interactions (Human/AI/Tool).
    messages: Annotated[List[BaseMessage], add_messages]

    # --- Input Data ---
    # Maps to 'query' in assignment[cite: 57].
    query: str
    
    # --- Node 1 Output: Structured Understanding ---
    # Holds the validated output from Query Processing.
    query_analysis: Optional[QueryAnalysis]

    # --- Node 2 Output: Retrieval Data ---
    # Maps to 'retrieved_data' in assignment[cite: 60].
    # List of dictionaries containing content and metadata from the report.
    retrieved_documents: List[Dict[str, Any]]
    
    # --- Node 3 Output: Tooling Decision ---
    # Maps to 'current_tool' in assignment[cite: 59].
    selected_tool: Optional[ToolSelection]
    
    # --- Node 4 Output: Execution Results ---
    # Stores the raw result returned by the Python tool function.
    # UPDATED: Accumulate results instead of overwriting [Fixes Multi-Entity Bug]
    tool_output: Annotated[List[Any], operator.add]
    
    # --- Node 5 Output: Final Analysis ---
    # Maps to 'analysis_result' in assignment[cite: 61].
    analysis_result: Optional[str]
    
    # --- State Tracking & Control Flow ---
    # Maps to 'action_taken' in assignment[cite: 62].
    last_action: str
    
    # Maps to 'next_action' in assignment[cite: 63].
    next_action: str
    
    # --- Loop Control (Critical for Part 2.3) ---
    # Tracks iterations for the "Loop if more tools needed (max 3)" rule.
    loop_step: int
    
    # --- Error Handling ---
    # Stores error messages for graceful degradation/fallback [cite: 191-197].
    error: Optional[str]