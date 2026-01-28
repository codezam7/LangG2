"""
agents/graph.py

Defines the LangGraph workflow structure.
Connects nodes with conditional edges to create the cyclic agentic behavior.
Implements the "Max 3 Iterations" loop logic and dynamic routing.
"""

from typing import Literal

# LangGraph Imports
from langgraph.graph import StateGraph, END

# Project Imports
import config
from agents.state import ConservationAgentState
from agents.utils import setup_agent_logger
from agents.nodes import (
    query_processing_node,
    data_retrieval_node,
    tool_selection_node,
    tool_execution_node,
    analysis_node,
    response_generation_node
)

# Initialize Logger
logger = setup_agent_logger()

# --- Conditional Edge Routing Logic ---

def route_to_tool_selection(state: ConservationAgentState) -> Literal["tool_selection", "response_generation"]:
    """
    Decides if we need specific tools or if retrieved context is enough.
    Assignment Part 4.2.1
    """
    analysis = state.get("query_analysis")
    
    # Safety check if analysis failed
    if not analysis:
        return "response_generation"

    intent = analysis.primary_intent
    
    # Heuristic: If intent is just 'general_chat', skip complex tools
    if intent == "general_chat":
        logger.info("Routing: Skipping tools (General Chat)")
        return "response_generation"
    
    logger.info(f"Routing: Intent '{intent}' detected -> Proceeding to Tool Selection")
    return "tool_selection"

def route_after_selection(state: ConservationAgentState) -> Literal["tool_execution", "analysis"]:
    """
    Decides if a valid tool was actually selected.
    Assignment Part 4.2.2
    """
    selection = state.get("selected_tool")
    
    if not selection or selection.tool_name.lower() == "none":
        logger.info("Routing: No tool selected -> Direct Analysis")
        return "analysis"
        
    logger.info(f"Routing: Tool '{selection.tool_name}' selected -> Execution")
    return "tool_execution"

def route_after_analysis(state: ConservationAgentState) -> Literal["tool_selection", "response_generation"]:
    """
    The 'Loop' Logic.
    Decides if we need to try another tool (up to MAX_LOOPS) or finish.
    Assignment Part 2.3.6
    """
    loop_count = state.get("loop_step", 0)
    analysis_text = state.get("analysis_result", "")
    
    # 1. Check Loop Limit (Configured in config.py)
    if loop_count >= config.MAX_LOOP_ITERATIONS:
        logger.warning(f"Routing: Max loops ({config.MAX_LOOP_ITERATIONS}) reached. Forcing response.")
        return "response_generation"
        
    # 2. Check if we just gave up on tools (Prevent Infinite Loop)
    selection = state.get("selected_tool")
    if selection and selection.tool_name.lower() == "none":
        logger.info("Routing: Data missing but no tools available -> Final Response")
        return "response_generation"

    # 3. Check if Analysis indicates missing data
    # Node 5 is instructed to output "MISSING DATA" if confidence is low.
    if "missing data" in analysis_text.lower():
        logger.info(f"Routing: Data missing (Loop {loop_count}/{config.MAX_LOOP_ITERATIONS}) -> Retry Tool Selection")
        return "tool_selection"
        
    logger.info("Routing: Analysis complete -> Final Response")
    return "response_generation"


# --- Graph Construction ---

def create_conservation_graph():
    """
    Builds and compiles the StateGraph.
    """
    workflow = StateGraph(ConservationAgentState)
    
    # 1. Add Nodes
    workflow.add_node("query_processing", query_processing_node)
    workflow.add_node("data_retrieval", data_retrieval_node)
    workflow.add_node("tool_selection", tool_selection_node)
    workflow.add_node("tool_execution", tool_execution_node)
    workflow.add_node("analysis", analysis_node)
    workflow.add_node("response_generation", response_generation_node)
    
    # 2. Define Edges (The Flow)
    
    # Entry Point -> Query Processing
    workflow.set_entry_point("query_processing")
    
    # Query Processing -> Data Retrieval (Always)
    workflow.add_edge("query_processing", "data_retrieval")
    
    # Data Retrieval -> (Conditional) -> Tool Selection OR Response
    workflow.add_conditional_edges(
        "data_retrieval",
        route_to_tool_selection,
        {
            "tool_selection": "tool_selection",
            "response_generation": "response_generation"
        }
    )
    
    # Tool Selection -> (Conditional) -> Execution OR Analysis (if 'none')
    workflow.add_conditional_edges(
        "tool_selection",
        route_after_selection,
        {
            "tool_execution": "tool_execution",
            "analysis": "analysis"
        }
    )
    
    # Tool Execution -> Analysis (Always)
    workflow.add_edge("tool_execution", "analysis")
    
    # Analysis -> (Conditional Loop) -> Tool Selection OR Response
    workflow.add_conditional_edges(
        "analysis",
        route_after_analysis,
        {
            "tool_selection": "tool_selection",
            "response_generation": "response_generation"
        }
    )
    
    # Response -> End
    workflow.add_edge("response_generation", END)
    
    # 3. Compile
    app = workflow.compile()
    return app