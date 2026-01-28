"""
agents/nodes.py

Implements the 6 core nodes for the Conservation Agent workflow.
UPDATED: Uses Gemini 1.5 Pro, Centralized Logging, and Robust Error Handling.
"""

import json
from typing import Dict, Any

# --- Groq & LangChain Imports ---
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate

# --- Project Imports ---
from agents.state import ConservationAgentState, QueryAnalysis, ToolSelection
from agents.utils import setup_agent_logger, load_json_data
from agents.tools import (
    retrieve_species_info,
    analyze_threats,
    analyze_funding,
    get_migration_data,
    compare_conservation_metrics,
    predict_recovery_success
)
import config
# --- Configuration ---
logger = setup_agent_logger()

# Initialize Groq
# Ensure GROQ_API_KEY is loaded in main.py via load_env_config()
llm = ChatGroq(
    model=config.LLM_MODEL_NAME,        # "llama-3.3-70b-versatile"
    temperature=config.LLM_TEMPERATURE, # 0
    max_retries=config.LLM_MAX_RETRIES, # 3
)

# --- Node 1: Query Processing ---
def query_processing_node(state: ConservationAgentState) -> Dict[str, Any]:
    """
    Node 1: Analyzes the user's natural language query to understand Intent and Entities.
    """
    logger.info(f"--- [Node 1] Processing Query: {state['query']} ---")
    
    # 1. Define the parsing LLM
    structured_llm = llm.with_structured_output(QueryAnalysis)
    
    # 2. Construct the prompt
    system_prompt = """
    You are an expert intent classifier for a Conservation AI Agent.
    Analyze the user's query and extract the following:
    1. Primary Intent (species_info, threat_analysis, funding_analysis, migration_lookup, comparison, recovery_prediction, general_chat)
    2. Entities (List of species names, regions, or organizations)
    3. Timeframe (if mentioned)
    
    Current Year: 2024
    """
    
    # 3. Invoke LLM
    try:
        analysis: QueryAnalysis = structured_llm.invoke([
            SystemMessage(content=system_prompt),
            HumanMessage(content=state['query'])
        ])
    except Exception as e:
        logger.error(f"Query Parsing Failed: {e}")
        # Fallback for LLM failure
        analysis = QueryAnalysis(
            primary_intent="general_chat", 
            entities=[], 
            confidence_score=0.0
        )

    return {
        "query_analysis": analysis, 
        "last_action": "analyzed_query",
        "loop_step": 0 # Reset loop counter on new query
    }

# --- Node 2: Data Retrieval ---
def data_retrieval_node(state: ConservationAgentState) -> Dict[str, Any]:
    """
    Node 2: Performs an initial broad search of the Knowledge Base based on extracted entities.
    Purpose: Check if we have the answer immediately available without complex tools.
    """
    logger.info("--- [Node 2] Retrieving Initial Context ---")
    
    analysis = state.get("query_analysis")
    entities = analysis.entities if analysis else []
    
    # Load DB via Utils (Production Pattern)
    kb = load_json_data("species_data.json")
    species_db = kb.get("species", {})
    funding_db = kb.get("funding", {})
    
    retrieved_docs = []
    
    # Simple semantic fetch: If entity is found in our JSON, grab its summary
    for entity in entities:
        key = entity.lower().strip()
        
        # Check Species DB
        if key in species_db:
            data = species_db[key]
            summary = (
                f"Species: {data['name']}\n"
                f"Status: {data['status']}\n"
                f"Population: {data.get('population', 'Unknown')}\n"
                f"Location: {data.get('location', 'Unknown')}"
            )
            retrieved_docs.append({"source": "species_db", "content": summary})
            
    # Check for Global Stats mentions
    if "funding" in state["query"].lower():
        retrieved_docs.append({
            "source": "funding_db", 
            "content": f"Global Funding Gap: ${funding_db.get('global_gap_min_billions')}B - ${funding_db.get('global_gap_max_billions')}B"
        })

    return {
        "retrieved_documents": retrieved_docs,
        "last_action": "retrieved_initial_data"
    }
# --- Node 3: Tool Selection (UPDATED: Loop Logic) ---
def tool_selection_node(state: ConservationAgentState) -> Dict[str, Any]:
    """
    Node 3: Decides which SPECIFIC tool to run.
    CRITICAL UPDATE: Checks loop limit to prevent infinite recursion.
    """
    current_loops = state.get("loop_step", 0)
    logger.info(f"--- [Node 3] Selecting Tool (Loop {current_loops}/3) ---")
    
    # 1. Check Loop Limit
    if current_loops >= 3:
        logger.warning("Max iterations reached. Forcing analysis phase.")
        return {
            "selected_tool": ToolSelection(
                tool_name="none", 
                tool_arguments={}, 
                reasoning="Loop limit reached - proceeding with available data."
            ),
            "last_action": "max_loops_reached"
            # Note: loop_step will be incremented in the return
        }

    available_tools_desc = """
    1. retrieve_species_info(species_name): Basic facts.
    2. analyze_threats(target): Threat stats.
    3. analyze_funding(category): Funding gaps.
    4. get_migration_data(species_name): Routes.
    5. compare_conservation_metrics(entities, metric): Compare species.
    6. predict_recovery_success(species_name, intervention): Historical probability.
    """
    
    structured_llm = llm.with_structured_output(ToolSelection)
    
    prompt_text = f"""
    User Query: {state['query']}
    Intent: {state['query_analysis'].primary_intent}
    
    Available Tools:
    {available_tools_desc}
    
    Previous Tool Output: {state.get('tool_output')}
    
    Task: Select the best tool. 
    - If answer is present in 'Previous Tool Output' (especially if 'multiple_matches' is found), return 'none'.
    - If no tool needed, return 'none'.
    """
    
    try:
        selection = structured_llm.invoke([
            SystemMessage(content="You are the Orchestrator."),
            HumanMessage(content=prompt_text)
        ])
    except Exception as e:
        selection = ToolSelection(tool_name="none", tool_arguments={}, reasoning="Error")

    return {
        "selected_tool": selection,
        "last_action": "selected_tool",
        "loop_step": current_loops + 1  # Increment the counter
    }

# --- Node 4: Tool Execution (UPDATED: Safety) ---
def tool_execution_node(state: ConservationAgentState) -> Dict[str, Any]:
    """
    Node 4: Executes the Python function.
    CRITICAL UPDATE: Ensures output is serializable.
    """
    selection = state["selected_tool"]
    tool_name = selection.tool_name
    
    logger.info(f"--- [Node 4] Executing: {tool_name} with args: {selection.tool_arguments} ---")
    
    tool_map = {
        "retrieve_species_info": retrieve_species_info,
        "analyze_threats": analyze_threats,
        "analyze_funding": analyze_funding,
        "get_migration_data": get_migration_data,
        "compare_conservation_metrics": compare_conservation_metrics,
        "predict_recovery_success": predict_recovery_success
    }
    
    # Return list for accumulation
    if tool_name.lower() == "none" or tool_name not in tool_map:
        return {"tool_output": [], "last_action": "skipped_execution"}
    
    try:
        result = tool_map[tool_name].invoke(selection.tool_arguments)
        
        # Safety: Ensure result is serializable for next node
        if not isinstance(result, (dict, list, str, int, float, bool, type(None))):
            result = str(result)
            
        return {
            "tool_output": [result], # Return as list for appending
            "last_action": f"executed_{tool_name}",
            "error": None
        }
    except Exception as e:
        logger.error(f"Tool Execution Error: {e}")
        return {
            "tool_output": [{"error": f"Failed to execute {tool_name}: {str(e)}"}],
            "error": f"Failed to execute {tool_name}: {str(e)}",
            "last_action": "tool_execution_failed"
        }

# --- Node 5: Analysis (UPDATED: Confidence) ---
def analysis_node(state: ConservationAgentState) -> Dict[str, Any]:
    """
    Node 5: Synthesizes Tool Outputs + Retrieved Docs.
    CRITICAL UPDATE: Checks confidence and signals if data is missing.
    """
    logger.info("--- [Node 5] Analyzing Results ---")
    
    query = state["query"]
    docs = state.get("retrieved_documents", [])
    tool_data = state.get("tool_output")
    
    prompt = f"""
    You are a Senior Conservation Analyst.
    
    USER QUERY: {query}
    
    CONTEXT:
    {json.dumps(docs, indent=2)}
    
    TOOL RESULT:
    {json.dumps(tool_data, indent=2) if tool_data else "No data."}
    
    INSTRUCTIONS:
    1. Answer the query based ONLY on the evidence.
    2. Assess your confidence (High/Medium/Low).
    3. CRITICAL: If the data is insufficient or you are unsure (Low Confidence), 
       you MUST include the phrase "MISSING DATA" in your response. 
       
    EXCEPTION: If you have data for specific subspecies (e.g., Javan Rhino) but the user asked a general question (e.g., about "rhino"), DO NOT say MISSING DATA. Instead, summarize the specific data you have.
    """
    
    response = llm.invoke([HumanMessage(content=prompt)])
    
    return {
        "analysis_result": response.content,
        "last_action": "analyzed_data"
    }

# --- Node 6: Response Generation (Unchanged) ---
def response_generation_node(state: ConservationAgentState) -> Dict[str, Any]:
    """Node 6: Format final output."""
    logger.info("--- [Node 6] Finalizing Response ---")
    return {
        "messages": [AIMessage(content=state.get("analysis_result", "Error generating response."))],
        "next_action": "END"
    }