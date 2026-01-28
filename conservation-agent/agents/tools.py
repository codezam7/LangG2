"""
agents/tools.py

Implements the 6 specific tools required by the Conservation Agent.
UPDATED: Uses agents.utils for data/fuzzy matching and returns raw context for LLM analysis.
"""

from typing import List, Dict, Any, Optional
from langchain_core.tools import tool
from agents.utils import load_json_data, fuzzy_match_species

# --- Helper to get fresh data ---
def get_db() -> Dict[str, Any]:
    """Helper to load the latest state of the database."""
    return load_json_data("species_data.json")

# --- Tool 1: Species Information Retrieval ---
@tool
def retrieve_species_info(species_name: str) -> Dict[str, Any]:
    """
    Fetch detailed information about specific endangered species.
    Uses fuzzy matching to handle typos or partial names.
    """
    db = get_db()
    species_db = db.get("species", {})
    
    # 1. Try Exact Match
    key = species_name.lower().strip()
    if key in species_db:
        return species_db[key]
    
    # 2. Try Fuzzy Match (Requirement 3.1)
    # Get keys as a list for the matcher
    all_species = list(species_db.keys())
    matches = fuzzy_match_species(key, all_species)
    
    if matches:
        # User request: Return details for ALL matches
        aggregated_data = {}
        for match_name in matches:
             # We know these keys exist because they came from the DB keys
            aggregated_data[match_name] = species_db.get(match_name)
            
        return {
            "match_type": "multiple_matches", 
            "note": f"Found {len(matches)} species matching '{species_name}'. Returning details for all.",
            "data": aggregated_data
        }
        
    return {"error": f"Species '{species_name}' not found in the 2024 Report."}

# --- Tool 2: Threat Analysis ---
@tool
def analyze_threats(target: str) -> Dict[str, Any]:
    """
    Fetches raw threat data for a species or region.
    The Agent must compare these local threats to global stats.
    """
    db = get_db()
    
    # Check species
    key = target.lower().strip()
    species_data = db.get("species", {}).get(key)
    
    # Try Fuzzy Match
    if not species_data:
        all_species = list(db.get("species", {}).keys())
        matches = fuzzy_match_species(key, all_species)
        if matches:
            species_data = db.get("species", {}).get(matches[0])
    
    if not species_data:
        return {"error": f"Target '{target}' not found. Please specify a valid species."}

    # Return raw data + Global Context
    return {
        "species": species_data["name"],
        "local_threats": species_data["threats"],
        "global_threat_stats": db.get("threat_stats", {}), 
        "analysis_instructions": "Compare local threats to global statistics to assess severity score (1-10)."
    }

# --- Tool 3: Funding Analysis ---
@tool
def analyze_funding(category: str) -> Dict[str, Any]:
    """
    Provides raw funding figures for the agent to analyze gaps.
    """
    db = get_db()
    category = category.lower().strip()
    
    if category == "global":
        data = db.get("funding")
    else:
        data = db.get("species", {}).get(category)
        
    if not data:
        return {"error": f"Category '{category}' not found."}

    return {
        "category": category,
        "financial_data": data,
        "analysis_instructions": "Calculate the funding gap based on status (Critical=3x multiplier, Vulnerable=1.5x)."
    }

# --- Tool 4: Migration Pattern Lookup ---
@tool
def get_migration_data(species_name: str) -> Dict[str, Any]:
    """
    Retrieve migration data including routes, distance, and timing.
    """
    db = get_db()
    species_db = db.get("species", {})
    key = species_name.lower().strip()
    
    # 1. Try Exact Match
    data = species_db.get(key)
    
    # 2. Try Fuzzy Match if exact failed
    if not data:
        all_species = list(species_db.keys())
        matches = fuzzy_match_species(key, all_species)
        if matches:
            # Use the first best match
            key = matches[0]
            data = species_db.get(key)

    if not data:
        return {"error": f"Species '{species_name}' not found."}
        
    mig_data = data.get("migration_data")
    if not mig_data:
        return {
            "species": data["name"],
            "migration_status": "Data Unavailable / Non-migratory",
            "note": "Report focuses on key ungulate migrations (Wildebeest, Zebra)."
        }
        
    return {
        "species": data["name"],
        "migration_details": mig_data
    }

# --- Tool 5: Comparative Analysis ---
@tool
def compare_conservation_metrics(entities: List[str], metric: str) -> Dict[str, Any]:
    """
    Compare conservation metrics (population, funding) across multiple species.
    """
    db = get_db()
    results = {}
    
    for entity in entities:
        key = entity.lower().strip()
        data = db.get("species", {}).get(key)
        
        # Fuzzy match fallback
        if not data:
             all_species = list(db.get("species", {}).keys())
             matches = fuzzy_match_species(key, all_species)
             if matches:
                 data = db.get("species", {}).get(matches[0])

        if data:
            if "pop" in metric.lower(): 
                results[data["name"]] = data.get("population", "Unknown")
            elif "fund" in metric.lower(): 
                results[data["name"]] = data.get("funding_mm", 0)
            elif "threat" in metric.lower():
                results[data["name"]] = data.get("threats", [])

    return {
        "metric": metric,
        "comparison_raw_data": results,
        "instruction": "Generate a ranked table and identify the outlier."
    }

# --- Tool 6: Recovery Success Prediction ---
@tool
def predict_recovery_success(species_name: str, intervention: str) -> Dict[str, Any]:
    """
    Fetches historical success stories. 
    The LLM must use these parallels to predict success probability.
    """
    db = get_db()
    
    # Requirement: Use historical data
    history = db.get("historical_success_stories", [])
    
    return {
        "target_species": species_name,
        "proposed_intervention": intervention,
        "historical_precedents": history, 
        "analysis_instructions": "Determine probability (Low/Med/High) by finding the closest historical parallel."
    }