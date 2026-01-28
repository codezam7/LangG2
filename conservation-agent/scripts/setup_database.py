"""
scripts/setup_database.py

ONE-TIME ETL SCRIPT.
Reads the raw 'animal_conservation_report.md', uses an LLM to extract 
structured data, and saves it to 'data/species_data.json'.

Usage: python scripts/setup_database.py
"""

import json
import os
from typing import List, Optional, Dict
from pydantic import BaseModel, Field
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv

# Load API keys
load_dotenv()

# --- Step 1: Define the Target Schema (Must match tools.py logic) ---

class MigrationData(BaseModel):
    distance_km: Optional[float] = Field(description="Migration distance in km")
    route: Optional[str] = Field(description="Description of the route")
    seasonal: bool = Field(description="Is this migration seasonal?")

class SpeciesEntry(BaseModel):
    name: str = Field(description="Common name of the species (lowercase key)")
    display_name: str = Field(description="Properly capitalized name")
    population: Optional[int] = Field(description="Current estimated population")
    status: str = Field(description="IUCN Status (e.g., Critically Endangered)")
    threats: List[str] = Field(description="List of primary threats")
    location: str = Field(description="Primary geographic region")
    funding_mm: Optional[float] = Field(description="Funding in Million USD")
    migration_data: Optional[MigrationData] = Field(description="Migration details if applicable")

class FundingStats(BaseModel):
    global_gap_min_billions: float
    global_gap_max_billions: float
    distribution_percent: Dict[str, float] = Field(description="Mapping of group (mammals) to percent")

class ThreatStat(BaseModel):
    name: str
    severity: float = Field(description="0.0 to 1.0 severity score")
    global_impact: str = Field(description="Percentage text, e.g., '70%'")

class ConservationDatabase(BaseModel):
    """The complete structure of our JSON database"""
    species_list: List[SpeciesEntry]
    funding: FundingStats
    threat_stats: List[ThreatStat]

# --- Step 2: The Extraction Logic ---

def run_extraction():
    print("--- Starting ETL Pipeline ---")
    
    # 1. Read the Raw Data
    file_path = "data/animal_conservation_report.md"
    if not os.path.exists(file_path):
        print(f"Error: {file_path} not found. Please save the report text there first.")
        return

    with open(file_path, "r", encoding="utf-8") as f:
        raw_text = f.read()

    print(f"Loaded report ({len(raw_text)} chars). Initializing LLM...")

    # 2. Configure LLM with Structured Output
    # We use Llama 3 for high-fidelity extraction
    llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0)
    
    # Bind the schema to the LLM (Force JSON output)
    structured_llm = llm.with_structured_output(ConservationDatabase)

    # 3. Create the Extraction Prompt
    system_prompt = """
    You are an expert Data Engineer. Your goal is to extract structured data 
    from the provided Animal Conservation Report.
    
    - Extract ALL species mentioned in tables or text.
    - Normalize large numbers (e.g., "1.5 million" -> 1500000).
    - Convert funding strings like "$38.3M" -> 38.3.
    - If specific data is missing for a species, use null/None.
    """

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "Here is the report text:\n\n{text}")
    ])

    extraction_chain = prompt | structured_llm

    # 4. Execute Extraction
    print("Extracting data... (This may take 30-60 seconds)")
    try:
        result: ConservationDatabase = extraction_chain.invoke({"text": raw_text})
    except Exception as e:
        print(f"Extraction Failed: {e}")
        return

    # 5. Transform to Final JSON Format (matching tools.py requirements)
    # We need to reshape the list into a dictionary keyed by species name
    
    final_db = {
        "species": {},
        "funding": result.funding.model_dump(),
        "threat_stats": {t.name.lower(): t.model_dump(exclude={'name'}) for t in result.threat_stats}
    }

    for sp in result.species_list:
        key = sp.name.lower().strip()
        final_db["species"][key] = {
            "name": sp.display_name,
            "population": sp.population,
            "status": sp.status,
            "threats": sp.threats,
            "location": sp.location,
            "funding_mm": sp.funding_mm,
            "migration_data": sp.migration_data.model_dump() if sp.migration_data else None
        }

    # 6. Save to Disk
    output_path = "data/species_data.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(final_db, f, indent=2)

    print(f"SUCCESS: Database saved to {output_path}")
    print(f"Extracted {len(final_db['species'])} species.")

if __name__ == "__main__":
    run_extraction()