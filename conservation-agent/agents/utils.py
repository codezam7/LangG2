"""
agents/utils.py
UPDATED: Uses config.py for paths and settings.
"""

import json
import logging
from typing import Dict, Any, List
from rapidfuzz import process, fuzz
import config  # <--- Import the config module

# --- 1. Logging ---
def setup_agent_logger(name: str = "ConservationAgent"):
    """Configures logging to file and console."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        
        # Format
        formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
        
        # Console Handler
        ch = logging.StreamHandler()
        ch.setFormatter(formatter)
        logger.addHandler(ch)
        
        # File Handler (Optional, good for production)
        fh = logging.FileHandler(config.LOG_DIR / "agent.log")
        fh.setFormatter(formatter)
        logger.addHandler(fh)
        
    return logger

# --- 2. Data Loading ---
def load_json_data(filename: str = None) -> Dict[str, Any]:
    """
    Safely loads JSON data.
    Defaults to SPECIES_DB_PATH from config if no filename provided.
    """
    # Use config path by default
    target_path = config.SPECIES_DB_PATH
    
    # If a specific filename is passed, resolve it relative to DATA_DIR
    if filename:
        target_path = config.DATA_DIR / filename

    try:
        with open(target_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    except FileNotFoundError:
        logging.error(f"Data file not found at: {target_path}")
        return {}
    except Exception as e:
        logging.error(f"Failed to load data: {e}")
        return {}

# --- 3. Fuzzy Matching ---
def fuzzy_match_species(query: str, species_list: List[str]) -> List[str]:
    """
    Uses config thresholds for matching.
    """
    results = process.extract(
        query, 
        species_list, 
        scorer=fuzz.WRatio, 
        limit=config.SIMILARITY_LIMIT
    )
    # Filter by configured threshold
    return [match[0] for match in results if match[1] >= config.FUZZY_MATCH_THRESHOLD]