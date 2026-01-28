"""
config.py

Central configuration for the Conservation Agent.
Manages environment variables, file paths, model settings, and application constants.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# 1. Load Environment Variables
load_dotenv()

# 2. Project Paths
# Resolves to the root directory (assuming config.py is at root)
ROOT_DIR = Path(__file__).parent
DATA_DIR = ROOT_DIR / "data"
LOG_DIR = ROOT_DIR / "logs"

# Ensure directories exist
LOG_DIR.mkdir(exist_ok=True)

# Specific Data Files
SPECIES_DB_PATH = DATA_DIR / "species_data.json"
REPORT_PATH = DATA_DIR / "animal_conservation_report.md"

# 3. LLM Configuration (Groq)
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
if not GROQ_API_KEY:
    raise ValueError("CRITICAL: GROQ_API_KEY is missing from .env file.")

LLM_MODEL_NAME = "llama-3.3-70b-versatile"
LLM_TEMPERATURE = 0
LLM_MAX_RETRIES = 32

# 4. Application Logic Constants
MAX_LOOP_ITERATIONS = 3        # Limit for agentic reasoning loops
FUZZY_MATCH_THRESHOLD = 60     # Score out of 100 for RapidFuzz
SIMILARITY_LIMIT = 3           # Number of suggestions to return