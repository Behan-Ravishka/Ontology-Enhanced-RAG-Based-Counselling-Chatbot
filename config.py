"""All settings in one place."""
from pathlib import Path

ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"
INDEX_DIR = ROOT / "index"
ONTOLOGY_FILE = ROOT / "ontology" / "counselling.ttl"

OLLAMA_URL = "http://localhost:11434"
LLM_MODEL = "llama3.1:latest"   # use "llama3.2:3b" on a weak PC
EMBED_MODEL = "nomic-embed-text"

CHUNK_WORDS = 50
CHUNK_OVERLAP = 10
TOP_K = 3
MIN_SCORE = 0.55        # below this = not enough evidence (tune with evaluate.py)
ONTOLOGY_BOOST = 0.10   # ranking bonus for documents the ontology links to the concern

# Replace with VERIFIED details for your university / country.
CRISIS_CONTACT = "[ADD VERIFIED CRISIS HELPLINE AND UNIVERSITY COUNSELLOR CONTACT]"
