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

# VERIFIED details for your university / country.
CRISIS_CONTACT = """24/7 KDU Counselling and Mental Health Helpline
Website: kdu.ac.lk/wellfare-wellbeing

Counsellors:

• Dr. Lakshika — 0718424750

• Prof. Nishantha — 0718424703

• Dr. Kalpani — 0718424321

• Mrs Sewwandi — 0756289416

National Mental Health Helpline: 1926
Ambulance: 1990"""
