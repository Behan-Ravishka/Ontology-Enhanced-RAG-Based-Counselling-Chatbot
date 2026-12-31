# Ontology-enhanced RAG counselling support chatbot

A local student support chatbot using Ollama (llama3.1), nomic-embed-text, an RDF/OWL ontology (RDFLib) and Streamlit.
It gives preliminary guidance only. It is not therapy or diagnosis.

## Run
Needs Python 3.10+ and [Ollama](https://ollama.com).

    ollama pull llama3.1
    ollama pull nomic-embed-text
    python -m venv .venv
    .venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
    pip install -r requirements.txt
    python ingest.py
    streamlit run app.py
    python evaluate.py              # writes results.csv

## Files
- `app.py` interface
- `rag.py` pipeline, safety and abstention
- `ingest.py` cleaning, chunking, embeddings
- `ontology.py`, `ontology/counselling.ttl` knowledge representation
- `data/` knowledge base
- `config.py` settings

## Limitations
The sample documents are illustrative, AI-drafted text and need verification against authoritative sources.
Crisis detection uses keywords and can miss indirect wording. English only.

## Acknowledgements
Libraries: Ollama, Llama 3.1 (Meta), nomic-embed-text (Nomic), RDFLib, Streamlit, NumPy, pypdf.
Code and sample documents were drafted with help from Claude (Anthropic).
