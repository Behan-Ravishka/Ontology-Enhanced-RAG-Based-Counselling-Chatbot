"""Build the vector index: read documents, clean, chunk, embed, save."""
import json
import re
import numpy as np
import requests
import config


def embed(texts):
    r = requests.post(f"{config.OLLAMA_URL}/api/embed",
                      json={"model": config.EMBED_MODEL, "input": texts}, timeout=300)
    r.raise_for_status()
    v = np.array(r.json()["embeddings"], dtype="float32")
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def read(path):
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader
        return "\n".join(page.extract_text() or "" for page in PdfReader(path).pages)
    return path.read_text(encoding="utf-8")


def chunk(text):
    words = re.sub(r"\s+", " ", text).strip().split(" ")
    step = config.CHUNK_WORDS - config.CHUNK_OVERLAP
    return [" ".join(words[i:i + config.CHUNK_WORDS])
            for i in range(0, max(len(words) - config.CHUNK_OVERLAP, 1), step)]


def main():
    chunks = []
    for path in sorted(config.DATA_DIR.iterdir()):
        if path.suffix.lower() not in {".md", ".txt", ".pdf"}:
            continue
        text = read(path)
        kind = "institutional" if "type: institutional" in text.lower() else "general"
        text = re.sub(r"(?im)^type:.*$", "", text)
        for n, piece in enumerate(chunk(text), 1):
            chunks.append({"id": f"{path.name}#{n}", "file": path.name, "type": kind, "text": piece})
    if not chunks:
        raise SystemExit("No documents found in data/")
    vectors = embed([f"search_document: {c['text']}" for c in chunks])
    config.INDEX_DIR.mkdir(exist_ok=True)
    np.save(config.INDEX_DIR / "vectors.npy", vectors)
    (config.INDEX_DIR / "chunks.json").write_text(json.dumps(chunks, indent=2), encoding="utf-8")
    for c in chunks:
        print(c["id"], c["type"], "|", c["text"][:70])
    print(f"Indexed {len(chunks)} chunks, vector size {vectors.shape[1]}")


if __name__ == "__main__":
    main()
