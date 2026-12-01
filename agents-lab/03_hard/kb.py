"""A tiny knowledge base: markdown files, embeddings, and cosine search."""

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import ollama

# nomic-embed-text is a small local embedding model. It is not the chat model.
EMBED_MODEL = os.environ.get("OLLAMA_EMBED_MODEL", "nomic-embed-text")
FOLDER = Path(__file__).resolve().parent
KNOWLEDGE_DIR = FOLDER / "knowledge"
INDEX_PATH = FOLDER / "kb_index.json"
# Bump this if you change how paragraphs are split, so the old cache is rebuilt.
CHUNK_VERSION = "paragraphs-v2"


def load_chunks() -> list:
    """Split every markdown file into paragraphs. Keep the file name with each one."""
    chunks = []
    for path in sorted(KNOWLEDGE_DIR.glob("*.md")):
        text = path.read_text(encoding="utf-8").replace("\r\n", "\n")
        paragraphs = [part.strip() for part in text.split("\n\n") if part.strip()]
        # A heading by itself is not useful. Stick it to the paragraph under it.
        merged = []
        for paragraph in paragraphs:
            heading_only = paragraph.startswith("#") and "\n" not in paragraph
            if heading_only:
                merged.append(paragraph)
                continue
            if merged and merged[-1].startswith("#") and "\n" not in merged[-1]:
                merged[-1] = merged[-1] + "\n" + paragraph
            else:
                merged.append(paragraph)
        for paragraph in merged:
            chunks.append({"file": path.name, "text": paragraph})
    return chunks


def _signature() -> dict:
    """A hash of each file. The cache is stale when any hash changes."""
    found = {}
    for path in sorted(KNOWLEDGE_DIR.glob("*.md")):
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        found[path.name] = digest
    return found


def _embed(texts: list) -> list:
    """Turn a list of strings into vectors. One call embeds the whole list."""
    if not texts:
        return []
    response = ollama.embed(model=EMBED_MODEL, input=texts)
    return [list(vector) for vector in response.embeddings]


def cosine(left: list, right: list) -> float:
    """How similar two vectors are. 1 means the same direction, 0 means unrelated."""
    a = np.asarray(left, dtype=float)
    b = np.asarray(right, dtype=float)
    scale = float(np.linalg.norm(a) * np.linalg.norm(b))
    if scale == 0:
        return 0.0
    return float(np.dot(a, b) / scale)


def _read_cache() -> dict | None:
    if not INDEX_PATH.exists():
        return None
    return json.loads(INDEX_PATH.read_text(encoding="utf-8"))


def load_index() -> dict:
    """Load kb_index.json, or rebuild it when a knowledge file has changed."""
    signature = _signature()
    cached = _read_cache()
    fresh = (
        cached
        and cached.get("model") == EMBED_MODEL
        and cached.get("version") == CHUNK_VERSION
        and cached.get("signature") == signature
    )
    if fresh:
        print("KB loaded from cache")
        return cached
    chunks = load_chunks()
    payload = {
        "model": EMBED_MODEL,
        "version": CHUNK_VERSION,
        "signature": signature,
        "chunks": chunks,
        "vectors": _embed([chunk["text"] for chunk in chunks]),
    }
    INDEX_PATH.write_text(json.dumps(payload), encoding="utf-8")
    print("KB rebuilt")
    return payload


def search(query: str, k: int = 3) -> list:
    """Return the k chunks most similar to the query.

    Each hit is a dict with file, score, and text.

    Args:
        query: The question, in plain words.
        k: How many chunks to return.
    """
    index = load_index()
    if not index["chunks"]:
        return []
    query_vector = _embed([query])[0]
    hits = []
    for chunk, vector in zip(index["chunks"], index["vectors"]):
        hits.append({
            "file": chunk["file"],
            "score": cosine(query_vector, vector),
            "text": chunk["text"],
        })
    hits.sort(key=lambda hit: hit["score"], reverse=True)
    return hits[:k]
