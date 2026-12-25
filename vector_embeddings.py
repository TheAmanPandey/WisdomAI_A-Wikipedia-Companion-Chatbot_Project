"""Persistent ChromaDB indexing and retrieval for WisdomAI."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

from wiki_content import get_wiki

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = Path(os.getenv("WISDOMAI_DATA_DIR", BASE_DIR / "data"))
EMBEDDING_MODEL_NAME = os.getenv(
    "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
)

# These objects are initialized once per Python process by Streamlit caching.
_client = None
_collection = None
_embedding_model = None

def _get_components():
    global _client, _collection, _embedding_model
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    if _embedding_model is None:
        _embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)

    if _client is None:
        _client = chromadb.PersistentClient(path=str(DATA_DIR))

    if _collection is None:
        _collection = _client.get_or_create_collection(
            name="wisdomai_wikipedia",
            metadata={"hnsw:space": "cosine"},
        )
    return _collection, _embedding_model

def split_text(text: str, chunk_size: int = 1200, overlap: int = 180) -> list[str]:
    """Simple paragraph-aware chunking without a LangChain dependency."""
    text = (text or "").strip()
    if not text:
        return []
    paragraphs = [p.strip() for p in text.splitlines() if p.strip()]
    chunks, current = [], ""
    for paragraph in paragraphs:
        # Split unusually long paragraphs into smaller pieces.
        pieces = [paragraph[i:i + chunk_size] for i in range(0, len(paragraph), chunk_size)]
        for piece in pieces:
            candidate = f"{current}\n{piece}".strip() if current else piece
            if len(candidate) <= chunk_size:
                current = candidate
            else:
                if current:
                    chunks.append(current)
                tail = current[-overlap:] if current and overlap else ""
                current = f"{tail}\n{piece}".strip() if tail else piece
                if len(current) > chunk_size:
                    current = current[-chunk_size:]
    if current:
        chunks.append(current)
    return chunks

def index_topic(topic: str) -> dict:
    article = get_wiki(topic)
    collection, model = _get_components()
    chunks = split_text(article["content"])
    if not chunks:
        raise ValueError("Wikipedia returned no usable text to index.")

    embeddings = model.encode(chunks, normalize_embeddings=True).tolist()
    topic_key = article["title"].casefold()
    ids, metadatas = [], []
    for index, chunk in enumerate(chunks):
        raw_id = f'{topic_key}:{index}:{chunk[:80]}'
        chunk_id = hashlib.sha256(raw_id.encode("utf-8")).hexdigest()
        ids.append(chunk_id)
        metadatas.append({
            "topic": topic_key,
            "title": article["title"],
            "url": article["url"],
            "chunk_index": index,
        })

    # upsert replaces matching chunks but does not erase other topics.
    collection.upsert(
        ids=ids,
        documents=chunks,
        embeddings=embeddings,
        metadatas=metadatas,
    )
    return {
        "title": article["title"],
        "url": article["url"],
        "chunks": len(chunks),
    }

def retrieve(question: str, topic_title: str, k: int = 4) -> list[dict]:
    collection, model = _get_components()
    query_embedding = model.encode([question], normalize_embeddings=True).tolist()[0]
    result = collection.query(
        query_embeddings=[query_embedding],
        n_results=k,
        where={"topic": topic_title.casefold()},
        include=["documents", "metadatas", "distances"],
    )

    docs = result.get("documents", [[]])[0]
    metas = result.get("metadatas", [[]])[0]
    distances = result.get("distances", [[]])[0]
    return [
        {"text": doc, "metadata": meta, "distance": distance}
        for doc, meta, distance in zip(docs, metas, distances)
    ]
