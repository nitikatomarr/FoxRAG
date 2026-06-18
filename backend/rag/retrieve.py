import faiss
import json
import os
from rag.model import model

MIN_SCORE = 0.15


def retrieve(query: str, k: int = 3) -> list[dict]:
    index = faiss.read_index("index.faiss")
    with open("chunks.json") as f:
        chunks = json.load(f)

    query_vec = model.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True
    )
    scores, indices = index.search(query_vec, k)

    return [
        {"text": chunks[i]["text"], "page": chunks[i]["page"],
         "source": chunks[i]["source"], "score": float(s)}
        for s, i in zip(scores[0], indices[0])
        if s >= MIN_SCORE
    ]
