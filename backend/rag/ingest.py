import sys
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from rag.model import model
import faiss
import numpy as np
import json
import os


def ingest_pdf(pdf_path: str, source_name: str | None = None) -> str:
    """Read, chunk, embed and index a PDF. Replaces any previous index."""

    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"No file found at: {pdf_path}")

    filename = source_name or os.path.basename(pdf_path)

    # Read
    reader = PdfReader(pdf_path)
    pages_data = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text(extraction_mode="layout")
        if text and text.strip():
            pages_data.append({"text": text, "page": i + 1})

    if not pages_data:
        raise ValueError(f"Could not extract any text from: {pdf_path}")

    # Chunk the full document (works better for slide decks than per-page chunking)
    full_text = "\n\n".join(p["text"] for p in pages_data)
    splitter = RecursiveCharacterTextSplitter(chunk_size=600, chunk_overlap=80)
    chunks = []
    for chunk in splitter.split_text(full_text):
        text = chunk.strip()
        if len(text) < 80:
            continue
        # page lookup is approximate - match the chunk's start back to a page
        page = pages_data[0]["page"]
        for p in pages_data:
            if text[:50] in p["text"]:
                page = p["page"]
                break
        chunks.append({
            "text": text,
            "page": page,
            "source": filename,
        })

    if not chunks:
        raise ValueError(f"Could not extract usable text from: {pdf_path}")

    # Embed
    embeddings = model.encode(
        [c["text"] for c in chunks],
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True
    )

    # Build a fresh index - each upload replaces the previous document
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)

    faiss.write_index(index, "index.faiss")
    with open("chunks.json", "w") as f:
        json.dump(chunks, f)

    print(f"Indexed {len(chunks)} chunks from '{filename}'")
    return "indexed"


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python ingest.py <path_to_pdf>")
        sys.exit(1)

    ingest_pdf(sys.argv[1])
