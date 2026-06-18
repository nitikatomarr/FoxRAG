import sys
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from rag.model import model
import faiss
import numpy as np
import json
import os


def ingest_pdf(pdf_path: str):
    """Read, chunk, embed and index a PDF. Appends to any existing index."""

    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"No file found at: {pdf_path}")

    # Read 
    reader = PdfReader(pdf_path)
    pages_data = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text(extraction_mode="layout")
        if text and text.strip():
            pages_data.append({"text": text, "page": i + 1})

    if not pages_data:
        raise ValueError(f"Could not extract any text from: {pdf_path}")

    # Chunk 
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    new_chunks = []
    for page in pages_data:
        for chunk in splitter.split_text(page["text"]):
            new_chunks.append({
                "text": chunk,
                "page": page["page"],
                "source": os.path.basename(pdf_path)   # track which file it came from
            })

    # Embed 
    embeddings = model.encode(
        [c["text"] for c in new_chunks],
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True
    )

    # Load or create index, then append 
    dim = embeddings.shape[1]

    if os.path.exists("index.faiss") and os.path.exists("chunks.json"):
        index = faiss.read_index("index.faiss")
        with open("chunks.json") as f:
            all_chunks = json.load(f)
    else:
        index = faiss.IndexFlatIP(dim)
        all_chunks = []

    index.add(embeddings)
    all_chunks.extend(new_chunks)

    # Save 
    faiss.write_index(index, "index.faiss")
    with open("chunks.json", "w") as f:
        json.dump(all_chunks, f)

    print(f"Indexed {len(new_chunks)} chunks from '{os.path.basename(pdf_path)}'")
    print(f"  Total chunks in index: {len(all_chunks)}")


