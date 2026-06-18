import httpx

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL = "llama3.2:3b"


def generate_answer(question: str, chunks: list[dict]) -> str:
    context = "\n\n".join(
        f"[{c['source']}, page {c['page']}]\n{c['text']}"
        for c in chunks
    )

    prompt = f"""You are a helpful assistant. Answer the question using the context below.
Use only information from the context. If the context has related bullet points or headings, summarize them.
Only say "I don't know" if the context is completely unrelated to the question.

Context:
{context}

Question: {question}

Answer:"""

    response = httpx.post(
        OLLAMA_URL,
        json={"model": MODEL, "prompt": prompt, "stream": False},
        timeout=120.0,
    )
    response.raise_for_status()
    return response.json()["response"].strip()
