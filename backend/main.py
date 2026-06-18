import os
import tempfile
from pathlib import Path
from rag.generate import generate_answer
from rag.ingest import ingest_pdf
from rag.retrieve import retrieve
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel

app = FastAPI()

STATIC_DIR = Path(__file__).parent / "static"

class QueryRequest(BaseModel):
    question: str

@app.get("/health")
async def health():
    return {"message": "FoxRAG is running"}

@app.get("/")
async def home():
    return FileResponse(STATIC_DIR / "index.html")

@app.post("/query")
def query(req: QueryRequest):
    if not req.question.strip():
        return {
            "answer": "Please provide a question.",
            "sources": [],
            "citations": []
        }

    if not os.path.exists("index.faiss") or not os.path.exists("chunks.json"):
        return {
            "answer": "No documents indexed yet. Upload a PDF first.",
            "sources": [],
            "citations": []
        }

    sources = retrieve(req.question)
    if not sources:
        return {
            "answer": "Not enough information in the documents to answer this question.",
            "sources": [],
            "citations": []
        }

    citations = [f"{s['source']}, page {s['page']}" for s in sources]
    try:
        answer = generate_answer(req.question, sources)
    except Exception:
        return {
            "answer": "LLM is unavailable. Make sure Ollama is running.",
            "sources": sources,
            "citations": citations
        }

    return {"answer": answer, "sources": sources, "citations": citations}
             

@app.post("/ingest")
async def ingest(file: UploadFile = File(...)):
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        return {"error": "Please upload a PDF file"}

    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name

    try:
        ingest_pdf(tmp_path, source_name=file.filename)
    finally:
        os.unlink(tmp_path)

    return {"message": f"Ingested {file.filename}"}

