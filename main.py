import os
import shutil
from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
from ingest import add_document
from rag import answer

app = FastAPI(title="Enterprise RAG Knowledge Assistant")
os.makedirs("data", exist_ok=True)


class Question(BaseModel):
    question: str


@app.post("/upload")
async def upload(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(400, "Only PDF files are supported.")
    path = os.path.join("data", file.filename)
    with open(path, "wb") as f:
        shutil.copyfileobj(file.file, f)
    n = add_document(path)
    return {"filename": file.filename, "chunks_indexed": n}


@app.post("/ask")
async def ask(body: Question):
    ans, sources = answer(body.question)
    return {"answer": ans, "sources": sources}
