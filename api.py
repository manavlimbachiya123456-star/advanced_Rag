from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from pathlib import Path
from uuid import uuid4

from graph import graph
from document_service import add_document
from retriever import vectorstore

app = FastAPI(title="Advanced Agentic RAG API")


app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"]
)


class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)


@app.get("/")
def home():
    return {"message": "Advanced RAG API running"}


@app.post("/ask")
def ask(request: QueryRequest):

    result = graph.invoke({
        "question": request.question,
        "search_query": request.question,
        "documents": [],
        "relevant_documents": [],
        "answer": "",
        "attempts": 0,
        "grounded": False
    })

    sources = []

    for i, doc in enumerate(result["relevant_documents"]):

        sources.append({
            "id": i + 1,
            "filename": doc.metadata.get("filename"),
            "page": doc.metadata.get("page"),
            "content": doc.page_content,
            "rerank_score": doc.metadata.get("rerank_score")
        })

    return {
        "question": request.question,
        "optimized_query": result["search_query"],
        "answer": result["answer"],
        "attempts": result["attempts"],
        "grounded": result["grounded"],
        "sources": sources
    }


UPLOAD_DIR = Path("data")
UPLOAD_DIR.mkdir(exist_ok=True)

MAX_FILE_SIZE = 10 * 1024 * 1024


@app.post("/upload")
def upload_document(file: UploadFile = File(...)):

    filename = Path(file.filename or "").name

    if not filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=400,
            detail="Only PDF files are supported"
        )

    content = file.file.read(MAX_FILE_SIZE + 1)

    if len(content) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail="Maximum file size is 10 MB"
        )

    if not content.startswith(b"%PDF-"):
        raise HTTPException(
            status_code=400,
            detail="Invalid PDF file"
        )

    file_path = UPLOAD_DIR / f"{uuid4()}_{filename}"

    try:

        file_path.write_bytes(content)

        result = add_document(
            file_path,
            filename
        )

        return {
            "message": "Document uploaded successfully",
            **result
        }

    except Exception as e:

        file_path.unlink(missing_ok=True)

        print("Upload error:", e)

        raise HTTPException(
            status_code=500,
            detail="Document ingestion failed"
        )

@app.get("/documents")
def get_documents():

    stored = vectorstore.get(
        include=["metadatas"]
    )

    documents = {}

    for metadata in stored["metadatas"]:

        metadata = metadata or {}

        filename = metadata.get(
            "filename",
            "Unknown"
        )

        document_id = metadata.get(
            "document_id",
            filename
        )

        if document_id not in documents:

            documents[document_id] = {
                "document_id": document_id,
                "filename": filename,
                "chunks": 0
            }

        documents[document_id]["chunks"] += 1

    return list(documents.values())