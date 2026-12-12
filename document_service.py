from pathlib import Path
from uuid import uuid4

from langchain_community.document_loaders import PyPDFLoader

from langchain_text_splitters import (
    RecursiveCharacterTextSplitter
)

from retriever import vectorstore, refresh_bm25


def add_document(file_path, filename):

    loader = PyPDFLoader(str(file_path))

    documents = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150
    )

    chunks = splitter.split_documents(documents)

    chunks = [
        chunk for chunk in chunks
        if chunk.page_content.strip()
    ]

    if not chunks:
        raise ValueError("No readable text found in PDF")

    document_id = str(uuid4())

    ids = []

    for i, chunk in enumerate(chunks):

        chunk_id = f"{document_id}_{i}"

        chunk.metadata["filename"] = filename
        chunk.metadata["document_id"] = document_id
        chunk.metadata["chunk_id"] = chunk_id

        ids.append(chunk_id)

    # Store embeddings in ChromaDB
    vectorstore.add_documents(
        documents=chunks,
        ids=ids
    )

    # Update sparse retrieval index
    total_chunks = refresh_bm25()

    return {
        "document_id": document_id,
        "filename": filename,
        "pages": len(documents),
        "chunks_added": len(chunks),
        "total_chunks": total_chunks
    }