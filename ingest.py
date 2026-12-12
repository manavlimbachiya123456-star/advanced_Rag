from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import (
    RecursiveCharacterTextSplitter
)
from langchain_chroma import Chroma
from config import embeddings

documents = []

for file in Path("data").glob("*.pdf"):
    loader = PyPDFLoader(str(file))
    pages = loader.load()

    for page in pages:
        page.metadata["filename"] = file.name

    documents.extend(pages)

splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=150
)

chunks = splitter.split_documents(documents)

for i, chunk in enumerate(chunks):
    chunk.metadata["chunk_id"] = str(i)

vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    collection_name="advanced_rag",
    persist_directory="./chroma_db"
)

print(f"Indexed {len(chunks)} chunks")