from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_community.retrievers import BM25Retriever
from config import embeddings
from collections import defaultdict
import time
from langchain_google_genai._common import GoogleGenerativeAIError


vectorstore = Chroma(
    collection_name="advanced_rag",
    persist_directory="./chroma_db",
    embedding_function=embeddings
)

stored = vectorstore.get(
    include=["documents", "metadatas"]
)

documents = [
    Document(page_content=text, metadata=meta or {})
    for text, meta in zip(
        stored["documents"],
        stored["metadatas"]
    )
]

dense_retriever = vectorstore.as_retriever(
    search_kwargs={"k": 10}
)

bm25_retriever = BM25Retriever.from_documents(
    documents
)

bm25_retriever.k = 10


def dense_search(query):
    return dense_retriever.invoke(query)


def sparse_search(query):

    if bm25_retriever is None:
        return []

    return bm25_retriever.invoke(query)


def refresh_bm25():

    global bm25_retriever

    stored = vectorstore.get(
        include=["documents", "metadatas"]
    )

    documents = [
        Document(
            page_content=text,
            metadata=meta or {}
        )
        for text, meta in zip(
            stored["documents"],
            stored["metadatas"]
        )
    ]

    if not documents:
        bm25_retriever = None
        return 0

    bm25_retriever = BM25Retriever.from_documents(
        documents
    )

    bm25_retriever.k = 10

    print("BM25 index updated")

    return len(documents)






def reciprocal_rank_fusion(
    ranked_lists,
    weights=None,
    k=60
):
    scores = defaultdict(float)
    doc_map = {}

    if weights is None:
        weights = [1.0] * len(ranked_lists)

    for docs, weight in zip(ranked_lists, weights):

        for rank, doc in enumerate(docs, start=1):

            doc_id = doc.metadata.get(
                "chunk_id",
                doc.page_content
            )

            scores[doc_id] += weight / (k + rank)
            doc_map[doc_id] = doc

    ranked_ids = sorted(
        scores,
        key=scores.get,
        reverse=True
    )

    return [doc_map[i] for i in ranked_ids]


def hybrid_search(query, top_k=10):

    sparse_docs = sparse_search(query)
    dense_docs = []

    for attempt in range(3):

        try:
            dense_docs = dense_search(query)
            break

        except GoogleGenerativeAIError as e:

            if "500" not in str(e):
                raise

            print(f"Dense search failed: Attempt {attempt + 1}")

            if attempt < 2:
                time.sleep(2 ** attempt)

    if not dense_docs:
        print("Using BM25 fallback")
        return sparse_docs[:top_k]

    results = reciprocal_rank_fusion(
        [dense_docs, sparse_docs],
        weights=[0.5, 0.5]
    )

    return results[:top_k]

if __name__ == "__main__":

    docs = hybrid_search("What is IoT?")

    for doc in docs:
        print(doc.page_content)