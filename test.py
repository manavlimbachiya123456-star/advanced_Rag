from retriever import hybrid_search
from reranker import rerank_documents

query = "what is iot?"

docs = hybrid_search(query, top_k=15)

final_docs = rerank_documents(
    query,
    docs,
    top_k=5
)