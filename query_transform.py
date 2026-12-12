from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from config import llm
from retriever import hybrid_search

prompt = ChatPromptTemplate.from_template("""
Rewrite the following user query to improve document retrieval.

Return only the optimized search query.
Do not answer the question.

Original query: {query}
""")

rewrite_chain = prompt | llm | StrOutputParser()


def rewrite_query(query):
    result = rewrite_chain.invoke({"query": query})
    return result.strip()

if __name__ == "__main__":

    query = "Explain how IoT devices talk"

    optimized_query = rewrite_query(query)

    print("Original Query:", query)
    print("Optimized Query:", optimized_query)

    docs = hybrid_search(optimized_query)

    for i, doc in enumerate(docs, start=1):
        print(f"\nRank {i}:")
        print(doc.page_content)