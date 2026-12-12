from config import llm
from langchain_core.documents import Document


def compress_documents(query, documents):

    compressed_docs = []

    for doc in documents:

        response = llm.invoke(
            f"""
            Extract only exact passages from the
            document relevant to the question.

            Do not paraphrase or add information.

            If nothing is relevant, return NONE.

            Question:
            {query}

            Document:
            {doc.page_content}
            """
        )

        extracted = response.content.strip()

        if extracted == "NONE":
            continue

        # Accept only text found in the source.
        if extracted not in doc.page_content:
            extracted = doc.page_content

        compressed_docs.append(
            Document(
                page_content=extracted,
                metadata=doc.metadata.copy()
            )
        )

    return compressed_docs