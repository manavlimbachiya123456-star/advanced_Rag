from graph import graph

while True:

    question = input("\nEnter your question: ")

    if question.lower() == "exit":
        break

    result = graph.invoke(
        {
            "question": question,
            "search_query": question,
            "documents": [],
            "relevant_documents": [],
            "answer": "",
            "attempts": 0,
            "grounded": False
        }
    )

    print("\nAnswer:")
    print(result["answer"])

    print("\nRetrieval attempts:")
    print(result["attempts"])

    print("\nGrounding check:")
    print(result["grounded"])

    print("\nSources:")

    for i, doc in enumerate(
        result["relevant_documents"],
        start=1
    ):
        print(
            i,
            doc.metadata.get("filename"),
            doc.metadata.get("page")
        )