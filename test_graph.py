from agent.graph import graph
from agent.retrieval import retriever


question = "What is ChromaDB?"


# -------------------------
# TEST RETRIEVAL
# -------------------------
docs = retriever.invoke(question)

print("\nRETRIEVED DOCUMENTS:\n")

for i, doc in enumerate(docs):

    print(f"--- DOCUMENT {i+1} ---")

    print(doc.page_content)

    print()


# -------------------------
# TEST FULL GRAPH
# -------------------------
result = graph.invoke({
    "question": question
})

print("\nFINAL ANSWER:\n")

print(result["answer"])