from __future__ import annotations

from dotenv import load_dotenv

from langchain_deepseek import ChatDeepSeek
from langgraph.graph import END, START, StateGraph

from agent.retrieval import retriever
from agent.state import AgentState

load_dotenv()


llm = ChatDeepSeek(
    model="deepseek-chat",
    temperature=0,
)


# -----------------------------
# RETRIEVAL NODE
# -----------------------------
def retrieve_node(state: AgentState):

    question = state["question"]

    docs = retriever.invoke(question)

    documents = [doc.page_content for doc in docs]

    return {
        "documents": documents
    }


# -----------------------------
# GENERATION NODE
# -----------------------------
def generate_node(state: AgentState):

    question = state["question"]

    context = "\n\n".join(state["documents"])

    prompt = f"""
You are an educational assistant.

Answer the user's question using ONLY the provided context.

Context:
{context}

Question:
{question}
"""

    response = llm.invoke(prompt)

    return {
        "answer": response.content
    }


# -----------------------------
# GRAPH
# -----------------------------
builder = StateGraph(AgentState)

builder.add_node("retrieve", retrieve_node)
builder.add_node("generate", generate_node)

builder.add_edge(START, "retrieve")
builder.add_edge("retrieve", "generate")
builder.add_edge("generate", END)

graph = builder.compile()