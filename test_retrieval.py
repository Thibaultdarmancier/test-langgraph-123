from dotenv import load_dotenv

from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings

load_dotenv()


# -------------------------
# EMBEDDINGS
# -------------------------
embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small"
)


# -------------------------
# LOAD EXISTING DB
# -------------------------
vectorstore = Chroma(
    collection_name="text-book",
    persist_directory="data",
    embedding_function=embeddings
)

# -------------------------
# TEST QUERY
# -------------------------
query = "quang hợp là gì?"

results = vectorstore.similarity_search(
    query,
    k=5
)


# -------------------------
# DISPLAY RESULTS
# -------------------------
print(f"\nQUERY: {query}")

print(f"\nFOUND {len(results)} RESULTS\n")

for i, doc in enumerate(results):

    print(f"--- RESULT {i+1} ---\n")

    print(doc.page_content)

    print("\n" + "=" * 50 + "\n")