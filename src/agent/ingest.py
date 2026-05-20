from dotenv import load_dotenv

from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings

load_dotenv()


# EMBEDDINGS
embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small"
)


# LOAD EXISTING CHROMADB
vectorstore = Chroma(
    collection_name="text-book",
    persist_directory="data",
    embedding_function=embeddings
)

# INSPECT DATABASE CONTENT
data = vectorstore.get()

print("\nTOTAL DOCUMENTS:")
print(len(data["documents"]))

print("\nFIRST DOCUMENTS:\n")

for i, doc in enumerate(data["documents"][:10]):

    print(f"--- DOCUMENT {i+1} ---")

    print(doc)

    print()