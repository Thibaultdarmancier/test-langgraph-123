from dotenv import load_dotenv

from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings

load_dotenv()

embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small"
)

vectorstore = Chroma(
    collection_name="text-book",
    persist_directory="data",
    embedding_function=embeddings
)
retriever = vectorstore.as_retriever(
    search_kwargs={"k": 2}
)
