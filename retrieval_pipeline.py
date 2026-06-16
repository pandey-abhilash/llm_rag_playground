import os;

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import CharacterTextSplitter

embedding_model= HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

db=Chroma(
    persist_directory="db/chroma_db",
    embedding_function=embedding_model,
    collection_metadata={"hnsw:space":"cosine"}
)
#Search for relevant documents
query="Who is the co founder of google?"

retriever = db.as_retriever(search_kwargs={"k":3})


relevant_docs= retriever.invoke(query);

for i, doc in enumerate(relevant_docs,1):
    print(f"Document {i}:\n{doc.page_content}")
    print("-" * 50)          # Multiplies the "-" string 50 times
