import logging
import warnings
import os

# 1. Mute the logging noise from chromadb entirely
logging.getLogger("chromadb").setLevel(logging.ERROR)
warnings.filterwarnings("ignore")
os.environ["ANONYMOUS_TELEMETRY"] = "False"

# 2. Proceed with your imports safely
from langchain_community.document_loaders import TextLoader, DirectoryLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from dotenv import load_dotenv

load_dotenv()

def split_documents(documents, chunk_size=1000, chunk_overlap=0):
    text_splitter = CharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    return text_splitter.split_documents(documents) 

def load_documents(source_path):
    if not os.path.exists(source_path):
        os.makedirs(source_path)
        print(f"Created missing directory: '{source_path}'. Please drop your .txt files there.")
        return []

    print(f"Loading documents from {source_path}")
    loader = DirectoryLoader(
        source_path, 
        glob="*.txt", 
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"}
    )
    documents = loader.load()
    return documents

def create_vector_store(chunks):
    embedding_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    print("---Creating vector store---")
    vector_store = Chroma.from_documents(
        documents=chunks, 
        embedding=embedding_model,
        persist_directory="db/chroma_db",
        collection_metadata={"hnsw:space":"cosine"}
    )
    return vector_store 

def main():
    print("Starting ingestion pipeline...")
    # 1. Load the documents
    documents = load_documents(source_path="docs")
    # 2. Split the documents
    chunks = split_documents(documents)
    # 3. Embed and store
    vector_store = create_vector_store(chunks)
    print("✓ Vector store successfully created and saved to 'db/chroma_db'!")

if __name__ == "__main__":
    main()