from langchain_huggingface import HuggingFaceEmbeddings

print("Downloading and initializing the model...")
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

test_text = "Python is awesome!"
vector = embeddings.embed_query(test_text)

print("Success!")
print(f"Embedding generated! Length of vector: {len(vector)}")