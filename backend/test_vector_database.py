
from embedding_generator import generate_embeddings
from vector_database import store_document_chunks, search_similar_chunks

# Sample employee document chunks
chunks = [
    "Arun Kumar is a Software Developer.",
    "He has two years of Python development experience.",
    "He completed B.Tech in Computer Science."
]

# Generate embeddings
embeddings = generate_embeddings(chunks)

# Store chunks in ChromaDB
document_id = store_document_chunks(
    chunks,
    embeddings,
    "sample_employee.docx"
)

print("Document stored successfully.")
print("Document ID:", document_id)

# Search for relevant information
query = "What is Arun Kumar's qualification?"

query_embedding = generate_embeddings([query])[0]

results = search_similar_chunks(query_embedding, top_k=2)

print("\nRelevant chunks:")

for result in results["documents"][0]:
    print("-", result)
