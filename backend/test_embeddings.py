
from embedding_generator import generate_embeddings

# Sample document chunks
chunks = [
    "Arun Kumar is a Software Developer.",
    "He has two years of Python development experience.",
    "He completed B.Tech in Computer Science."
]

# Generate embeddings
embeddings = generate_embeddings(chunks)

print("Total chunks:", len(chunks))
print("Total embeddings:", len(embeddings))
print("Embedding dimensions:", embeddings.shape)
# print("First embedding:", embeddings[0])
