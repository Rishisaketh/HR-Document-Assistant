
from sentence_transformers import SentenceTransformer

# Load the local embedding model
MODEL_NAME = "all-MiniLM-L6-v2"
model = SentenceTransformer(MODEL_NAME)


# Generate embeddings for document chunks
def generate_embeddings(chunks):

    if not chunks:
        return []

    embeddings = model.encode(
        chunks,
        convert_to_numpy=True,
        show_progress_bar=False
    )

    return embeddings
