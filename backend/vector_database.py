
import os
import uuid
import chromadb

# Set the persistent database location
BASE_DIR = os.path.dirname(os.path.dirname(__file__))
DATABASE_PATH = os.path.join(BASE_DIR, "database", "chroma_db")

os.makedirs(DATABASE_PATH, exist_ok=True)

# Initialise ChromaDB
client = chromadb.PersistentClient(path=DATABASE_PATH)

# Create or connect to the HR documents collection
collection = client.get_or_create_collection(
    name="hr_documents"
)


# Store document chunks and their embeddings
def store_document_chunks(chunks, embeddings, filename):

    document_id = str(uuid.uuid4())

    ids = [
        f"{document_id}_{index}"
        for index in range(len(chunks))
    ]

    metadatas = [
        {
            "document_id": document_id,
            "filename": filename,
            "chunk_index": index
        }
        for index in range(len(chunks))
    ]

    collection.add(
        ids=ids,
        documents=chunks,
        embeddings=embeddings.tolist(),
        metadatas=metadatas
    )

    return document_id


# Retrieve relevant chunks using a query embedding
def search_similar_chunks(query_embedding, top_k=3):

    results = collection.query(
        query_embeddings=[query_embedding.tolist()],
        n_results=top_k
    )

    return results
