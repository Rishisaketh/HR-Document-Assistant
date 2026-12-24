
from document_chunker import split_text_into_chunks

# Sample document text
sample_text = """
Arun Kumar is a Software Developer.
He completed B.Tech in Computer Science.
He has two years of experience in Python development.
He worked on REST APIs and database applications.
""" * 30

# Generate document chunks
chunks = split_text_into_chunks(
    sample_text,
    chunk_size=50,
    overlap=10
)

print("Total Chunks:", len(chunks))

for index, chunk in enumerate(chunks, start=1):
    print(f"\nChunk {index}:")
    print(chunk)
    print("Word Count:", len(chunk.split()))
