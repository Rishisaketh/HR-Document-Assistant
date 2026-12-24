
# Split document text into smaller chunks
def split_text_into_chunks(text, chunk_size=500, overlap=50):

    if chunk_size <= 0:
        raise ValueError("Chunk size must be greater than zero.")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("Overlap must be smaller than chunk size.")

    words = text.split()
    chunks = []

    start = 0

    while start < len(words):
        end = start + chunk_size

        chunk = " ".join(words[start:end])
        chunks.append(chunk)

        # Move forward while retaining overlapping words
        start += chunk_size - overlap

    return chunks
